"""Exact top-eight expert routing for the official Ergo checkpoint on Apple GPUs."""
from functools import lru_cache

import mlx.core as mx


def mlx_routes(logits, bias):
    scores = mx.sigmoid(logits)
    ids = mx.argpartition(-(scores + bias), kth=7, axis=-1)[:, :8]
    weights = mx.take_along_axis(scores, ids, axis=-1)
    return ids, (weights / (weights.sum(axis=-1, keepdims=True) + 1e-20) * 8**0.5).astype(mx.bfloat16)


@lru_cache(maxsize=1)
def _route_kernel():
    return mx.fast.metal_kernel(
        name="ergo_route_256_top8", input_names=["logits", "bias"], output_names=["ids", "weights"],
        source="""
        const uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.x;
        float scores[8], ranked[8];
        for (uint i = 0; i < 8; ++i) {
            uint expert = lane + 32 * i;
            float x = logits[row * 256 + expert];
            float p = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
            scores[i] = x < 0 ? p : 1.0f - p;
            ranked[i] = scores[i] + bias[expert];
        }
        float total = 0, weight = 0;
        for (uint k = 0; k < 8; ++k) {
            uint slot = 0;
            for (uint j = 1; j < 8; ++j)
                if (ranked[j] > ranked[slot]) slot = j;
            float peak = simd_max(ranked[slot]);
            uint candidate = lane + slot * 32;
            uint winner = simd_min(ranked[slot] == peak ? candidate : 256u);
            float p = simd_shuffle(scores[slot], winner % 32);
            if (candidate == winner) ranked[slot] = -INFINITY;
            if (lane == k) { ids[row * 8 + k] = winner; weight = p; }
            total += p;
        }
        if (lane < 8) weights[row * 8 + lane] = bfloat((weight / (total + 1e-20f)) * 2.8284271247461903f);
        """)


def metal_routes(logits, bias):
    if logits.ndim != 2 or logits.shape[1] != 256 or bias.shape != (256,):
        raise ValueError("Ergo router requires 256 expert scores and biases per row")
    rows = logits.shape[0]
    return _route_kernel()(inputs=[logits.astype(mx.float32), bias.astype(mx.float32)],
                           grid=(32 * rows, 1, 1), threadgroup=(32, 1, 1),
                           output_shapes=[(rows, 8), (rows, 8)], output_dtypes=[mx.uint32, mx.bfloat16])


@lru_cache(maxsize=1)
def _norm_rows_kernel():
    return mx.fast.metal_kernel(name="ergo_expert_shared_inv_rms", input_names=["experts", "shared"],
                                output_names=["inv"], source="""
        constexpr uint H = 8192;
        uint slot = threadgroup_position_in_grid.x, row = slot / 9, e = slot % 9;
        const device bfloat* src = e == 8 ? shared + row * H : experts + (row * 8 + e) * H;
        float sum = 0;
        for (uint col = thread_position_in_threadgroup.x; col < H; col += 256) {
            float x = float(src[col]);
            sum += x * x;
        }
        threadgroup float sums[8];
        float s = simd_sum(sum);
        if (thread_index_in_simdgroup == 0) sums[simdgroup_index_in_threadgroup] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdgroup_index_in_threadgroup == 0) {
            float total = simd_sum(thread_index_in_simdgroup < 8 ? sums[thread_index_in_simdgroup] : 0.f);
            if (thread_index_in_simdgroup == 0) inv[slot] = metal::rsqrt(total / float(H) + 1e-12f);
        }
        """)


@lru_cache(maxsize=1)
def _mix_kernel():
    return mx.fast.metal_kernel(name="ergo_normalize_and_mix", input_names=[
        "experts", "shared", "ids", "mix", "order", "inv", "expert_norm", "shared_norm"],
        output_names=["output"], source="""
        #pragma clang fp contract(off) reassociate(off)
        constexpr uint H = 8192;
        uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
        float sum = 0.f;
        for (uint e = 0; e < 8; ++e) {
            uint route = row * 8 + e, packed = order[route];
            float scale = inv[(packed / 8)*9 + packed % 8];
            float value = float(experts[packed * H + col]) * scale;
            bfloat normed = bfloat(value * expert_norm[ids[route]*H + col]);
            sum += float(normed) * float(mix[route]);
        }
        bfloat s = bfloat(float(shared[row*H + col]) * inv[row*9+8] * shared_norm[col]);
        output[row*H + col] = bfloat(float(bfloat(sum)) + float(s));
        """)


def normalize_and_mix(experts, shared, ids, weights, inverse, expert_norm, shared_norm):
    """Fuse FP32 expert and shared RMS, learned scales, BF16 rounding and the routed mixture."""
    rows = shared.shape[0]
    inverse_rms = _norm_rows_kernel()(inputs=[experts, shared], grid=(rows*9*256,1,1),
                                      threadgroup=(256,1,1), output_shapes=[(rows*9,)],
                                      output_dtypes=[mx.float32])[0]
    return _mix_kernel()(inputs=[experts, shared, ids, weights, inverse, inverse_rms, expert_norm, shared_norm],
                         grid=(8192,rows,1), threadgroup=(256,1,1), output_shapes=[(rows,8192)],
                         output_dtypes=[mx.bfloat16])[0]


@lru_cache(maxsize=8)
def _expert_projection(compact=False, early=False, reuse=False):
    # One SIMD group accumulates four output channels. A nonlocal expert exits
    # before reading either its quantized matrix or its input activation.
    header = "constant float E2M1[16]={0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};"
    source = """
        uint lane=thread_index_in_simdgroup;
        #ifdef COMPACT
        for (uint job=threadgroup_position_in_grid.y; job<slots[PAIRS]; job+=JOBS) {
        uint pair=slots[job];
        #else
        uint pair=threadgroup_position_in_grid.y;
        #endif
        uint row=(threadgroup_position_in_grid.x*4 + simdgroup_index_in_threadgroup)*4;
        #ifdef EARLY
        uint id=ids[0];
        #else
        uint id=ids[pair];
        #endif
        #ifdef REUSE_HOT
        if (id==hint[0]) {
            if (lane==0) {
                for (uint j=0;j<4;++j) out[pair*N+row+j]=cached[(pair/8)*N+row+j];
            }
            return;
        }
        #endif
        #ifndef COMPACT
        if (id < FIRST || id >= FIRST+COUNT) {
            if (lane==0) for (uint j=0;j<4;++j) out[pair*N+row+j]=bfloat(0);
            return;
        }
        #endif
        ulong e=id-FIRST;
        #ifdef EARLY
        const device bfloat* xp=x+pair*K;
        #else
        const device bfloat* xp=x+(UP ? pair/8 : pair)*K;
        #endif
        float acc[4]={0,0,0,0};
        for (uint k=lane*32; k<K; k+=1024) {
            float vals[32];
            for(uint i=0;i<8;++i){
                float4 v=float4(*(const device bfloat4*)(xp+k+i*4));
                vals[i*4]=v.x; vals[i*4+1]=v.y; vals[i*4+2]=v.z; vals[i*4+3]=v.w;
            }
            for(uint j=0;j<4;++j) {
                ulong ch=e*N+row+j;
                uint4 v=*(const device uint4*)(w+ch*(K/8)+k/8);
                uint words[4]={v.x,v.y,v.z,v.w}; float part=0;
                for(uint i=0;i<4;++i)
                    for(uint q=0;q<8;++q) part+=E2M1[(words[i]>>(4*q))&15]*vals[i*8+q];
                acc[j]+=part*as_type<float>(uint(s[ch*(K/32)+k/32])<<23);
            }
        }
        for(uint j=0;j<4;++j){
            float v=simd_sum(acc[j]);
            if(lane==0) {
                bfloat z=bfloat(v); float a=max(0.f,float(z));
                out[pair*N+row+j]=UP ? bfloat(a*a) : z;
            }
        }
        #ifdef COMPACT
        }
        #endif
        """
    inputs = ["x","ids","w","s"]
    if compact:
        header += "\n#define COMPACT 1\n"
        inputs.append("slots")
    name = "ergo_owned_fp4_packed" if compact else "ergo_owned_mxfp4_projection"
    if early:
        header += "\n#define EARLY 1\n"
        name += "_early"
    if reuse:
        header += "\n#define REUSE_HOT 1\n"
        inputs.extend(["hint","cached"])
        name += "_reuse"
    return mx.fast.metal_kernel(name=name,
                                input_names=inputs, output_names=["out"], header=header, source=source)


def expert_projection(x, ids, w, scale, first, up, slots=None, jobs=None, early=False, cached=None):
    pairs, n, k = ids.size, w.shape[1], x.shape[-1]
    if early:
        pairs = x.shape[0]
    if slots is not None and cached is not None:
        raise ValueError("Eager expert reuse uses the full route grid")
    inputs = [x, ids, w, scale]
    settings = [("FIRST", first), ("COUNT", w.shape[0]), ("UP", up), ("N", n), ("K", k)]
    if slots is not None:
        inputs.append(slots)
        settings.extend([("PAIRS",pairs), ("JOBS",jobs)])
    if cached is not None:
        inputs.extend(cached)
    return _expert_projection(slots is not None, early, cached is not None)(inputs=inputs, template=settings,
        grid=(n//16*128,jobs or pairs,1), threadgroup=(128,1,1),
        output_shapes=[(pairs,n)], output_dtypes=[mx.bfloat16])[0]


@lru_cache(maxsize=1)
def _ep_reduce():
    return mx.fast.metal_kernel(name="ergo_ep_normalized_sum", input_names=["y","ids","weights","norm","inv"],
        output_names=["out"], source="""
        #pragma clang fp contract(off) reassociate(off)
        uint col=thread_position_in_grid.x, r=thread_position_in_grid.y; float sum=0;
        for(uint j=0;j<8;++j) {
            uint p=r*8+j, id=ids[p];
            if(id>=FIRST && id<FIRST+COUNT){
                bfloat v=bfloat((float(y[p*8192+col])*inv[r*9+j])*norm[(id-FIRST)*8192+col]);
                sum+=float(v)*float(weights[p]);
            }
        }
        out[r*8192+col]=sum;
        """)


def expert_partial(y, shared, ids, weights, norm, first):
    rows = shared.shape[0]
    inv = _norm_rows_kernel()(inputs=[y,shared], grid=(rows*9*256,1,1), threadgroup=(256,1,1),
                              output_shapes=[(rows*9,)], output_dtypes=[mx.float32])[0]
    return _ep_reduce()(inputs=[y,ids,weights,norm,inv], template=[("FIRST",first),("COUNT",norm.shape[0])],
                        grid=(8192,rows,1), threadgroup=(256,1,1), output_shapes=[(rows,8192)],
                        output_dtypes=[mx.float32])[0]


@lru_cache(maxsize=1)
def _list_owned():
    return mx.fast.metal_kernel(name="ergo_list_owned_experts", input_names=["ids"], output_names=["slots"],
        source="""
        uint lane=thread_index_in_simdgroup, count=0;
        for (uint base=0; base<PAIRS; base+=32) {
            uint i=base+lane;
            bool owned=i<PAIRS && ids[i]>=FIRST && ids[i]<END;
            uint prefix=simd_prefix_exclusive_sum(uint(owned));
            if (owned) slots[count+prefix]=i;
            count+=simd_sum(uint(owned));
        }
        if (lane==0) slots[PAIRS]=count;
        """)


def owned_slots(ids, first, end):
    return _list_owned()(inputs=[ids], template=[("PAIRS",ids.size),("FIRST",first),("END",end)],
                         grid=(32,1,1), threadgroup=(32,1,1),
                         output_shapes=[(ids.size+1,)], output_dtypes=[mx.uint32])[0]


@lru_cache(maxsize=1)
def _owned_inv():
    return mx.fast.metal_kernel(name="ergo_owned_expert_rms", input_names=["values","slots"], output_names=["inv"],
        source="""
        uint job=threadgroup_position_in_grid.x;
        for (;job<slots[PAIRS];job+=JOBS) {
            uint p=slots[job], t=thread_position_in_threadgroup.x;
            float sum=0.f;
            for(uint c=t;c<8192;c+=256){float y=float(values[p*8192+c]);sum+=y*y;}
            threadgroup float part[8];
            float s=simd_sum(sum);
            if(!thread_index_in_simdgroup) part[simdgroup_index_in_threadgroup]=s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!simdgroup_index_in_threadgroup) {
                float total=simd_sum(thread_index_in_simdgroup<8 ? part[thread_index_in_simdgroup] : 0.f);
                if(!thread_index_in_simdgroup) inv[p]=metal::rsqrt(total/8192.f+1e-12f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """)


@lru_cache(maxsize=1)
def _pack_branches():
    return mx.fast.metal_kernel(name="ergo_pack_normalized_experts_and_shared",
        input_names=["y","shared","ids","weights","norm","inv"], output_names=["out"], source="""
        #pragma clang fp contract(off) reassociate(off)
        uint c=thread_position_in_grid.x, r=thread_position_in_grid.y;
        float v=0.f;
        for(uint j=0;j<8;++j) {
            uint p=r*8+j, id=ids[p];
            if(id>=FIRST && id<END) {
                bfloat a=bfloat((float(y[p*8192+c])*inv[p])*norm[(id-FIRST)*8192+c]);
                v+=float(a)*float(weights[p]);
            }
        }
        out[r*16384+c]=v;
        out[r*16384+8192+c]=shared[r*8192+c];
        """)


@lru_cache(maxsize=1)
def _direct_inv():
    return mx.fast.metal_kernel(name="ergo_direct_owned_rms",input_names=["y","ids"],output_names=["inv"],
        source="""
        uint pair=threadgroup_position_in_grid.x, t=thread_position_in_threadgroup.x;
        uint id=ids[pair];
        if(id<FIRST || id>=END){ if(!t) inv[pair]=0.f; return; }
        float sum=0.f;
        for(uint c=t;c<8192;c+=256){float v=float(y[pair*8192+c]);sum+=v*v;}
        threadgroup float part[8];
        float s=simd_sum(sum);
        if(!thread_index_in_simdgroup) part[simdgroup_index_in_threadgroup]=s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!simdgroup_index_in_threadgroup){
            float total=simd_sum(thread_index_in_simdgroup<8 ? part[thread_index_in_simdgroup] : 0.f);
            if(!thread_index_in_simdgroup) inv[pair]=metal::rsqrt(total/8192.f+1e-12f);
        }
        """)


def packed_branches(y, shared, ids, weights, norm, first, slots=None, jobs=None):
    if slots is None:
        inv = _direct_inv()(inputs=[y,ids],template=[("FIRST",first),("END",first+norm.shape[0])],
                            grid=(ids.size*256,1,1),threadgroup=(256,1,1),
                            output_shapes=[(ids.size,)],output_dtypes=[mx.float32])[0]
    else:
        inv = _owned_inv()(inputs=[y,slots],template=[("PAIRS",ids.size),("JOBS",jobs)],
                       grid=(jobs*256,1,1),threadgroup=(256,1,1),
                       output_shapes=[(ids.size,)],output_dtypes=[mx.float32])[0]
    return _pack_branches()(inputs=[y,shared,ids,weights,norm,inv],
                            template=[("FIRST",first),("END",first+norm.shape[0])],
                            grid=(8192,shared.shape[0],1),threadgroup=(256,1,1),
                            output_shapes=[(shared.shape[0],16384)],output_dtypes=[mx.float32])[0]
