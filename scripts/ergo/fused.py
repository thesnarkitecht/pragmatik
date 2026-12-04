"""Metal kernels for the Ergo target's residual boundaries and speculative verifier."""
from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _residual_kernel():
    return mx.fast.metal_kernel(
        name="ergo_post_norm_residual_pre_norm",
        input_names=["branch", "residual", "post", "gate", "skip", "pre"],
        output_names=["updated", "normalized"],
        source="""
        #pragma clang fp contract(off) reassociate(off)
        constexpr uint width = 8192, threads = 256;
        uint t = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        threadgroup float partial[8], factor;
        float sum = 0.f;
        for (uint c=t; c<width; c+=threads) {
            float v = float(branch[row*width+c]);
            sum += v*v;
        }
        float block = simd_sum(sum);
        if (!lane) partial[sg] = block;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg) {
            float total = simd_sum(lane<8 ? partial[lane] : 0.f);
            if (!lane) factor=metal::rsqrt(total/float(width)+1e-12f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale=factor;
        float values[width/threads];
        sum=0.f;
        for (uint j=0; j<width/threads; ++j) {
            uint c=t+j*threads, idx=row*width+c;
            float y=(float(branch[idx])*scale*post[c])*gate[c]+residual[idx]*skip[c];
            updated[idx]=y;
            values[j]=y;
            sum+=y*y;
        }
        block=simd_sum(sum);
        if (!lane) partial[sg]=block;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg) {
            float total=simd_sum(lane<8 ? partial[lane] : 0.f);
            if (!lane) factor=metal::rsqrt(total/float(width)+1e-12f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=0; j<width/threads; ++j) {
            uint c=t+j*threads;
            normalized[row*width+c]=bfloat(values[j]*factor*pre[c]);
        }
        """)


def residual_boundary(branch, residual, post, gate, skip, pre):
    rows, width = residual.shape
    if width != 8192 or branch.shape != residual.shape:
        raise ValueError("Ergo residual fusion needs matching 8192-wide rows")
    return _residual_kernel()(inputs=[branch, residual, post, gate, skip, pre],
                              grid=(256*rows, 1, 1), threadgroup=(256, 1, 1),
                              output_shapes=[residual.shape, residual.shape],
                              output_dtypes=[mx.float32, mx.bfloat16])


@lru_cache(maxsize=2)
def _project_kernel(tiles):
    return mx.fast.metal_kernel(
        name=("ergo_mma_two_token_tiles" if tiles==2 else "ergo_mma_four_token_tiles"), input_names=["x", "w"], output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source="""
        constexpr uint groups = 8;
        uint sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
        uint n0=threadgroup_position_in_grid.x*8;
        uint base=threadgroup_position_in_grid.y*TILES*8;
        uint q=lane/4, m=(q&4)+((lane/2)%4), n=(q&2)*2+(lane%2)*2;
        simdgroup_float8x8 sums[TILES], wt, val;
        #pragma unroll
        for(uint t=0;t<TILES;++t) sums[t]=simdgroup_float8x8(0.f);
        for (uint k=sg*32; k<K; k+=groups*32) {
            for (uint j=0;j<4;++j) {
                float2 v=float2(*(const device bfloat2*)(w+(n0+m)*K+k+j*8+n));
                wt.thread_elements()[0]=v.x; wt.thread_elements()[1]=v.y;
                uint at=k+j*8+m;
                #pragma unroll
                for(uint t=0;t<TILES;++t) {
                    uint row=base+t*8+n;
                    val.thread_elements()[0]=((M%(8*TILES)==0)||row<M)?float(x[row*K+at]):0.f;
                    val.thread_elements()[1]=((M%(8*TILES)==0)||row+1<M)?float(x[(row+1)*K+at]):0.f;
                    simdgroup_multiply_accumulate(sums[t],wt,val,sums[t]);
                }
            }
        }
        threadgroup float parts[groups][TILES*64];
        uint e=m*8+n;
        #pragma unroll
        for(uint t=0;t<TILES;++t){
            parts[sg][t*64+e]=sums[t].thread_elements()[0];
            parts[sg][t*64+e+1]=sums[t].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg<TILES){
            for(uint j=0;j<2;++j){
                uint row=base+n+j+sg*8;
                if(row<M){
                    float y=0.f;
                    for(uint g=0;g<groups;++g) y+=parts[g][e+j+sg*64];
                    out[row*N+n0+m]=y;
                }
            }
        }
        """)


def project_two_tiles(x, weight, tiles=2):
    rows,width = x.shape
    out_width = weight.shape[0]
    if tiles not in (2,4) or rows<9 or width%32 or out_width%8:
        raise ValueError("Prefill projection requires aligned weights and at least nine rows")
    block = 8*tiles
    return _project_kernel(tiles)(inputs=[x,weight],template=[("TILES",tiles),("M",rows),("N",out_width),("K",width)],
                                 grid=(out_width//8*256,(rows+block-1)//block,1),threadgroup=(256,1,1),
                                 output_shapes=[(rows,out_width)],output_dtypes=[mx.float32])[0]


@lru_cache(maxsize=1)
def _shared_residual_kernel():
    return mx.fast.metal_kernel(name="ergo_shared_rms_residual_pre_norm",input_names=["packed","residual","shared_weight","post","gate","skip","pre"],output_names=["updated","normalized"],header="""
    inline float row_factor(float sum, uint lane, uint sg, threadgroup float* partial, threadgroup float* factor) {
        float block=simd_sum(sum);
        if(!lane) partial[sg]=block;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg) {
            float total=simd_sum(lane<8 ? partial[lane] : 0.f);
            if(!lane) *factor=metal::rsqrt(total/8192.f+1.e-12f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return *factor;
    }
    """,source="""
    #pragma clang fp contract(off) reassociate(off)
    constexpr uint cols=8192, threads=256, stride=cols/threads;
    uint t=thread_position_in_threadgroup.x,row=threadgroup_position_in_grid.x;
    uint lane=thread_index_in_simdgroup,sg=simdgroup_index_in_threadgroup;
    threadgroup float partial[8],factor;
    float vals[stride],sum=0.f;
    // Match the target's four consecutive values per logical lane and 32 SIMD sums.
    threadgroup float shared_sums[32];
    for(uint warp_set=0;warp_set<4;++warp_set){
        uint logical=t+warp_set*256;
        float part=0.f;
        for(uint tile=0;tile<2;++tile){
            uint base=row*cols*2+cols+tile*4096+logical*4;
            for(uint j=0;j<4;++j){float v=float(bfloat(packed[base+j]));part+=v*v;}
        }
        float subtotal=simd_sum(part);
        if(!lane)shared_sums[warp_set*8+sg]=subtotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float total=simd_sum(shared_sums[lane]);
        if(!lane)factor=metal::precise::rsqrt(total/8192.f+1.e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a=factor;
    sum=0.f;
    for(uint j=0;j<stride;++j){
        uint c=t+j*threads;
        float r=float(bfloat(packed[row*cols*2+c]));
        float s=float(bfloat(packed[row*cols*2+cols+c]));
        float branch=float(bfloat(r+float(bfloat(s*a*shared_weight[c]))));
        vals[j]=branch;sum+=branch*branch;
    }
    float b=row_factor(sum,lane,sg,partial,&factor);
    sum=0.f;
    for(uint j=0;j<stride;++j){
        uint c=t+j*threads,idx=row*cols+c;
        float v=(vals[j]*b*post[c])*gate[c]+residual[idx]*skip[c];
        vals[j]=v;updated[idx]=v;sum+=v*v;
    }
    float d=row_factor(sum,lane,sg,partial,&factor);
    for(uint j=0;j<stride;++j) {
        uint c=t+j*threads;
        normalized[row*cols+c]=bfloat(vals[j]*d*pre[c]);
    }
    """)

def shared_residual_boundary(packed,residual,shared_weight,post,gate,skip,pre):
    rows,width = residual.shape
    if width!=8192 or packed.shape!=(rows,2*width):
        raise ValueError("Packed experts must contain routed and shared 8192-wide rows")
    return _shared_residual_kernel()(inputs=[packed,residual,shared_weight,post,gate,skip,pre],grid=(len(residual)*256,1,1),threadgroup=(256,1,1),
                  output_shapes=[residual.shape,residual.shape],output_dtypes=[mx.float32,mx.bfloat16])
