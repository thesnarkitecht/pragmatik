"""Ergo inference with head/intermediate tensor parallelism and whole-expert placement."""
import json
import os
import plistlib
import subprocess
from pathlib import Path
import sys
import math

import mlx.core as mx
import numpy as np

from hexa.comm import Comm
from hexa.ernie.kernels import Gemv, Gemv8
from hexa.ernie.st import Checkpoint
from fused import project_two_tiles, residual_boundary, shared_residual_boundary
from kernels import expert_partial, expert_projection, metal_routes, owned_slots, packed_branches
from target import Stage, attention, attention_values, relu2, residual_scales, rms


def bounds(n, rank, size):
    base, extra = divmod(n, size)
    start = rank * base + min(rank, extra)
    return start, start + base + (rank < extra)


def attention_groups(core_counts, placement):
    size = len(core_counts)
    base, extra = divmod(8,size)
    order = list(range(size))
    if placement=="gpu-cores" and all(count>0 for count in core_counts):
        # The coordinator also owns the trained draft network. Prefer a worker when cores tie.
        order.sort(key=lambda rank:(-core_counts[rank],rank==0,rank))
    wider = set(order[:extra])
    return [base+int(rank in wider) for rank in range(size)]


def local_gpu_cores():
    try:
        raw = subprocess.check_output(["/usr/sbin/ioreg","-r","-c","AGXAccelerator","-d","1","-a"],timeout=5)
        return max(int(device.get("gpu-core-count",0)) for device in plistlib.loads(raw))
    except (OSError,ValueError,subprocess.SubprocessError):
        return 0


def read_experts(source, name, lo, hi, packed):
    # Safetensors stores experts contiguously. Read precisely the owned expert
    # range and leave all other weights on disk, including during initial load.
    filename = source.where[name]
    base, header = source._header(filename)
    desc = header[name]
    start, end = desc["data_offsets"]
    stride = (end-start)//desc["shape"][0]
    with open(Path(source.path)/filename, "rb", buffering=0) as f:
        f.seek(base+start+lo*stride)
        raw = f.read((hi-lo)*stride)
    if len(raw) != (hi-lo)*stride:
        raise IOError(f"Short tensor read for {name}")
    dtype = np.float32 if desc["dtype"] == "F32" else np.uint8
    a = np.frombuffer(raw,dtype=dtype).reshape(hi-lo,*desc["shape"][1:])
    return mx.array(a.view(np.uint32) if packed else a)


class ParallelModel:
    embed = Stage.embed


    def __init__(self, root, group, only_layer=None, fused=False, worklist=False, shard_head=False, eager_expert="off", kv_placement="rank-order"):
        self.route_trace = None
        self.eager_expert = eager_expert
        self.expert_stream = mx.default_stream(mx.gpu) if eager_expert != "off" else None
        self.shard_head = shard_head
        self.worklist = worklist
        self.fuse_expert_output = False
        self.fuse_expert_boundary = False
        self.fused = fused
        self.source = Checkpoint(str(root))
        self.cfg = json.loads((Path(root)/"config.json").read_text())
        self.comm = Comm(group)
        self.rank, self.size = group.rank(), group.size()
        if self.cfg.get("model_type") != "ergo" or self.size not in (2,4,5,6):
            raise ValueError("Expected an Ergo checkpoint and 2, 4, 5 or 6 ranks")
        self.experts = bounds(256, self.rank, self.size)
        if kv_placement not in ("rank-order","gpu-cores"):
            raise ValueError("Unknown attention placement")
        self.gpu_cores = self.comm.gather(mx.array(local_gpu_cores(),dtype=mx.int32)).reshape(-1).tolist()
        self.comm._last = None
        self.kv_groups = attention_groups(self.gpu_cores,kv_placement)
        first = sum(self.kv_groups[:self.rank])
        self.kv = first, first+self.kv_groups[self.rank]
        self.mma, self.gemv = Gemv8(nsg=8), Gemv()
        # Output embeddings for input tokens stay mapped. The complete BF16 LM
        # head lives on rank zero for DSpark; other ranks carry no vocabulary matrix.
        rec = mx.device_info()["max_recommended_working_set_size"]
        estimate = (626e9/self.size + 14*1024**3) if only_layer is None else 5*1024**3
        if estimate > rec:
            raise MemoryError("This rank's weights exceed the recommended GPU working set")
        mx.set_memory_limit(rec)
        mx.set_cache_limit(384*1024**2)
        mx.set_wired_limit(int(estimate))
        self.layers = {}
        indices = range(64) if only_layer is None else [only_layer]
        for i in indices:
            self.layers[i] = self.load_layer(i)
            if self.rank == 0 and (i+1) % 16 == 0:
                print(f"Loaded {i+1} distributed layers", file=sys.stderr,flush=True)
        if only_layer is None and (self.rank == 0 or self.shard_head):
            def weight(k):
                return mx.load(str(Path(root)/self.source.where[k]))[k]
            self.norm = weight("norm.weight")
            head = weight("output.weight")
            if self.rank == 0:
                self.head = head
                mx.eval(self.head)
            if self.shard_head:
                if head.shape[0] % 32:
                    raise ValueError("Ergo vocabulary rows must align to a 32-row tile")
                lo,hi = (v*32 for v in bounds(head.shape[0]//32,self.rank,self.size))
                self.vocab_start = lo
                self.local_head = head[lo:hi]
                mx.eval(self.local_head,self.norm)
        self.reset()

    def load_layer(self, i):
        source = self.source
        p = f"layers.{i}."
        names = source.names(p)
        files = {f: mx.load(str(Path(source.path)/f)) for f in {source.where[n] for n in names}}
        lo, hi = self.experts
        ka,kb = (h*128 for h in self.kv)
        qa,qb = ka*8,kb*8
        width = 32768 if i == 0 else 8192
        sa,sb = (b*32 for b in bounds(width//32,self.rank,self.size))
        w = {}
        for name in names:
            k = name[len(p):]
            if k in ("feed_forward.up_proj","feed_forward.down_proj","feed_forward.up_proj_scale",
                     "feed_forward.down_proj_scale","feed_forward.expert_output_norm.scale"):
                w[k] = read_experts(source,name,lo,hi,k in ("feed_forward.up_proj","feed_forward.down_proj"))
                continue
            v = files[source.where[name]][name]
            if k == "attention.wqkv.weight":
                v = mx.concatenate([v[qa:qb],v[8192+ka:8192+kb],v[9216+ka:9216+kb]])
            elif k == "attention.wo.weight":
                v = mx.contiguous(v[:,qa:qb])
            elif k == "feed_forward.shared_up_proj":
                v = mx.contiguous(v[:,sa:sb].T)
            elif k == "feed_forward.shared_down_proj":
                v = mx.contiguous(v[sa:sb].T)
            elif k == "feed_forward.up.weight":
                v = v[sa:sb]
            elif k == "feed_forward.down.weight":
                v = mx.contiguous(v[:,sa:sb])
            elif k == "feed_forward.gate_kernel":
                v = mx.contiguous(v.T)
            elif k.startswith(("post_attention_residual","post_ffn_residual")):
                v, w[k+"_skip"] = residual_scales(v)
            w[k] = v
        if self.fused and i > 0:
            w["gate_and_shared_up"] = mx.concatenate([w.pop("feed_forward.gate_kernel"),
                                                       w.pop("feed_forward.shared_up_proj")])
        mx.eval(list(w.values()))
        return w

    def reset(self):
        self.recent_routes = {}
        self.hints_used = []
        self._attention_input = None
        self.offset = 0
        self.comm._last = None
        self.cache = [None]*64

    def trim(self, count):
        Stage.trim(self, count)
        if count:
            self.recent_routes = {i: routes[:-count] for i,routes in self.recent_routes.items()}

    def early_expert(self, h, i, w):
        previous = self.recent_routes.get(i)
        if previous is None or not previous.shape[0]:
            return None, None, None
        # The highest-weight expert that this rank owned on the last committed
        # target row is a prediction. The current router still chooses all eight.
        first, end = self.experts
        with mx.stream(self.expert_stream):
            ids = previous[-1]
            owned = (ids>=first) & (ids<end)
            slot = mx.argmax(owned.astype(mx.int32),keepdims=True)
            hint = mx.where(mx.any(owned),ids[slot],mx.array(256,dtype=mx.uint32))
            up = expert_projection(h,hint,w["feed_forward.up_proj"],w["feed_forward.up_proj_scale"],
                                   first,True,early=True)
            down = None
            if self.eager_expert == "both":
                down = expert_projection(up,hint,w["feed_forward.down_proj"],w["feed_forward.down_proj_scale"],
                                         first,False,early=True)
            return hint,up,down

    def hint_totals(self):
        if not self.hints_used:
            return 0,0
        hits = mx.stack([(ids==hint).sum() for ids,hint in self.hints_used]).sum()
        guesses = mx.stack([(hint[0]<256).astype(mx.int32)*ids.shape[0] for ids,hint in self.hints_used]).sum()
        totals = self.comm.all_sum(mx.stack([hits,guesses]).astype(mx.int32)).tolist()
        self.comm._last = None
        return totals

    def project(self, x, w):
        if self.fused and x.shape[0] >= 9:
            # Launch the full row grid together. Preserve the original eight-row kernel for short tails.
            tail = x.shape[0] % 16
            if 0 < tail <= 8:
                main = project_two_tiles(x[:-tail], w)
                end = self.mma.bf16(x[-tail:].astype(mx.float32), w)
                return mx.concatenate([main,end])
            return project_two_tiles(x,w)
        x = x.astype(mx.float32)
        if x.shape[0] == 1:
            return self.gemv.bf16(x, w)
        parts = [self.mma.bf16(x[j:j+8], w) for j in range(0,x.shape[0],8)]
        return parts[0] if len(parts)==1 else mx.concatenate(parts)

    def sync_ids(self, ids, length):
        value = mx.array(ids, dtype=mx.int32) if self.rank==0 else mx.zeros((length,),dtype=mx.int32)
        result = self.comm.all_sum(value).tolist()
        self.comm._last = None
        return result

    def block(self, x, i, sequences=None):
        w = self.layers[i]
        h = self._attention_input
        if h is None:
            h = rms(x,w["attention_norm.weight"]).astype(mx.bfloat16)
        self._attention_input = None
        local = (i+1)%4 != 0
        if sequences is None:
            a,self.cache[i] = attention(h,w,self.cache[i],self.offset,local,512,self.cfg["rope_theta"],self.project)
        else:
            qkv = self.project(h,w["attention.wqkv.weight"]).astype(mx.bfloat16)
            parts = []
            for state, start, end in sequences:
                value,state.cache[i] = attention_values(qkv[start:end],w,state.cache[i],state.offset,
                                                         local,512,self.cfg["rope_theta"])
                parts.append(value)
            a = self.project(mx.concatenate(parts), w["attention.wo.weight"])
        a = self.comm.all_sum(a).astype(mx.bfloat16).astype(mx.float32)
        if self.fused:
            x,h = residual_boundary(a,x,w["post_attention_norm.weight"],w["post_attention_residual.scale"],
                                    w["post_attention_residual.scale_skip"],w["ffn_norm.weight"])
        else:
            x = (rms(a,w["post_attention_norm.weight"]) * w["post_attention_residual.scale"]
                 + x*w["post_attention_residual.scale_skip"])
            h = rms(x,w["ffn_norm.weight"]).astype(mx.bfloat16)
        if i == 0:
            z = relu2(self.project(h,w["feed_forward.up.weight"]).astype(mx.bfloat16))
            out = self.comm.all_sum(self.project(z,w["feed_forward.down.weight"])).astype(mx.bfloat16)
        else:
            hint,hot_up,hot_down = self.early_expert(h,i,w) if self.expert_stream is not None else (None,None,None)
            if self.fused:
                gate, shared_up = mx.split(self.project(h,w["gate_and_shared_up"]),[256],axis=-1)
            else:
                gate = self.project(h,w["feed_forward.gate_kernel"])
                shared_up = self.project(h,w["feed_forward.shared_up_proj"])
            ids,mix = metal_routes(gate,w["feed_forward.router_bias"])
            if self.route_trace is not None:
                self.route_trace.append((i, ids))
            if self.expert_stream is not None:
                self.recent_routes[i] = ids
                if hint is not None:
                    self.hints_used.append((ids,hint))
            owned = self.experts[0]
            slots = owned_slots(ids,*self.experts) if self.worklist else None
            jobs = min(ids.size, (ids.size+self.size-1)//self.size+2) if self.worklist else None
            z = expert_projection(h,ids,w["feed_forward.up_proj"],w["feed_forward.up_proj_scale"],owned,True,slots,jobs,cached=(hint,hot_up) if hot_up is not None else None)
            y = expert_projection(z,ids,w["feed_forward.down_proj"],w["feed_forward.down_proj_scale"],owned,False,slots,jobs,cached=(hint,hot_down) if hot_down is not None else None)
            z = relu2(shared_up.astype(mx.bfloat16))
            shared = self.project(z,w["feed_forward.shared_down_proj"])
            norm = w["feed_forward.expert_output_norm.scale"]
            if self.worklist or (self.fuse_expert_output and len(h)<=8):
                branches = packed_branches(y,shared,ids,mix,norm,owned,slots,jobs)
            else:
                routed = expert_partial(y,shared.astype(mx.bfloat16),ids,mix,norm,owned)
                branches = mx.concatenate([routed,shared],axis=-1)
            reduced = self.comm.all_sum(branches)
            if self.fuse_expert_boundary and self.fused and i+1 in self.layers and len(h)<=32:
                x,self._attention_input = shared_residual_boundary(
                    reduced,x,w["feed_forward.shared_expert_output_norm.scale"],w["post_ffn_norm.weight"],
                    w["post_ffn_residual.scale"],w["post_ffn_residual.scale_skip"],
                    self.layers[i+1]["attention_norm.weight"])
                return x
            routed,shared = mx.split(reduced,2,axis=-1)
            out = routed.astype(mx.bfloat16) + rms(shared.astype(mx.bfloat16),w["feed_forward.shared_expert_output_norm.scale"])
        if self.fused and i+1 in self.layers:
            x,self._attention_input = residual_boundary(
                out,x,w["post_ffn_norm.weight"],w["post_ffn_residual.scale"],
                w["post_ffn_residual.scale_skip"],self.layers[i+1]["attention_norm.weight"])
            return x
        return (rms(out.astype(mx.float32),w["post_ffn_norm.weight"])*w["post_ffn_residual.scale"]
                + x*w["post_ffn_residual.scale_skip"])

    def forward(self, ids, capture=()):
        x = self.embed(ids)
        taps = {}
        for i in self.layers:
            x = self.block(x,i)
            if self.rank==0 and i in capture:
                taps[i]=x.astype(mx.bfloat16)
        self.offset += len(ids)
        if not self.shard_head:
            mx.eval(x,list(taps.values()))
            self.comm._last = None
        return x,taps

    def forward_packed(self, segments, capture):
        """Share projections, MoE work and reductions; each request owns its attention state."""
        ids = []
        sequences = []
        for state, tokens in segments:
            start = len(ids)
            ids.extend(tokens)
            sequences.append((state, start, len(ids)))
        x = self.embed(ids)
        taps = {}
        for i in self.layers:
            x = self.block(x, i, sequences)
            if self.rank == 0 and i in capture:
                taps[i] = x.astype(mx.bfloat16)
        for state, start, end in sequences:
            state.offset += end-start
        return x, taps

    def greedy_ids(self, x, margins=False):
        """Project local vocab rows and resolve score ties by original token ID on every rank."""
        h = rms(x,self.norm).astype(mx.bfloat16)
        scores = self.project(h,self.local_head).astype(mx.bfloat16)
        return self.select_vocab(scores,margins)

    def sample_id(self, x, temperature, top_p, rng):
        from sampling import sample
        h = rms(x[-1:],self.norm).astype(mx.bfloat16)
        local = self.project(h,self.local_head).astype(mx.bfloat16).reshape(-1)
        blocks = self.cfg["vocab_size"]//32
        width = 32*((blocks+self.size-1)//self.size)
        rows = self.comm.gather(mx.pad(local.astype(mx.float32),(0,width-local.size)))
        mx.eval(rows)
        choice=[]
        if self.rank==0:
            pieces=[]
            for rank in range(self.size):
                lo,hi=bounds(blocks,rank,self.size)
                pieces.append(rows[rank,:32*(hi-lo)])
            choice=[sample(mx.concatenate(pieces),temperature,top_p,rng)]
        return self.sync_ids(choice,1)

    def select_vocab(self, scores, margins=False):
        indices = mx.argmax(scores, axis=-1, keepdims=True)
        peaks = mx.take_along_axis(scores,indices,axis=-1).astype(mx.float32)
        # All vocabulary indices fit exactly in FP32. Only this rank supplies its slot.
        best = mx.concatenate([peaks,(indices+self.vocab_start).astype(mx.float32)],axis=-1)
        if margins:
            cols = mx.arange(scores.shape[1],dtype=indices.dtype)
            second = mx.where(cols==indices,-float("inf"),scores).max(axis=-1,keepdims=True)
            best = mx.concatenate([best,second.astype(mx.float32)],axis=-1)
        candidates = self.comm.gather(best)
        maximum = mx.max(candidates[:,:,0],axis=0,keepdims=True)
        ids = mx.where(candidates[:,:,0]==maximum, candidates[:,:,1], float("inf")).min(axis=0)
        ids = ids.astype(mx.int32)
        if margins:
            winner = candidates[:,:,1]==ids[None,:]
            second = mx.max(mx.where(winner,candidates[:,:,2],candidates[:,:,0]),axis=0)
            return ids,maximum[0]-second
        return ids

    def logits(self, x):
        h = rms(x,self.norm).astype(mx.bfloat16)
        return self.project(h,self.head).astype(mx.bfloat16)
