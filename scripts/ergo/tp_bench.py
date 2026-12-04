"""Time one greedy Ergo completion at a time on physical tensor/expert-parallel ranks."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time

os.environ.setdefault("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS","500")
os.environ.setdefault("MLX_METAL_FAST_SYNCH","1")

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from dspark import Draft, ShardedDraftHead
from hexa.ernie.st import Checkpoint
from native_decode import backend
from parallel import ParallelModel
from target import Stage, pack_layer

TAPS = (1,16,31,46,61)


def check_collectives(group):
    # Exercise the same aligned and unaligned messages as a real verify step.
    rank, size = group.rank(), group.size()
    for length in (1, size, 8192, 16384, 8*8192, 9*16384, 256*16384):
        offsets = mx.arange(length) % 19
        local = (offsets + (rank+1)*32).astype(mx.float32)
        received = mx.distributed.all_sum(local, group=group)
        expected = offsets * size + 16*size*(size+1)
        error = mx.abs(received-expected).max().item()
        if error:
            raise ValueError(f"Rank {rank} collective length {length} max error {error}")
    print(json.dumps({"transport_check":rank,"transport":"thunderbolt-rdma","exact":True}),flush=True)


def probe(model, root, i):
    if model.rank==0:
        ref=Stage.__new__(Stage)
        ref.first=i; ref.layers=[pack_layer(Checkpoint(str(root)),i)]
        ref.cfg=model.cfg
    for rows in (1,5,9):
        model.reset()
        if model.rank==0: ref.reset("metal")
        for step in range(2):
            x=mx.array(np.random.default_rng(423+rows+step).normal(size=(rows,8192)).astype(np.float32))
            actual=model.block(x,i)
            model.offset += rows
            mx.eval(actual)
            if model.rank==0:
                expected,_=ref.forward(x)
                err=mx.sqrt(mx.sum((actual-expected)**2)/mx.sum(expected**2)).item()
                print(json.dumps({"rows":rows,"step":step,"relative_rms":err,"layer":i}),flush=True)
            else:
                err=0
            valid=model.sync_ids([int(0<=err<.015)],1)[0]
            if not valid:
                raise RuntimeError("Distributed block disagrees with the full checkpoint layer")
    print(json.dumps({"probe_rank":model.rank,"host":socket.gethostname()}),flush=True)


def run(model, draft, prompt, limit, k, stops, confirm_margin=None, distributed_draft=None, on_tokens=None, prefix=None, prefill_chunk=32, sampling=None, cancelled=None):
    model.reset()
    if draft:
        draft.reset()
    from chat_protocol import RequestCancelled
    margins = []
    calls = 0
    def target(ids, all_rows=False):
        nonlocal calls
        calls+=1
        if cancelled is not None and calls%8==0 and cancelled()[0]:
            raise RequestCancelled
        x,taps=model.forward(ids,TAPS if k else ())
        if sampling:
            return model.sample_id(x,*sampling)
        if model.shard_head:
            check = all_rows and confirm_margin is not None
            prediction = model.greedy_ids(x if all_rows else x[-1:],margins=check)
            ids,gaps = prediction if check else (prediction,None)
            if k and model.rank==0:
                draft.observe(taps,eager=False,independent=[ids,gaps] if check else [ids])
            mx.eval(ids,[gaps] if check else [],draft.cache if k and model.rank==0 else [])
            if check:
                margins[:] = gaps.tolist()
            model.comm._last = None
            return ids.tolist()
        predicted=[]
        if model.rank==0:
            if k: draft.observe(taps)
            logits=model.logits(x if all_rows else x[-1:])
            predicted=mx.argmax(logits,axis=-1).tolist()
        return model.sync_ids(predicted,len(ids) if all_rows else 1)
    def trim(count):
        model.trim(count)
        if draft: draft.trim(count)

    native = backend()
    enable_copy = bool(k and getattr(model, "prompt_lookup_enabled", False))
    t=time.perf_counter()
    reused=0
    cache_mode=(bool(k),getattr(model,"ane_enabled",False),prefill_chunk,
                getattr(model,"fuse_expert_boundary",False),getattr(model,"fuse_expert_output",False))
    if prefix and prefix["spec"]==cache_mode and prompt[:len(prefix["ids"])]==prefix["ids"]:
        reused=len(prefix["ids"])
        model.cache=list(prefix["target"])
        model.offset=reused
        token=prefix["prediction"]
        if draft and k:
            draft.cache=list(prefix["draft"])
            draft.offset=reused
    for j in range(reused,len(prompt),prefill_chunk):
        if cancelled is not None and j>reused and (j-reused)%2048==0 and cancelled()[0]:
            raise RequestCancelled
        if model.rank==0 and len(prompt)>=65536 and (j-reused)%8192==0:
            print(json.dumps({"prefill_tokens":j,"prompt_tokens":len(prompt)}),flush=True)
        chunk=prompt[j:j+prefill_chunk]
        if prefix is not None and j+len(chunk)<len(prompt):
            x,taps=model.forward(chunk,TAPS if k else ())
            if draft and k:
                draft.observe(taps,eager=False)
            mx.eval(x,draft.cache if draft and k else [])
            model.comm._last=None
        else:
            token=target(chunk)[-1]
    if prefix is not None:
        prefix.update(ids=list(prompt),spec=cache_mode,target=list(model.cache),prediction=token,
                      draft=list(draft.cache) if draft and k else [])
    def propose(anchor, width):
        if distributed_draft:
            return distributed_draft.propose(draft, anchor, width)
        guesses = draft.propose(anchor, width) if model.rank == 0 else []
        return model.sync_ids(guesses, width)

    start = time.perf_counter()
    result = native.decode_stream(token, limit, k, model.cfg["vocab_size"], list(stops),
                                  prompt if enable_copy else [], enable_copy, propose, target,
                                  trim, on_tokens, margins, confirm_margin, getattr(model, "prompt_lookup_limit", 15))
    end = time.perf_counter()
    length = result["generated_tokens"]
    hits, guesses = model.hint_totals()
    result.update(decode_loop="rust", prompt_tokens=len(prompt), cached_prompt_tokens=reused,
                  ane_blocks=draft.ane_blocks if draft and k else 0, draft_length=k,
                  decode_tok_s=round((length-1)/(end-start),3) if length>1 else None,
                  ttft_s=round(start-t,4), total_s=round(end-t,4), expert_hits=hits, expert_guesses=guesses)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kv-placement",choices=["rank-order","gpu-cores"],default="rank-order")
    p.add_argument("--backend",default="jaccl")
    p.add_argument("--ranks",type=int,required=True)
    p.add_argument("--model",type=Path,default=Path.home()/"models/Ergo")
    p.add_argument("--probe-layer",type=int)
    p.add_argument("--cases",type=Path,default=Path(__file__).with_name("bench-cases.json"))
    p.add_argument("--extended", action="store_true", help="Include longer held-out Python completions")
    p.add_argument("--tokens",type=int,default=40)
    p.add_argument("--draft-length",type=int,nargs="+",choices=range(9),default=[0,8])
    p.add_argument("--trials",type=int,default=2)
    p.add_argument("--confirm-margin",type=float,help="Recheck close batched logits on the scalar target")
    p.add_argument("--eager-expert", choices=["off","up","both"], default="off",
                   help="Predict one locally owned expert before routing and reuse exact hits")
    p.add_argument("--draft-head", action="store_true", help="Shard DSpark vocabulary and Markov decisions across every GPU")
    p.add_argument("--shard-head", action="store_true", help="Share vocabulary projection and greedy sampling across the ranks in the forward graph")
    p.add_argument("--worklist", action="store_true", help="Compact the locally owned expert work on the GPU")
    p.add_argument("--fused", action="store_true")
    p.add_argument("--probe-collectives", action="store_true")
    args=p.parse_args()
    if args.draft_head and not args.shard_head:p.error("The sharded drafter needs --shard-head")
    if args.confirm_margin is not None and (not args.shard_head or args.confirm_margin<0):
        p.error("A nonnegative confirmation margin requires the sharded head")
    if args.worklist and args.eager_expert!="off":p.error("Select one expert scheduling experiment per run")
    if args.tokens<2 or args.trials<1:p.error("Use at least two tokens and one trial")
    group=mx.distributed.init(backend=args.backend,strict=True)
    if group.size()!=args.ranks:raise RuntimeError("Incorrect distributed group size")
    if args.probe_collectives:
        from revision import verify_peer_order
        verify_peer_order(group)
        check_collectives(group)
        print(json.dumps({"transport_rank":group.rank(),"host":socket.gethostname()}),flush=True)
        return
    start=time.perf_counter()
    model=ParallelModel(args.model,group,args.probe_layer,fused=args.fused,worklist=args.worklist,shard_head=args.shard_head,eager_expert=args.eager_expert,kv_placement=args.kv_placement)
    if args.probe_layer is not None:
        probe(model,args.model,args.probe_layer)
        return
    draft=Draft(args.model.parent/"Ergo-dspark",model) if model.rank==0 and any(args.draft_length) else None
    distributed_draft = ShardedDraftHead(model) if args.draft_head else None
    model.sync_ids([1],1)
    if model.rank==0:print(json.dumps({"ranks":model.size,"load_s":round(time.perf_counter()-start,2)}),flush=True)
    cases=json.loads(args.cases.read_text())
    tokenizer=Tokenizer.from_file(str(args.model/"tokenizer.json"))
    stops=set(json.loads((args.model/"generation_config.json").read_text())["eos_token_id"])
    if not args.extended:
        cases = cases[:2]
    for case in cases:
        if "prompt_ids" not in case:
            case["prompt_ids"] = [model.cfg["bos_token_id"],*tokenizer.encode(case["prompt"],add_special_tokens=False).ids]
    if args.extended and (not args.draft_length or args.draft_length[0]!=0):
        p.error("Extended verification needs an undrafted control first")
    local_controls = {}
    accuracy_ok = True
    for trial in range(args.trials):
        for k in (args.draft_length if trial%2==0 else reversed(args.draft_length)):
            for i,case in enumerate(cases):
                result=run(model,draft,case["prompt_ids"],args.tokens,k,stops,args.confirm_margin,distributed_draft)
                if model.rank==0:
                    saved=case.get("reference_ids",[])
                    # A 40-token archived prefix is a complete reference only if it
                    # covers the run or already ended at EOS.
                    ref = saved[:args.tokens] if saved and (len(saved)>=args.tokens or saved[-1] in stops) else None
                    if k==0 and i not in local_controls:
                        local_controls[i] = result["ids"]
                    same_layout = local_controls.get(i)
                    result.update(ranks=model.size,fused=model.fused,worklist=model.worklist,shard_head=model.shard_head,eager_expert=model.eager_expert,trial=trial+1,prompt_index=i,text=tokenizer.decode(result["ids"]),
                                  prompt_name=case.get("name",str(i)),confirm_margin=args.confirm_margin,draft_head=args.draft_head,
                                  matches_reference=(result["ids"]==ref if ref is not None else None),
                                  matches_layout_greedy=(result["ids"]==same_layout if same_layout is not None else None))
                    if ref is not None and result["ids"]!=ref:
                        result["first_different_token"]=next((j for j,(a,b) in enumerate(zip(ref,result["ids"])) if a!=b),min(len(ref),len(result["ids"])))
                    if result["matches_reference"] is False or result["matches_layout_greedy"] is False:
                        accuracy_ok = False
                    print(json.dumps(result),flush=True)
    if not model.sync_ids([int(accuracy_ok)],1)[0]:
        raise SystemExit("Target comparisons diverged; see the per-request JSON")
    print(json.dumps({"complete_rank":model.rank,"host":socket.gethostname()}),flush=True)


if __name__=="__main__":
    main()
