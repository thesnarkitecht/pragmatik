"""Measure first-token latency, fresh output, and verified copying at a fixed total context budget."""
import argparse
import ast
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen
from serve_ergo import Format,MODEL


def make_case(fmt,window,budget):
    expected=next(c for c in json.loads(Path(__file__).with_name("bench-edits.json").read_text()) if c["name"]=="cache_limit")["expected"]
    source=expected.replace("limit=96","limit=64")
    desired=expected.replace("limit=96","limit=137")
    target=window-budget
    lines=[f"Tool log {i:05d} batch {i%291} scan complete with status verified on worker {i%23}." for i in range(target//9+32)]
    def build(n,pad):
        rows=lines[:n]
        rows.insert(n//4,"Verified release record T-643: the approved default cache limit is 137.")
        rows.insert(7*n//8,"Superseded draft for T-643: a proposed value of 82 was rejected. Use the verified release record.")
        text="Review these archived tool results.\n"+"\n".join(rows)+"\nPadding:"+" x"*pad+"\n\nUpdate only the default limit in this function to the approved value for T-643. Return just the complete Python function.\n\n"+source
        return [dict(role="user",content=text)]
    def length(msg):return len(fmt.prompt({"messages":msg},True)[0])
    lo,hi=0,len(lines)
    while lo<hi:
        mid=(lo+hi+1)//2
        if length(build(mid,0))<=target:lo=mid
        else:hi=mid-1
    base=length(build(lo,0))
    for pad in range(max(0,target-base-3),target-base+6):
        messages=build(lo,pad)
        if length(messages)==target:return messages,desired
    raise RuntimeError("Could not construct exact token budget")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--window",type=int,default=100000);p.add_argument("--max-tokens",type=int,default=200)
    p.add_argument("--trials",type=int,default=3);p.add_argument("--url",default="http://127.0.0.1:8200")
    args=p.parse_args()
    if not 256<=args.window<=1048576 or not 64<=args.max_tokens<args.window or args.trials<1:p.error("Invalid benchmark dimensions")
    with urlopen(args.url+"/v1/models",timeout=5) as response:
        info=next(m for m in json.load(response)["data"] if m["id"]==MODEL)
    if info["max_model_len"]<args.window:raise RuntimeError("Serving context is smaller than the requested budget")
    with urlopen(args.url+"/health",timeout=5) as response:health=json.load(response)
    if health.get("ranks")!=6 or not health.get("kernel_revision"):raise RuntimeError("Expected an attested six-rank Ergo service")
    fmt=Format(Path.home()/"models/Ergo")
    messages,expected=make_case(fmt,args.window,args.max_tokens)
    ref_ast=ast.dump(ast.parse(expected))
    modes=[("cold",True)]+[("warm",lookup) for trial in range(args.trials) for lookup in
                          ((False,True) if trial%2==0 else (True,False))]
    reference=None
    for stage,lookup in modes:
        body=dict(model=MODEL,messages=messages,temperature=0,max_tokens=args.max_tokens,prompt_lookup=lookup,fuse_expert_boundary=True)
        req=Request(args.url+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        start=time.monotonic()
        with urlopen(req,timeout=3600) as resp:data=json.load(resp)
        answer=data['choices'][0]['message']['content']
        clean=answer.strip().removeprefix('```python').removesuffix('```').strip()
        try:correct=ast.dump(ast.parse(clean))==ref_ast
        except SyntaxError:correct=False
        if reference is None:reference=answer
        if data['usage']['prompt_tokens']+args.max_tokens!=args.window:raise RuntimeError("Server token count differs")
        cached=data["metrics"]["cached_prompt_tokens"]
        if cached != (0 if stage=="cold" else args.window-args.max_tokens):
            raise RuntimeError(f"Unexpected prefix cache hit during {stage} benchmark: {cached}")
        print(json.dumps(dict(window=args.window,stage=stage,lookup=lookup,boundary=True,revision=health["kernel_revision"],ranks=6,correct=correct,
                              prefill_transport=health.get("long_prefill_transport","jaccl"),transport_revision=health["transport_revision"],
                              same_text=reference==answer,answer=answer,wall_s=time.monotonic()-start,**data['usage'],**data['metrics'])),flush=True)
        if not correct or reference!=answer:raise SystemExit("Long-context accuracy check failed")

if __name__=="__main__":main()
