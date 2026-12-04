"""Time the arrival of actual SSE text and retokenize it independently of the server's metrics."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from urllib.request import Request, urlopen
from tokenizers import Tokenizer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",default="intervals")
    parser.add_argument("--window",type=int,help="Audit the verified cache-limit edit at this total context budget")
    parser.add_argument("--trials",type=int,default=3)
    parser.add_argument("--rdma-profile",choices=("direct","optimized","coalesced"),help="Use this transport for both source-reuse variants")
    parser.add_argument("--url",default="http://127.0.0.1:8200")
    args=parser.parse_args()
    if args.trials<1:parser.error("Specify at least one trial")
    if args.window is None:
        case=next(c for c in json.loads(Path(__file__).with_name("bench-edits.json").read_text()) if c["name"]==args.task)
        messages=[dict(role="user",content=case["chat"])]
    else:
        from bench_long_decode import make_case
        from serve_ergo import Format
        if not 600<=args.window<=1048576:parser.error("Unsupported context budget")
        messages,expected=make_case(Format(Path.home()/"models/Ergo"),args.window,200)
        case={"name":"release_cache_limit","expected":expected,"max_tokens":200}
    tokenizer=Tokenizer.from_file(str(Path.home()/"models/Ergo/tokenizer.json"))
    # Both variants reuse exactly this prompt. The timer reads the client clock only.
    def post(payload):
        return urlopen(Request(args.url+"/v1/chat/completions",data=json.dumps(payload).encode(),
                               headers={"Content-Type":"application/json"}),timeout=3600 if args.window else 180)
    def identity():
        with urlopen(args.url + "/health", timeout=5) as response:
            health = json.load(response)
        if health["ranks"] != 6 or health["model"] != "Amazon-FMR/Ergo":
            raise RuntimeError("Expected the six-Studio Ergo server")
        return {"revision": health["kernel_revision"], "transport_revision": health["transport_revision"],
                "ranks": health["ranks"]}

    release = identity()
    common=dict(model="Amazon-FMR/Ergo",messages=messages,temperature=0)
    if args.rdma_profile:
        common["rdma_profile"]=args.rdma_profile
    with post(dict(common,max_tokens=1)) as reply:
        primed=json.load(reply)
        if args.window and primed["usage"]["prompt_tokens"]!=args.window-200:raise ValueError("Incorrect input length")
    reference=None
    for trial in range(args.trials):
        for copied in ((False,True) if trial%2==0 else (True,False)):
            pieces=[]
            start=perf_counter_ns()
            with post(dict(common,max_tokens=case["max_tokens"],stream=True,prompt_lookup=copied)) as response:
                for raw in response:
                    now=perf_counter_ns()
                    if not raw.startswith(b"data: "):continue
                    event=raw[6:].strip()
                    if event==b"[DONE]":break
                    text=json.loads(event)["choices"][0]["delta"].get("content","")
                    if text:pieces.append(dict(ms=(now-start)/1e6,text=text))
                else:raise RuntimeError("Missing SSE completion")
            wall=(now-start)/1e9
            text="".join(p["text"] for p in pieces)
            if args.window:
                src=text.strip().removeprefix("```python").removesuffix("```").strip()
                if ast.dump(ast.parse(src))!=ast.dump(ast.parse(case["expected"])):raise ValueError("Incorrect Python edit")
            elif text.strip()!=case["expected"].strip():raise ValueError("Returned function differs from reference")
            if reference is None:reference=text
            if text!=reference:raise ValueError("Paired runs returned different text")
            n=len(tokenizer.encode(text,add_special_tokens=False).ids)
            if identity() != release:
                raise RuntimeError("Serving build changed during the streaming audit")
            print(json.dumps(dict(**release,task=case["name"],rdma_profile=primed["metrics"].get("rdma_profile"),window=args.window,prompt_tokens=primed["usage"]["prompt_tokens"],trial=trial+1,lookup=copied,visible_tokens=n,wall_s=wall,
                                  visible_tok_s=n/wall,first_text_ms=pieces[0]["ms"],correct=True,
                                  sha256=hashlib.sha256(text.encode()).hexdigest(),events=pieces)),flush=True)

if __name__=="__main__":main()
