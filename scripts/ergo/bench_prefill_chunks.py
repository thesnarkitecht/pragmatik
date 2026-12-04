"""Compare cold prefill chunk sizes on the same agent prompt and verify its extracted result."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from bench_agent import trace
from serve_ergo import Format, MODEL


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths",nargs="+",type=int,default=[2048,8192])
    parser.add_argument("--chunks",nargs="+",type=int,choices=[32,64,128,256],default=[64,128,256])
    parser.add_argument("--url",default="http://127.0.0.1:8200")
    args=parser.parse_args()
    fmt=Format(Path.home()/"models/Ergo")
    for length in args.lengths:
        messages=trace(fmt,length)
        for chunk in args.chunks:
            payload=dict(model=MODEL,messages=messages,max_tokens=32,temperature=0,prefill_chunk=chunk)
            start=time.monotonic()
            req=Request(args.url+"/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
            with urlopen(req,timeout=2500) as resp: data=json.load(resp)
            answer=data["choices"][0]["message"]["content"]
            try:ok=json.loads(answer)=={"owner":"Rowan","dock":"14C"}
            except ValueError:ok=False
            print(json.dumps(dict(target=length,answer=answer,correct=ok,wall_s=round(time.monotonic()-start,3),
                                **data["usage"],**data["metrics"])),flush=True)
if __name__=="__main__":main()
