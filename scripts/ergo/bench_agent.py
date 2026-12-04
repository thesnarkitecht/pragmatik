"""Time a fresh agent trace and its immediate follow-up through the live chat API."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from serve_ergo import Format,MODEL


def trace(fmt, target):
    prefix="You are preparing an operations handoff from recorded tool results. Use the latest verified result for ticket W-93."
    task="Return JSON with keys owner and dock only, using the latest verified W-93 transfer."
    rows=[f"tool inventory.get: batch {i:05d}, crate C{i%241}, scan complete, staging bay {i%31}, owner team-{i%13}." for i in range(target//12+24)]
    def messages(n):
        lines=rows[:n]
        lines.insert(n//8,"tool transfer.get: W-93 initial owner Lark, dock 4A, tentative.")
        lines.insert(7*n//8,"tool transfer.verify: W-93 current owner Rowan, dock 14C, verified by dispatch.")
        return [{"role":"system","content":prefix},{"role":"user","content":"\n".join([*lines,task])}]
    lo,hi=0,len(rows)
    while lo<hi:
        mid=(lo+hi+1)//2
        ids,_=fmt.prompt({"messages":messages(mid)},True)
        if len(ids)<=target:lo=mid
        else:hi=mid-1
    return messages(lo)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--lengths",nargs="+",type=int,default=[8192,32768])
    p.add_argument("--url",default="http://127.0.0.1:8200");a=p.parse_args();fmt=Format(Path.home()/"models/Ergo")
    for size in a.lengths:
        messages=trace(fmt,size)
        for stage in ("fresh","follow-up"):
            body=json.dumps({"model":MODEL,"messages":messages,"max_tokens":48,"temperature":0}).encode()
            start=time.perf_counter()
            with urlopen(Request(a.url+"/v1/chat/completions",data=body,headers={"Content-Type":"application/json"}),timeout=2400) as r:result=json.load(r)
            answer=result["choices"][0]["message"]["content"]
            if stage=="fresh":
                try:ok=json.loads(answer)=={"owner":"Rowan","dock":"14C"}
                except ValueError:ok=False
            else:ok=answer.strip().upper()=="14C"
            print(json.dumps({"target":size,"stage":stage,"answer":answer,"correct":ok,
                  "wall_s":round(time.perf_counter()-start,4),**result["usage"],**result["metrics"]}),flush=True)
            messages.extend([{"role":"assistant","content":answer},{"role":"user","content":"Now give just the verified dock code."}])


if __name__=="__main__":main()
