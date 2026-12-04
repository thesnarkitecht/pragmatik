"""Compare the same ERNIE completions on the default GPU and opt-in ANE draft projection."""
from pathlib import Path
import argparse
import hashlib
import json
import time
from urllib.request import Request,urlopen

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials",type=int,default=3)
    parser.add_argument("--url",default="http://127.0.0.1:8199")
    args=parser.parse_args()
    cases=json.loads(Path(__file__).with_name("bench-cases.json").read_text())
    expected={}
    for trial in range(args.trials):
        for case in cases:
            for ane in ((False,True) if trial%2==0 else (True,False)):
                payload=dict(model="ERNIE-5.5-Flash-Preview",prompt=case["prompt"],temperature=0,max_tokens=96,ane_draft=ane)
                request=Request(args.url+"/v1/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
                start=time.monotonic()
                with urlopen(request,timeout=210) as response:result=json.load(response)
                wall=time.monotonic()-start
                text=result["choices"][0]["text"];digest=hashlib.sha256(text.encode()).hexdigest()
                key=case["name"];reference=expected.setdefault(key,digest)
                counts=result["metrics"]["ane_blocks_by_rank"]
                print(json.dumps(dict(trial=trial+1,task=key,ane=ane,same_text=digest==reference,sha256=digest,
                        counts=counts,tokens=result["usage"]["completion_tokens"],seconds=round(wall,4),
                        tok_s=round(result["usage"]["completion_tokens"]/wall,3))),flush=True)

if __name__=="__main__":main()
