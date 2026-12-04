"""Measure single-request generation separately from prefill on alternating Python workloads."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://127.0.0.1:8200")
    p.add_argument("--trials",type=int,default=3)
    p.add_argument("--profiles",nargs="+",default=["7:baseline","7:packed"],
                   help="Each profile is a draft length (0–8) and a baseline or packed expert output")
    args=p.parse_args(); profiles=[]
    for item in args.profiles:
        width,kind=item.split(":")
        if not width.isdigit() or not 0<=int(width)<=8 or kind not in ("packed","baseline"):
            p.error("Invalid profile")
        profiles.append((int(width),kind=="packed"))
    cases=json.loads(Path(__file__).with_name("bench-cases.json").read_text())
    for trial in range(args.trials):
        for case in cases[::1 if trial%2==0 else -1]:
            rotation=(trial+cases.index(case))%len(profiles)
            for width,packed in profiles[rotation:]+profiles[:rotation]:
                payload=dict(model="Amazon-FMR/Ergo",prompt=case["prompt"],temperature=0,max_tokens=96,
                             draft_length=width,fuse_expert_output=packed)
                req=Request(args.url+"/v1/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
                with urlopen(req,timeout=360) as response:data=json.load(response)
                metrics=data["metrics"]
                # Older workers only accept the original seven-token baseline.
                if metrics.get("draft_length",7)!=width or metrics.get("fuse_expert_output",False)!=packed:
                    raise RuntimeError("The serving workers did not execute the requested profile")
                answer=data["choices"][0]["text"]
                print(json.dumps(dict(trial=trial+1,task=case["name"],width=width,packed=packed,
                      sha256=hashlib.sha256(answer.encode()).hexdigest(),**data["usage"],**metrics)),flush=True)


if __name__=="__main__":main()
