"""Compare the same Python completions serially and concurrently over the live HTTP API."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time
from urllib.request import Request, urlopen


def measure(url, cases, workers, maximum, expected):
    barrier = threading.Barrier(workers) if workers > 1 else None
    def complete(case):
        payload = dict(model="Amazon-FMR/Ergo", prompt=case["prompt"], temperature=0, max_tokens=maximum)
        req = Request(url+"/v1/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
        if barrier: barrier.wait()
        start = time.monotonic()
        with urlopen(req,timeout=180) as response: result=json.load(response)
        wall = time.monotonic()-start
        answer = result["choices"][0]["text"]
        return dict(task=case["name"],sha256=hashlib.sha256(answer.encode()).hexdigest(),
                    same_text=answer==expected[case["name"]],wall_s=round(wall,3),
                    tokens=result["usage"]["completion_tokens"],**result["metrics"])
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool: rows = list(pool.map(complete,cases))
    wall = time.monotonic()-start
    return dict(clients=workers,wall_s=round(wall,3),aggregate_tok_s=round(sum(v["tokens"] for v in rows)/wall,3),
                median_client_wall_s=round(statistics.median(v["wall_s"] for v in rows),3),rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://127.0.0.1:8200")
    p.add_argument("--trials",type=int,default=3)
    p.add_argument("--tokens",type=int,default=96)
    args=p.parse_args()
    if min(args.trials,args.tokens)<1:p.error("Positive trial and token counts required")
    cases=json.loads(Path(__file__).with_name("bench-cases.json").read_text())
    expected={}
    for c in cases:
        payload=dict(model="Amazon-FMR/Ergo",prompt=c["prompt"],max_tokens=args.tokens,temperature=0)
        req=Request(args.url+"/v1/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=180) as res:expected[c["name"]]=json.load(res)["choices"][0]["text"]
    for trial in range(args.trials):
        for clients in ([1,2,4] if trial%2==0 else [4,2,1]):
            v=measure(args.url,cases,clients,args.tokens,expected)
            print(json.dumps(dict(trial=trial+1,**v)),flush=True)
