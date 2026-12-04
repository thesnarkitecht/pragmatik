"""Paired end-to-end ANE/GPU DSpark trials on the running six-rank endpoint."""
import json
from pathlib import Path
from urllib.request import Request,urlopen
import time

url="http://127.0.0.1:8200"
def complete(case,ane,spec=True):
    data={"model":"Amazon-FMR/Ergo","prompt":case["prompt"],"temperature":0,"max_tokens":96,"ane_draft":ane,"speculative":spec}
    with urlopen(Request(url+"/v1/completions",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"}),timeout=250) as r:return json.load(r)
if __name__=="__main__":
    cases=json.loads(Path(__file__).with_name("bench-cases.json").read_text())
    refs=[complete(c,False,False)["choices"][0]["text"] for c in cases]
    for trial in range(3):
        for i,c in enumerate(cases):
            for ane in ((False,True) if trial%2==0 else (True,False)):
                response=complete(c,ane)
                print(json.dumps({"task":c["name"],"trial":trial+1,"ane":ane,
                                  "same_greedy_text":response["choices"][0]["text"]==refs[i],
                                  **response["usage"],**response["metrics"]}),flush=True)
