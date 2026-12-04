"""Exercise a running Ergo HTTP service with varied tasks and check the answers."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import statistics
import time
from urllib.request import Request, urlopen

MODEL = "Amazon-FMR/Ergo"


def json_order(answer):
    try: return json.loads(answer)=={"order":"D47","units":18,"destination":"Reno"}
    except ValueError: return False


def python_square(answer):
    src=re.sub(r"^\s*```(?:python)?\s*|\s*```\s*$","",answer.strip())
    try: tree=ast.parse(src)
    except SyntaxError:return False
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):return False
    f=tree.body[0]
    if f.name!="square" or len(f.args.args)!=1:return False
    body=[n for n in f.body if not(isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant))]
    if len(body)!=1 or not isinstance(body[0],ast.Return):return False
    value=body[0].value
    def arg(n):return isinstance(n,ast.Name) and n.id==f.args.args[0].arg
    return isinstance(value,ast.BinOp) and arg(value.left) and (
        isinstance(value.op,ast.Mult) and arg(value.right) or
        isinstance(value.op,ast.Pow) and isinstance(value.right,ast.Constant) and value.right.value==2)


def suite():
    records=[f"Inventory row {i:03d} belongs to crate C{i:03d} at dock {1+i%12}." for i in range(180)]
    records[90]="Priority dispatch Q-73 is assigned to dock 14C. This record supersedes the preliminary manifest."
    return [
        ("arithmetic","A warehouse has 18 cartons with 24 bolts each. It ships 37 bolts. Reply with the remaining count as digits only.",24,lambda a:a.strip()=="395"),
        ("extraction",'Return only a JSON object with keys order, units, destination. Dispatch order D47 sends eighteen units to Reno.',72,json_order),
        ("summarization","Summarize in one sentence. The trial was scheduled for June 12. A battery fault delayed it. After the battery was replaced the team rescheduled the trial for June 19.",90,
         lambda a:"12" in a and "19" in a and "batter" in a.lower() and len(re.findall(r"[.!?](?:\s|$)",a.strip()))==1),
        ("classification","Classify service tickets by priority P1 before P2 before P3, then by ID within each group. Tickets: B7=P2, C4=P1, A3=P2, D2=P3. Output only the four IDs separated by commas.",40,
         lambda a:re.fullmatch(r"C4\s*,\s*A3\s*,\s*B7\s*,\s*D2",a.strip()) is not None),
        ("prose","Write exactly two sentences about a cyclist repairing a bicycle in the rain. Include the words rain and chain. No title.",96,
         lambda a:all(re.search(r"\b"+w+r"\b",a.lower()) for w in ("rain","chain")) and len(re.findall(r"[.!?](?:\s|$)",a.strip()))==2),
        ("python","Write one Python function named square with one argument that returns the argument multiplied by itself. Return only the function.",64,python_square),
        ("retrieval","Read these records and reply with only the dock code for dispatch Q-73.\n"+"\n".join(records)+"\nWhich dock is Q-73 assigned to?",24,lambda a:a.strip().upper()=="14C"),
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://127.0.0.1:8200")
    p.add_argument("--trials",type=int,default=3)
    args=p.parse_args()
    if args.trials<1:p.error("Need at least one trial")
    for trial in range(args.trials):
        cases=suite()
        for name,prompt,limit,check in (cases if trial%2==0 else reversed(cases)):
            data={"model":MODEL,"messages":[{"role":"user","content":prompt}],"temperature":0,"max_tokens":limit}
            req=Request(args.url+"/v1/chat/completions",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
            start=time.perf_counter()
            with urlopen(req,timeout=240) as response:result=json.load(response)
            answer=result["choices"][0]["message"]["content"]
            print(json.dumps({"task":name,"trial":trial+1,"check_passed":bool(check(answer)),
                              "wall_s":round(time.perf_counter()-start,4),"answer":answer,
                              **result["usage"],**result["metrics"]},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
