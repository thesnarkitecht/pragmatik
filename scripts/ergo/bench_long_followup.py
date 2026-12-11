"""Extend the verified 100K edit session with a new Python coding request and check its behavior."""
import argparse
import ast
import json
from pathlib import Path
import re
from time import perf_counter
from urllib.request import Request,urlopen

def check_arithmetic(text, name, expected, cases=(0,1,82,136,137,138,274,275,10001)):
    source=re.sub(r"^\s*```(?:python)?\s*|\s*```\s*$","",text.strip())
    try:tree=ast.parse(source)
    except SyntaxError:return False
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):return False
    function=tree.body[0]
    if function.name!=name or len(function.args.args)!=1 or function.decorator_list:return False
    # Evaluate only this integer-expression grammar. Arbitrary model code never executes.
    def expression(node,n):
        if isinstance(node,ast.Constant) and type(node.value) is int:return node.value
        if isinstance(node,ast.Name) and node.id==function.args.args[0].arg:return n
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):return -expression(node.operand,n)
        if isinstance(node,ast.BinOp):
            a,b=expression(node.left,n),expression(node.right,n)
            if isinstance(node.op,ast.FloorDiv):return a//b
            if isinstance(node.op,ast.Mod):return a%b
            if isinstance(node.op,ast.Add):return a+b
            if isinstance(node.op,ast.Sub):return a-b
        raise ValueError("Unexpected expression")
    statements=[s for s in function.body if not(isinstance(s,ast.Expr) and isinstance(s.value,ast.Constant) and isinstance(s.value.value,str))]
    if len(statements)!=1 or not isinstance(statements[0],ast.Return):return False
    try:return all(expression(statements[0].value,n)==expected(n) for n in cases)
    except (ValueError,ZeroDivisionError):return False


def correct_function(text):
    return check_arithmetic(text, "batch_count", lambda n: (n + 136) // 137)


def main():
    from bench_long_decode import make_case
    from serve_ergo import Format, MODEL

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path,help="Successful bench_long_decode.py JSONL")
    p.add_argument("--draft-widths",nargs="+",type=int,choices=range(1,9),default=[7],help="Compare DSpark proposal widths on the same new function")
    p.add_argument("--url",default="http://127.0.0.1:8200")
    a=p.parse_args()
    results=[json.loads(line) for line in a.previous.read_text().splitlines()]
    if not results or not all(r["correct"] and r["same_text"] for r in results):raise ValueError("Expected a verified long edit")
    last=results[-1]
    with urlopen(a.url + "/health", timeout=5) as response:
        health = json.load(response)
    if (health["ranks"] != 6 or health["kernel_revision"] != last["revision"]
            or health["transport_revision"] != last["transport_revision"]):
        raise RuntimeError("The follow-up must use the same six workers and build as the preceding edit")
    window=last["window"]
    fmt=Format(Path.home()/"models/Ergo")
    messages,_=make_case(fmt,window,window-last["prompt_tokens"])
    messages.extend([{"role":"assistant","content":last["answer"]},{"role":"user","content":
        "Write a new Python function batch_count(n) for nonnegative n. Return the number of batches needed for n entries, each holding up to the verified cache limit from ticket T-643. Use a single return with integer arithmetic and literal constants. Return only the function."}])
    length=len(fmt.prompt({"messages":messages},True)[0])
    budget=min(128,window-length)
    if budget<24:raise ValueError("Insufficient room for follow-up")
    reference=None
    profiles=[(width,False) for width in dict.fromkeys([7,*a.draft_widths])]+[(7,True)]
    failed=False
    for trial in range(3):
        rotated=profiles[trial%len(profiles):]+profiles[:trial%len(profiles)]
        for width,lookup in rotated:
            body=dict(model=MODEL,messages=messages,temperature=0,max_tokens=budget,
                      draft_length=width,prompt_lookup=lookup)
            request=Request(a.url+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
            start=perf_counter()
            with urlopen(request,timeout=3600) as reply:data=json.load(reply)
            answer=data["choices"][0]["message"]["content"]
            if reference is None:reference=answer
            if data["metrics"]["draft_length"] != width or bool(data["metrics"]["prompt_lookup_tokens"]) != lookup:
                raise RuntimeError("The server used a different proposal profile")
            row=dict(task="new_batch_count",trial=trial+1,lookup=lookup,correct=correct_function(answer),
                     ranks=health["ranks"],revision=health["kernel_revision"],transport_revision=health["transport_revision"],
                     same_text=answer==reference,answer=answer,wall_s=perf_counter()-start,**data["usage"],**data["metrics"])
            print(json.dumps(row),flush=True)
            if row["cached_prompt_tokens"]<last["prompt_tokens"]:
                raise SystemExit("High-context follow-up did not reuse its expected prefix")
            failed |= not row["correct"] or not row["same_text"]
    if failed:raise SystemExit("A proposal-width profile changed the expected output; see every trial above")


if __name__=="__main__":
    main()
