"""Compare greedy HTTP completions with fresh caches and alternating kernel order."""
import argparse
import ast
from functools import lru_cache
import json
import operator
import statistics
import time
from urllib.request import Request, urlopen

CASES = {
    "extraction": 'Return only JSON with keys "dock", "qty", and "status". Ticket P814 says dock Ibis, qty 27, status held. Ticket P815 says dock Reed, qty 13, status sent. Extract P814.',
    "python": "Write only a Python function named ceil_batches(n, size) returning the ceiling of n/size for nonnegative integer n and positive integer size. Use integer arithmetic. Omit Markdown.",
    "prose": "Write two short sentences describing a heron waiting for a ferry in fog. Include the words heron and ferry. Omit a title.",
}


def check(name, text):
    if name == "extraction":
        try:
            return json.loads(text) == {"dock": "Ibis", "qty": 27, "status": "held"}
        except ValueError:
            return False
    if name == "python":
        try:
            [fn] = ast.parse(text).body
            if not isinstance(fn, ast.FunctionDef) or fn.name != "ceil_batches" or [a.arg for a in fn.args.args] != ["n", "size"]:
                return False
            [result] = fn.body
            if not isinstance(result, ast.Return):
                return False
            for size in (1, 3, 8, 47):
                for n in (0, 1, size - 1, size, size + 1, 2**60 + 7):
                    if integer_expr(result.value, {"n": n, "size": size}) != (n + size - 1) // size:
                        return False
            return True
        except (SyntaxError, ValueError, KeyError, ArithmeticError):
            return False
    return all(w in text.lower() for w in ("heron", "ferry"))


def integer_expr(node, names):
    """Evaluate a returned integer formula without executing generated Python."""
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -integer_expr(node.operand, names)
    if isinstance(node, ast.BinOp):
        operation = {ast.Add: operator.add, ast.Sub: operator.sub,
                     ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}[type(node.op)]
        return operation(integer_expr(node.left, names), integer_expr(node.right, names))
    raise ValueError("Unsupported return expression")


@lru_cache(maxsize=4)
def served_model(base):
    with urlopen(base + "/v1/models", timeout=10) as res:
        model, = json.load(res)["data"]
    if model["id"] not in ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4.1-Flash-1214"):
        raise ValueError("Expected one DeepSeek V4.1 Flash model")
    return model["id"]


def request(base, prompt, profile, budget=80, cache_key=None):
    req = {"model": served_model(base), "messages": [{"role": "user", "content": prompt}],
           "temperature": 0, "max_tokens": budget, "benchmark_kernel": profile}
    if cache_key:
        req["prompt_cache_key"] = cache_key
    body = json.dumps(req).encode()
    start = time.perf_counter()
    with urlopen(Request(base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}), timeout=3600) as res:
        d = json.load(res)
    return d, time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="http://127.0.0.1:8217")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--profiles", nargs=2, default=["reference", "native"])
    args = ap.parse_args()
    for profile in args.profiles:
        request(args.base, "Reply with a single word for a small stream.", profile, 6)
    expected, speeds = {}, {}
    for trial in range(args.trials):
        for index, (name, prompt) in enumerate(CASES.items()):
            order = args.profiles if (trial + index) % 2 == 0 else args.profiles[::-1]
            for profile in order:
                d, elapsed = request(args.base, prompt, profile)
                evidence = d["benchmark"]
                answer = d["choices"][0]["message"]["content"]
                ids = evidence["ids"]
                same = ids == expected.setdefault(name, ids)
                rate = (len(ids) - 1) / evidence["decode_s"] if len(ids) > 1 else 0
                speeds.setdefault((name, profile), []).append(rate)
                print(json.dumps(dict(task=name, trial=trial+1, profile=profile, **d["usage"],
                         decode_tps=rate, ttft_s=evidence["first_s"], http_s=elapsed,
                         accepted=evidence.get("accepted"), proposed=evidence.get("proposed"),
                         greedy_match=same, task_check=check(name, answer), answer=answer, ids=ids)), flush=True)
                if not same or not check(name, answer):
                    raise SystemExit(f"Greedy output or task check failed on {name}")
    print(json.dumps({"median_decode_tps": {f"{task}.{profile}": statistics.median(rates)
                                          for (task, profile), rates in speeds.items()}}), flush=True)


if __name__ == "__main__":
    main()
