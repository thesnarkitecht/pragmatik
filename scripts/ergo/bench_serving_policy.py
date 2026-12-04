"""Pair RDMA and DSpark profiles on the same model, prefix and expected reply."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODEL = "Amazon-FMR/Ergo"


def code(text):
    return text.strip().removeprefix("```python").removesuffix("```").strip()


def exact_function(expected):
    tree = ast.dump(ast.parse(expected))
    def check(text):
        try:
            return ast.dump(ast.parse(code(text))) == tree
        except SyntaxError:
            return False
    return check


def last_fill(text):
    # Evaluate only a restricted integer expression, including modular arithmetic.
    from bench_long_followup import check_arithmetic
    return check_arithmetic(text, "unused_slots", lambda n: (-n) % 137)


def record_json(text):
    try:
        obj = json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())
        return obj == {"ticket":"T-643", "approved":137, "rejected":82}
    except ValueError:
        return False


def post(url, messages, budget, **opts):
    body = dict(model=MODEL, messages=messages, max_tokens=budget, temperature=0, **opts)
    req = Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type":"application/json"})
    start = time.perf_counter()
    with urlopen(req, timeout=2400) as response:
        raw = response.read()
        elapsed = time.perf_counter() - start
    return json.loads(raw), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("short", "long"))
    parser.add_argument("--url", default="http://127.0.0.1:8200")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--compare-coalescing", action="store_true", help="Compare the existing and coalesced C++ transports at the default draft width")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Expected a positive trial count")
    with urlopen(args.url + "/health", timeout=5) as response:
        health = json.load(response)
    if health["ranks"] != 6 or "adaptive_draft_threshold" not in health:
        raise RuntimeError("Expected the six-rank RDMA comparison build")
    from bench_long_followup import correct_function
    policy = [("direct", 7), ("optimized", 7)]
    cases = []
    if args.mode == "long":
        from bench_long_decode import make_case
        from serve_ergo import Format
        initial, expected = make_case(Format(Path.home()/"models/Ergo"), 99200, 200)
        cases.append(("ticket_edit", initial[0]["content"], exact_function(expected)))
        cases.extend([
            ("new_batch_count", "Write a new Python function batch_count(n) for nonnegative n. Return the number of batches needed for n entries, each holding up to the verified cache limit from ticket T-643. Use a single return with integer arithmetic and literal constants. Return only the function.", correct_function),
            ("extract_record", "Return a JSON object with keys ticket, approved, and rejected giving the ticket ID and its two numerical limits from the log. No other text.", record_json),
            ("new_unused_slots", "Write a Python function unused_slots(n) for nonnegative n. Use the approved T-643 limit as the batch size. Return the number of unused slots in the last batch, or zero for an exact multiple, including zero. Use a single integer expression with literal constants and modulo. Return only the function.", last_fill),
        ])
        policy += [("direct", "auto"), ("optimized", "auto")]
    else:
        for case in json.loads((ROOT/"bench-edits.json").read_text()):
            cases.append((case["name"], case["chat"], exact_function(case["expected"])))
        cases.append(("new_batch_count", "Write a Python function batch_count(n) that returns how many batches of up to 137 fit all n entries. Use integer arithmetic and a single return statement. Return only the function.", correct_function))
        cases.append(("new_unused_slots", "Write a Python function unused_slots(n) that returns the unused slots in the last batch of 137 entries for nonnegative n. Return zero for multiples of 137, including zero. Use modulo and one return statement. Return only the function.", last_fill))
    if args.compare_coalescing:
        policy = [("optimized", "auto"), ("coalesced", "auto")]
    metrics_keys = ("cached_prompt_tokens","ttft_s","decode_tok_s","target_ms","drafter_ms",
                    "steps","draft_policy","draft_length","rdma_profile","lookup_blocks","lookup_accepted")
    messages = []
    failed = False
    for case_index, (name, prompt, checker) in enumerate(cases):
        if args.mode == "short":
            messages = []
        messages.append({"role":"user", "content":prompt})
        prime, wall = post(args.url, messages, 1, draft_length=7, rdma_profile="optimized", prompt_lookup=True)
        usage = prime["usage"]
        print(json.dumps(dict(stage="prime", task=name, prompt_tokens=usage["prompt_tokens"],
                              cached_prompt_tokens=prime["metrics"]["cached_prompt_tokens"],
                              ttft_s=prime["metrics"]["ttft_s"],wall_s=wall)),flush=True)
        budget = min(200, health["max_context"] - usage["prompt_tokens"])
        if budget < 64:
            raise ValueError("Too little output room for the task")
        reference = None
        for trial in range(args.trials):
            position = (trial + case_index) % len(policy)
            ordered = policy[position:] + policy[:position]
            for transport, width in ordered:
                data, wall = post(args.url, messages, budget, draft_length=width, rdma_profile=transport, prompt_lookup=True)
                answer = data["choices"][0]["message"]["content"]
                if reference is None:
                    reference = answer
                metrics = data["metrics"]
                expected_width=3 if width=="auto" and usage["prompt_tokens"]>=health["adaptive_draft_threshold"] else (health["draft_length"] if width=="auto" else width)
                if metrics["draft_length"] != expected_width:
                    raise RuntimeError("The server did not apply the requested draft policy")
                if metrics["rdma_profile"] != transport or metrics["cached_prompt_tokens"] != usage["prompt_tokens"]:
                    raise RuntimeError("Different transport or prefix-cache state than requested")
                correct = checker(answer)
                match = answer == reference
                failed |= not correct or not match
                print(json.dumps(dict(stage="warm", task=name, trial=trial+1, width=width,
                                      correct=correct, same_text=match, answer=answer,
                                      sha256=hashlib.sha256(answer.encode()).hexdigest(),
                                      revision=health["kernel_revision"], transport_revision=health["transport_revision"],
                                      wall_s=wall, **data["usage"], **{k:metrics[k] for k in metrics_keys})),flush=True)
        messages.append({"role":"assistant", "content":reference})
    if failed:
        raise SystemExit("One or more profiles changed the output or missed an expected answer")


if __name__ == "__main__":
    main()
