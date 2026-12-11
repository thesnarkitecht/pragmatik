"""Audit cold HTTP output speed, real ANE dispatch and prompt reading on one loaded Ergo release."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from urllib.request import urlopen

from bench_long_followup import check_arithmetic


def arithmetic(seed):
    rng = random.Random(seed)
    size, offset = rng.randint(57, 181), rng.randint(3, 23)
    tasks = [
        ("batch_count", "how many batches of up to 137 items are needed for n items", lambda n: (n+136)//137),
        ("unused_slots", "how many slots are unused in the last 137-item batch, with zero for exact multiples", lambda n: (-n)%137),
        ("block_offset", f"the offset after advancing n positions in a circular block of {size} positions from offset {offset}", lambda n: (n+offset)%size),
        ("page_index", f"the zero-based page number of item n when item zero starts at offset {offset} and each page has {size} slots", lambda n: (n+offset)//size),
    ]
    inputs = (0, 1, 136, 137, 138, 274, size-offset-1, size-offset, size-offset+1, size*3, 10001)
    for name, problem, expected in tasks:
        prompt = f"Write a Python function {name}(n) that returns {problem}. Assume n is a nonnegative integer. Use a single return with integer arithmetic and literal constants. Return only the function."
        yield name, [{"role":"user", "content":prompt}], lambda text, f=expected, op=name: check_arithmetic(text, op, f, inputs)


def prefill_cases(fmt):
    from bench_agent import trace

    # Exact multiples and a 32-row tail exercise the two real prefill paths.
    for length in (2304, 2336):
        messages = trace(fmt, length)
        original = messages[-1]["content"]
        for padding in range(64):
            messages[-1]["content"] = "log " * padding + original
            if len(fmt.prompt({"messages": messages}, True)[0]) == length:
                break
        else:
            raise ValueError(f"Could not construct the requested {length}-token trace")
        def check(text):
            try:
                return json.loads(text) == {"owner":"Rowan", "dock":"14C"}
            except ValueError:
                return False
        yield f"read_{length}", messages, check


def main():
    from bench_serving_policy import post
    from serve_ergo import Format

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("cold-code", "ane-code", "ane-prefill"))
    p.add_argument("--url", default="http://127.0.0.1:8200")
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--seed", type=int, default=71984)
    args = p.parse_args()
    if args.trials < 1:
        p.error("Use a positive trial count")
    with urlopen(args.url+"/health", timeout=5) as resp:
        health = json.load(resp)
    if health["ranks"] != 6 or not health["physical_peer_order_verified"]:
        raise RuntimeError("Expected a verified six-Studio endpoint")
    fmt = Format(Path.home()/"models/Ergo")
    fresh = args.mode == "cold-code"
    prefill = args.mode == "ane-prefill"
    profiles = [("optimized", False), ("coalesced", False)] if fresh else [("coalesced", False), ("coalesced", True)]
    cases = list(prefill_cases(fmt) if prefill else arithmetic(args.seed))
    if args.mode == "ane-code":
        cases = cases[:2]
    eviction = [{"role":"user", "content":"Reply with the word ice."}]
    failed = False
    for index, (name, messages, check) in enumerate(cases):
        expected_prompt = len(fmt.prompt({"messages":messages}, True)[0])
        reference = None
        for trial in range(args.trials):
            order = profiles if (trial+index)%2 == 0 else profiles[::-1]
            for transport, ane in order:
                opts = dict(rdma_profile=transport, ane_draft=ane, prompt_lookup=False, draft_length=7)
                warm = args.mode == "ane-code"
                post(args.url, messages if warm else eviction, 1, **opts)
                result, wall = post(args.url, messages, 1 if prefill else 128, **opts)
                answer = result["choices"][0]["message"]["content"]
                visible = len(fmt.tokenizer.encode(answer, add_special_tokens=False).ids)
                metrics = result["metrics"]
                complete_answer = answer
                if prefill:
                    replay, _ = post(args.url, messages, 32, **opts)
                    complete_answer = replay["choices"][0]["message"]["content"]
                    if replay["metrics"]["cached_prompt_tokens"] != expected_prompt:
                        raise RuntimeError("The untimed retrieval check lost its warm prefix")
                correct = check(complete_answer) and complete_answer.startswith(answer)
                if reference is None:
                    reference = answer
                same = answer == reference
                counts = metrics["ane_blocks"]
                expected_blocks = (int(ane and expected_prompt%256 in (8,32)) if prefill else None)
                dispatch_ok = counts == expected_blocks if prefill else ((counts > 0) == ane)
                verified = (result["usage"]["prompt_tokens"] == expected_prompt
                            and metrics["cached_prompt_tokens"] == (expected_prompt if warm else 0)
                            and metrics["lookup_accepted"] == metrics["prompt_lookup_tokens"] == 0
                            and metrics["rdma_profile"] == transport and dispatch_ok)
                row = dict(task=name, trial=trial+1, mode=args.mode, seed=args.seed, ane_requested=ane,
                           prompt_sha256=hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
                           answer=answer, correct=correct, same_text=same, verified=verified,
                           revision=health["kernel_revision"], transport_revision=health["transport_revision"],
                           visible_tokens=visible, wall_s=wall, visible_tok_s=visible/wall,
                           **result["usage"], **metrics)
                if not prefill:
                    row["prompt"] = messages[0]["content"]
                else:
                    row["retrieval_answer"] = complete_answer
                print(json.dumps(row), flush=True)
                failed |= not (same and correct and verified)
    if failed:
        raise SystemExit("At least one output, cache state or device check failed; all trials are recorded")


if __name__ == "__main__":
    main()
