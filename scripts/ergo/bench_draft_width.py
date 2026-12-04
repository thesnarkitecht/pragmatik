"""Compare serving draft widths on cached, newly generated arithmetic functions."""
import argparse
import hashlib
import json
from urllib.request import urlopen

from audit_fresh import arithmetic
from bench_serving_policy import post


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8200")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=91537)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Provide at least one trial")
    with urlopen(args.url + "/health", timeout=5) as response:
        health = json.load(response)
    if not health.get("physical_peer_order_verified"):
        raise RuntimeError("Physical rank order is unverified")
    failed = False
    for index, (name, messages, check) in enumerate(arithmetic(args.seed)):
        post(args.url, messages, 1, prompt_lookup=False)
        reference = None
        widths = (3, 5, 7)
        for trial in range(args.trials):
            offset = (trial + index) % len(widths)
            for width in widths[offset:] + widths[:offset]:
                data, wall = post(args.url, messages, 128, prompt_lookup=False, draft_length=width)
                answer = data["choices"][0]["message"]["content"]
                if reference is None:
                    reference = answer
                stats, usage = data["metrics"], data["usage"]
                if stats["cached_prompt_tokens"] != usage["prompt_tokens"] or stats["draft_length"] != width:
                    raise RuntimeError("The provider did not apply the requested cache and draft settings")
                correct, identical = bool(check(answer)), answer == reference
                failed |= not correct or not identical
                print(json.dumps(dict(task=name, trial=trial+1, width=width, correct=correct,
                                      same_text=identical, prompt=usage["prompt_tokens"],
                                      tokens=usage["completion_tokens"], decode_tok_s=stats["decode_tok_s"],
                                      wall_s=round(wall, 5), sha256=hashlib.sha256(answer.encode()).hexdigest())),
                      flush=True)
    if failed:
        raise SystemExit("A completion failed its arithmetic or byte-equivalence check")


if __name__ == "__main__":
    main()
