"""Replay the archived Ergo draft-width prompts and validate DeepSeek's greedy outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from bench import request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ergo"))
from audit_fresh import arithmetic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8217")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=91537)
    parser.add_argument("--profiles", nargs="+", default=["compiled", "verified3", "verified5"])
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Provide at least one trial")
    for index, (task, messages, check) in enumerate(arithmetic(args.seed)):
        prompt = messages[0]["content"]
        ordinary, _ = request(args.base, prompt, "compiled", 128)
        expected = ordinary["benchmark"]["ids"]
        for trial in range(args.trials):
            offset = (index + trial) % len(args.profiles)
            for profile in args.profiles[offset:] + args.profiles[:offset]:
                result, elapsed = request(args.base, prompt, profile, 128)
                stats, usage = result["benchmark"], result["usage"]
                ids = stats["ids"]
                answer = result["choices"][0]["message"]["content"]
                same, correct = ids == expected, bool(check(answer))
                print(json.dumps(dict(task=task, trial=trial+1, profile=profile, seed=args.seed,
                          prompt_tokens=usage["prompt_tokens"], output_tokens=len(ids),
                          cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
                          first_s=stats["first_s"], http_s=elapsed, decode_s=stats["decode_s"],
                          decode_tps=(len(ids)-1)/stats["decode_s"] if len(ids)>1 else 0,
                          prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                          answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                          accepted=stats.get("accepted"), proposed=stats.get("proposed"),
                          greedy_match=same, task_check=correct, ids=ids)), flush=True)
                if not (same and correct):
                    raise SystemExit(f"{task} failed with {profile}")


if __name__ == "__main__":
    main()
