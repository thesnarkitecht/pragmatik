"""Measure completed draft and target GPU work on a running single-rank benchmark server."""
import argparse
import json

from bench import CASES, check, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8217")
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Use at least one trial")
    for task, prompt in CASES.items():
        ordinary, _ = request(args.base, prompt, "compiled")
        expected = ordinary["benchmark"]["ids"]
        request(args.base, prompt, "verified3_phases")
        for trial in range(1, args.trials + 1):
            result, _ = request(args.base, prompt, "verified3_phases")
            stats = result["benchmark"]
            times = stats["phase_s"]
            if not (len(times["draft"]) == len(times["verify"]) == len(stats["accepted"])):
                raise RuntimeError(f"Phase instrumentation missed a round on {task}")
            if stats["ids"] != expected or not check(task, result["choices"][0]["message"]["content"]):
                raise RuntimeError(f"Greedy output or task check failed on {task}")
            print(json.dumps(dict(task=task, trial=trial, profile="verified3_phases",
                                  prompt_tokens=result["usage"]["prompt_tokens"], ids=expected,
                                  accepted=stats["accepted"], proposed=stats["proposed"], phase_s=times)),
                  flush=True)


if __name__ == "__main__":
    main()
