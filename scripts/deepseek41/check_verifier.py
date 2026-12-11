"""Check greedy output, early stopping, and cache boundaries against ordinary decoding."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
from bench import request
from bench_context import ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--profile", default="verified3")
    parser.add_argument("--base", default="http://127.0.0.1:8217")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    cases = [
        ("short-eos", "What is 7 times 8? Reply only with the decimal number.", 8),
        ("one-token", "Write a definition of a spline in two sentences.", 1),
        ("agent", "A job log shows exit 137, 98% memory, and normal network. Write one sentence giving the likely cause and the first metric to check.", 60),
        ("unicode", "Return only JSON with key city and value Zürich. Preserve the umlaut.", 32),
        ("code", "Write only a Python function that returns the first nonempty string in a sequence, or an empty string.", 68),
    ]
    for length in (123, 125, 252, 255, 509, 1021):
        cases.append((f"ledger-{length}", ledger(tokenizer, length), 16))
    for task, prompt, budget in cases:
        expected = None
        for profile in ("native", args.profile):
            result, _ = request(args.base, prompt, profile, budget)
            ids = result["benchmark"]["ids"]
            answer = result["choices"][0]["message"]["content"].strip()
            reason = result["choices"][0]["finish_reason"]
            if expected is None:
                expected = ids
            ok = (ids == expected
                  and (not task.startswith("ledger") or answer == "ORCHID-739")
                  and (task != "short-eos" or answer == "56")
                  and (task != "one-token" or len(ids) == 1 and reason == "length"))
            print(json.dumps(dict(task=task, profile=profile, prompt_tokens=result["usage"]["prompt_tokens"],
                                  output_tokens=len(ids), ok=ok, reason=reason, ids=ids)), flush=True)
            if not ok:
                raise SystemExit(f"Greedy output or stop condition diverged on {task}")


if __name__ == "__main__":
    main()
