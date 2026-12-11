"""Time retrieval from a fresh, long ledger. Report the server's actual token counts."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

from tokenizers import Tokenizer

from bench import request


def ledger(tokenizer, target, record=False):
    question = "\nWhat is the dispatch code for crate Alder? Reply only with the code."
    prefix = "Dispatch ledger. The dispatch code for crate Alder is ORCHID-739.\n"
    if record:
        prefix += "Alder was inspected by Inez. Its status is awaiting signoff. It contains 37 pieces at bay Fir-8.\n"
        question = ("\nFor crate Alder, return only a JSON object with keys code, inspector, status, pieces and bay. "
                    "Copy the recorded strings exactly. Use an integer for pieces.")
    rows = [f"Inventory record {i}: crate Birch-{i} cleared inspection at station {i % 19}.\n"
            for i in range(target // 8 + 1)]
    tokens = tokenizer.encode("".join(rows), add_special_tokens=False).ids
    overhead = len(tokenizer.encode(prefix + question, add_special_tokens=False).ids)
    return prefix + tokenizer.decode(tokens[:target - overhead], skip_special_tokens=False) + question


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="directory containing the original tokenizer.json")
    p.add_argument("--base", default="http://127.0.0.1:8217")
    p.add_argument("--tokens", type=int, nargs="+", default=[99950], help="approximate prompt sizes before chat formatting")
    p.add_argument("--profile", default="native")
    p.add_argument("--reuse", action="store_true", help="repeat each request with a new per-test prompt cache key")
    p.add_argument("--record", action="store_true", help="retrieve five fields as JSON for a longer decode sample")
    args = p.parse_args()
    tok = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    for target in args.tokens:
        limit = 99840 if args.record else 99950
        if not 128 <= target <= limit:
            p.error(f"use 128 to {limit} tokens to leave room for the chat template and output")
        prompt = ledger(tok, target, args.record)
        key = str(uuid4()) if args.reuse else None
        expected = None
        for attempt in range(2 if args.reuse else 1):
            answer, elapsed = request(args.base, prompt, args.profile, 96 if args.record else 24, cache_key=key)
            evidence = answer["benchmark"]
            count = answer["usage"]["completion_tokens"]
            content = answer["choices"][0]["message"]["content"]
            retrieved = content.strip() == "ORCHID-739"
            if args.record:
                try:
                    retrieved = json.loads(content) == {"code": "ORCHID-739", "inspector": "Inez",
                                                        "status": "awaiting signoff", "pieces": 37, "bay": "Fir-8"}
                except ValueError:
                    retrieved = False
            if expected is None:
                expected = evidence["ids"]
            print(json.dumps(dict(profile=args.profile, attempt=attempt + 1, **answer["usage"], answer=content,
                                  retrieved=retrieved, first_s=evidence["first_s"],
                                  decode_tps=(count - 1) / evidence["decode_s"] if count > 1 else None,
                                  http_s=elapsed, ids=evidence["ids"])), flush=True)
            if expected != evidence["ids"] or not retrieved:
                raise SystemExit("Retrieval or greedy replay failed")
            if attempt and not answer["usage"]["prompt_tokens_details"]["cached_tokens"]:
                raise SystemExit("The replay missed the prefix cache")


if __name__ == "__main__":
    main()
