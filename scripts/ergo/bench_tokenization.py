"""Time request validation and exact checkpoint tokenization, independently of inference."""
import argparse
from hashlib import sha256
from array import array
import json
from pathlib import Path
from time import perf_counter

from bench_long_decode import make_case
from serve_ergo import Format


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=100000)
    parser.add_argument("--trials", type=int, default=7)
    args = parser.parse_args()
    fmt = Format(Path.home() / "models/Ergo")
    messages, _ = make_case(fmt, args.window, 200)
    body = {"messages": messages}
    for trial in range(args.trials):
        for cached in (False,True):
            if not cached:
                fmt.cached_encoding.cache_clear()
            start = perf_counter()
            ids, _ = fmt.prompt(body,True)
            elapsed = perf_counter() - start
            if len(ids) != args.window - 200:
                raise ValueError("Unexpected token count")
            print(json.dumps({"trial":trial+1,"cached":cached,"tokens":len(ids),"seconds":elapsed,
                              "token_id_sha256":sha256(array("I",ids).tobytes()).hexdigest()}),flush=True)


if __name__ == "__main__":
    main()
