"""Compare first visible text and full-request throughput using identical fresh prompts."""
import argparse
import json
import time
from urllib.request import Request, urlopen

from bench import CASES, check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["deepseek", "ernie"])
    p.add_argument("--base", help="OpenAI-compatible base including /v1")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--series", default="A17", help="use the same new series for both models")
    p.add_argument("--profile", help="DeepSeek benchmark profile when the server enables per-request selection")
    args = p.parse_args()
    ernie = args.model == "ernie"
    model = "ERNIE-5.5-Flash-Preview" if ernie else "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    base = args.base or f"http://127.0.0.1:{8199 if ernie else 8217}/v1"
    for trial in range(args.trials):
        for index, (name, prompt) in enumerate(CASES.items()):
            content = f"Request {args.series}-{trial}-{index}.\n{prompt}"
            body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0,
                    "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 80}
            if ernie:
                body["reasoning_effort"] = "none"
            elif args.profile:
                body["benchmark_kernel"] = args.profile
            req = Request(base + "/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
            parts, usage, first, finished = [], None, None, False
            start = time.perf_counter()
            with urlopen(req, timeout=1800) as res:
                for line in res:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        finished = True
                        break
                    event = json.loads(data)
                    usage = event.get("usage") or usage
                    for c in event.get("choices", []):
                        part = c.get("delta", {}).get("content")
                        if part:
                            if first is None:
                                first = time.perf_counter()
                            parts.append(part)
            elapsed = time.perf_counter() - start
            if not finished or usage is None or first is None:
                raise RuntimeError("The server did not complete the stream with text and token usage")
            text = "".join(parts)
            print(json.dumps(dict(model=model, profile=args.profile or "serving-default",
                                  trial=trial+1, task=name, task_check=check(name, text),
                                  prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                                  cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                                  first_visible_s=first-start, http_s=elapsed,
                                  full_http_tps=usage["completion_tokens"]/elapsed,
                                  text_bytes_per_s=len(text.encode())/elapsed, answer=text)), flush=True)


if __name__ == "__main__":
    main()
