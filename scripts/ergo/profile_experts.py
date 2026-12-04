"""Count trained experts selected by Ergo on four real Python continuations."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    url = "http://127.0.0.1:8200"
    with urlopen(url + "/health", timeout=5) as response:
        health = json.load(response)
    cases = json.loads(Path(__file__).with_name("bench-cases.json").read_text())
    for case in cases:
        base = {"model": "Amazon-FMR/Ergo", "prompt": case["prompt"], "temperature": 0,
                "draft_length": 7, "rdma_profile": "optimized", "prompt_lookup": True}
        def request(**options):
            req = Request(url + "/v1/completions", data=json.dumps({**base, **options}).encode(),
                          headers={"Content-Type":"application/json"})
            with urlopen(req, timeout=200) as response:
                return json.load(response)
        request(max_tokens=1)
        data = request(max_tokens=96, trace_experts=True)
        metrics = data["metrics"]
        counts = metrics["expert_route_counts"]
        if (metrics["cached_prompt_tokens"] != data["usage"]["prompt_tokens"]
                or len(counts) != 63 or any(len(layer) != 256 or sum(layer) <= 0 for layer in counts)
                or len({sum(layer) for layer in counts}) != 1):
            raise RuntimeError("Incomplete routing trace")
        print(json.dumps({"task":case["name"],"revision":health["kernel_revision"],
                          "transport_revision":health["transport_revision"],
                          "sha256":hashlib.sha256(data["choices"][0]["text"].encode()).hexdigest(),
                          "usage":data["usage"],"target_rows":sum(counts[0])//8,
                          "expert_route_counts":counts}),flush=True)


if __name__ == "__main__":
    main()
