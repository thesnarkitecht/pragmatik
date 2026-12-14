"""Run identical greedy text requests on expert-parallel ranks under mlx.launch."""
import argparse
import json
from pathlib import Path
import time

import mlx.core as mx

from bench import CASES, check
from hexa.comm import Comm
from hexa.deepseek41.generate import TextDecoder
from hexa.deepseek41.model import load_text
from hexa.deepseek41.revision import ENGINE_REVISION
from hexa.deepseek41.snapshot import identify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--checkpoint", default="~/models/DeepSeek-V4.1-Flash-1017")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--layout", choices=("rows", "experts"), default="rows")
    p.add_argument("--profile", choices=("native", "verified2", "verified3", "adaptive"), default="native")
    p.add_argument("--serve", type=int, metavar="PORT")
    p.add_argument("--context", type=int, default=100000)
    p.add_argument("--benchmark-profiles", action="store_true")
    p.add_argument("--run-id", default="")
    a = p.parse_args()
    if a.serve:
        from worker_guard import claim
        # Retain the file descriptor for the life of this rank.
        serving_lease = claim(a.serve, a.run_id)
    comm = Comm(mx.distributed.init(strict=True, backend="jaccl"))
    if comm.size != a.ranks:
        raise RuntimeError(f"Expected {a.ranks} ranks, got {comm.size}")
    comm.warmup()
    builds = comm.gather(mx.array(list(bytes.fromhex(ENGINE_REVISION)), dtype=mx.int32))
    if not mx.all(builds == builds[0]).item():
        raise RuntimeError("All ranks must run the same DeepSeek kernel revision")
    root = Path(a.checkpoint).expanduser()
    checkpoint_id = mx.array(list(identify(root).model_id.encode()), dtype=mx.int32)
    releases = comm.gather(checkpoint_id)
    if not mx.all(releases == releases[0]).item():
        raise RuntimeError("DeepSeek ranks selected different snapshots")
    mx.set_cache_limit(512 * 1024**2)
    limit = mx.device_info()["max_recommended_working_set_size"]
    # Establish residency before loading slices so macOS does not compress early layers
    # while another rank reads its final shard. Allow space for other work on the host.
    draft_bytes = 9_000_000_000 if a.profile != "native" else 0
    expected = 24_000_000_000 + 294_000_000_000 // comm.size + draft_bytes
    mx.set_wired_limit(min(limit, expected + 8 * 1024**3))
    mx.set_memory_limit(min(limit, expected + 20 * 1024**3))

    def progress(n, total):
        if n % 10 == 0:
            print(json.dumps(dict(rank=comm.rank, loaded=n, layers=total)), flush=True)

    model = load_text(root, progress, comm=comm, layout=a.layout)
    decoder = TextDecoder(model, root)
    decoder.set_profile(a.profile)
    mx.set_wired_limit(min(limit, mx.get_active_memory() + 8 * 1024**3))
    if a.serve:
        from hexa.deepseek41.rank_server import RankDecoder
        from hexa.deepseek41.server import serve_decoder
        ranks = RankDecoder(decoder, comm)
        if comm.all_sum(mx.array(1)).item() != a.ranks:
            raise RuntimeError("A rank did not finish loading")
        if comm.rank:
            ranks.work()
        else:
            try:
                serve_decoder(ranks, a.serve, profile=a.profile, context=a.context, ranks=comm.size,
                              benchmark_profiles=a.benchmark_profiles)
            finally:
                ranks.exchange(4, [0, 0, 0, 0])
        serving_lease.close()
        return
    for trial in range(a.trials + 1):
        for task, prompt in CASES.items():
            ids = decoder.prompt_ids([{"role": "user", "content": prompt}])
            mx.eval(comm.all_sum(mx.array(1)))
            start = time.perf_counter()
            out = []
            for token in decoder.tokens(ids, 80):
                if not out:
                    first = time.perf_counter()
                out.append(token)
            end = time.perf_counter()
            text = decoder.tokenizer.decode(out, skip_special_tokens=True)
            print(json.dumps(dict(rank=comm.rank, trial=trial, task=task, profile=a.profile, prompt_tokens=len(ids),
                                  completion_tokens=len(out), ids=out, task_check=check(task, text),
                                  proposed=decoder.proposed, accepted=decoder.accepted,
                                  first_s=first-start, decode_tps=(len(out)-1)/(end-first))),
                  flush=True)


if __name__ == "__main__":
    main()
