"""Serve or benchmark DeepSeek on a Pragmatik Thunderbolt hostfile."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import shlex
import subprocess
import sys
from uuid import uuid4

from bench import CASES
from hexa.ernie.cluster import coordinated
from hexa.ernie.topology import backend, remote_shell


def release_workers(hosts, checkout, port, run_id):
    script = Path(checkout) / "scripts/deepseek41/worker_guard.py"
    # Teardown uses only the standard library, including after a worker wrapper
    # failed to start. A missing checkout could not have acquired a worker lease.
    stop = shlex.join(["python3", str(script), str(port), run_id])
    command = f"if test -f {shlex.quote(str(script))}; then {stop}; fi"
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        list(pool.map(lambda h: remote_shell(h["ssh"], command, timeout=20), hosts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hostfile", type=Path)
    parser.add_argument("--checkout", default="src/pragmatik", help="matching checkout path relative to each worker's home")
    parser.add_argument("--worker", default="hexa-venv/bin/python", help="Python executable or its RDMA wrapper on each worker")
    parser.add_argument("--checkpoint", default="~/models/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--coordinator-port", type=int, default=33427)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--layout", choices=("rows", "experts"), default="rows")
    parser.add_argument("--profile", choices=("native", "verified2", "verified3", "adaptive"), default="native")
    parser.add_argument("--serve", type=int, metavar="PORT", help="serve OpenAI-compatible chat on the leader")
    parser.add_argument("--context", type=int, default=100000)
    parser.add_argument("--benchmark-profiles", action="store_true")
    args = parser.parse_args()
    hosts = json.loads(args.hostfile.read_text())
    if len(hosts) < 2 or backend(hosts) != "jaccl" or args.trials < 1:
        parser.error("Provide a multi-rank Thunderbolt RDMA hostfile and a positive trial count")
    worker_script = str(Path(args.checkout) / "scripts/deepseek41/bench_ranks.py")
    # GPU spin fences stalled on repeated four-rank verification while peers waited
    # in all_gather. Use Metal events on distributed workers. Single-GPU runs are independent.
    cmd = [str(Path(sys.executable).parent / "mlx.launch"), "--backend", "jaccl",
           "--hostfile", str(args.hostfile.resolve()), "--starting-port", str(args.coordinator_port),
           "--env", "MLX_METAL_FAST_SYNCH=0", "--env", "PYTHONUNBUFFERED=1", "--env", "PYTHONPATH=" + args.checkout,
           "--", args.worker, worker_script, "--ranks", str(len(hosts)), "--trials", str(args.trials),
           "--checkpoint", args.checkpoint, "--layout", args.layout, "--profile", args.profile]
    if args.serve is not None:
        if not 1 <= args.serve <= 65535 or args.serve == args.coordinator_port or args.context < 1:
            parser.error("Choose a distinct HTTP port and a positive context budget")
        run_id = uuid4().hex
        cmd.extend(["--serve", str(args.serve), "--context", str(args.context), "--run-id", run_id])
        if args.benchmark_profiles:
            cmd.append("--benchmark-profiles")
    seen, expected = set(), {}
    with ExitStack() as stack:
        if args.serve:
            stack.callback(release_workers, hosts, args.checkout, args.serve, run_id)
        child = stack.enter_context(coordinated(cmd, hosts, args.coordinator_port, cwd=Path.home(),
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True))
        for line in child.stdout:
            print(line, end="", flush=True)
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "ids" in row:
                seen.add((row["rank"], row["trial"], row["task"]))
                if not row["task_check"] or row["ids"] != expected.setdefault(row["task"], row["ids"]):
                    raise RuntimeError(f"Output mismatch on rank {row['rank']} for {row['task']}")
        if child.wait():
            raise SystemExit("A distributed worker failed")
    if args.serve is None and len(seen) != len(hosts) * (args.trials + 1) * len(CASES):
        raise SystemExit("Missing benchmark receipts from one or more ranks")


if __name__ == "__main__":
    main()
