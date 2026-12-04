"""Stage and time a native RDMA binary on an existing six-host mesh."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
import sys

from hexa.ernie.cluster import tunnels
from hexa.ernie.topology import ssh


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("library", type=Path, nargs="?", help="Omit for a statically linked transport")
    parser.add_argument("--hostfile", type=Path, default=Path.home() / "ernie-mlx/hostfiles/six.json")
    parser.add_argument("--port", type=int, default=33801)
    parser.add_argument("--pairs", action="store_true", help="Also time individual links using the setup socket for rendezvous")
    parser.add_argument("--write-hostfile", type=Path, help="Measure the three peer permutations and write a new, unused hostfile path")
    parser.add_argument("--protocol", action="store_true", help="Compare striped and coalesced six-way sums in alternating order")
    parser.add_argument("--gpu-broadcast", action="store_true", help="Time one GPU producer through all five peer GPU acknowledgments")
    parser.add_argument("--metal-handoff", action="store_true", help="Compare command submissions with Metal shared events")
    parser.add_argument("--bandwidth", action="store_true", help="Verify and time direct payloads in all 30 directions")
    parser.add_argument("--compare-credits", action="store_true", help="Compare one and four receive credits on every link in A/B/B/A order")
    parser.add_argument("--preposted", action="store_true", help="Time causally dependent echoes with receive work posted in advance")
    parser.add_argument("--echo-bytes", type=int, choices=(4,4096), default=4096,
                        help="Submitted work-request length for the four-byte preposted echo")
    parser.add_argument("--interactive", action="store_true", help="Run the diagnostic thread at macOS user-interactive QoS")
    args = parser.parse_args()
    if args.echo_bytes != 4096 and not args.preposted:
        parser.error("--echo-bytes requires --preposted")
    if sum(bool(x) for x in (args.write_hostfile, args.pairs, args.preposted, args.compare_credits, args.bandwidth, args.metal_handoff, args.gpu_broadcast, args.protocol)) > 1:
        parser.error("Use the measured hostfile for a separate timed run")
    if not 1024 <= args.port <= 65534:
        parser.error("Choose an unprivileged coordinator port")
    hosts = json.loads(args.hostfile.read_text())
    if len(hosts) != 6:
        parser.error("The latency benchmark requires six ranks")
    fabric = json.dumps([h["rdma"] for h in hosts]).encode()
    files = {"rdma_latency": args.binary.read_bytes(), "fabric.json": fabric}
    files["rdma-ports.txt"] = ("\n".join(" ".join(p or "-" for p in h["rdma"]) for h in hosts) + "\n").encode()
    dynamic = "@rpath/libjaccl.dylib" in subprocess.check_output(["otool","-L",args.binary], text=True)
    if dynamic != bool(args.library):
        parser.error("Supply the library for a dynamic probe, or omit it for the standalone binary")
    if args.library:
        files["libjaccl.dylib"] = args.library.read_bytes()
    sums = {name: digest(data) for name, data in files.items()}
    identity = digest(json.dumps(sums, sort_keys=True).encode())
    directory = f"ergo-bench/latency/{identity}"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.mode = 0o755 if name == "rdma_latency" else 0o644
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    archive = buf.getvalue()
    checksums = "\n".join(f"{sha}  {name}" for name, sha in sums.items())
    def stage(host):
        command = f"""set -eu
cd "$HOME"
mkdir -p {directory}
cd {directory}
tmp=$(mktemp -d .stage.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
tar -xf - -C "$tmp"
for f in {" ".join(files)}; do
    ln "$tmp/$f" "$f" 2>/dev/null || test -f "$f"
done
shasum -a 256 -c - >/dev/null <<'SUMS'
{checksums}
SUMS"""
        subprocess.run([ssh(), "-o", "BatchMode=yes", host["ssh"], command],
                       input=archive, check=True, timeout=20)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(stage, hosts))

    pair_control = "export ERGO_PROBE_PAIRS=1" if args.pairs else ""
    if args.compare_credits:
        pair_control = "export ERGO_PROBE_CREDITS=1"
    if args.protocol:
        pair_control = "export ERGO_PROBE_PROTOCOL=1"
    if args.gpu_broadcast:
        pair_control = "export ERGO_PROBE_BROADCAST=1"
    if args.metal_handoff:
        pair_control = "export ERGO_PROBE_HANDOFF=1"
    if args.bandwidth:
        pair_control = "export ERGO_PROBE_BANDWIDTH=1"
    if args.preposted:
        pair_control = "export ERGO_PROBE_PREPOST=1" + (" ERGO_PROBE_TINY=1" if args.echo_bytes == 4 else "")
    if args.write_hostfile:
        pair_control = "export ERGO_PROBE_MAP_ONLY=1"
    if args.interactive:
        pair_control += "\nexport ERGO_PROBE_INTERACTIVE=1"
    def run(rank):
        command = f"""set -eu
cd "$HOME/{directory}"
{pair_control}
export JACCL_RANK={rank} JACCL_COORDINATOR=127.0.0.1:{args.port} JACCL_IBV_DEVICES=fabric.json
/usr/bin/caffeinate -u -t 2 >/dev/null 2>&1 &
exec /usr/bin/caffeinate -is ./rdma_latency"""
        result = subprocess.run([ssh(), "-o", "BatchMode=yes", hosts[rank]["ssh"], command],
                                capture_output=True, text=True, timeout=175)
        if result.returncode:
            print(f"rank {rank} returned {result.returncode}: {result.stderr.strip()}", file=sys.stderr, flush=True)
        return result

    # The SSH forwards carry setup traffic. JACCL opens the Thunderbolt RDMA devices for data.
    with tunnels(hosts, args.port), ThreadPoolExecutor(6) as pool:
        if hosts[0]["ssh"] not in ("127.0.0.1", "localhost"):
            raise ValueError("Run on rank zero so that coordinator readiness can be checked locally")
        listener = ["lsof", "-nP", f"-iTCP:{args.port}", "-sTCP:LISTEN", "-t"]
        if subprocess.run(listener, capture_output=True).stdout.strip():
            raise RuntimeError("Coordinator port is already in use")
        leader = pool.submit(run, 0)
        deadline = time.monotonic() + 12
        while not subprocess.run(listener, capture_output=True).stdout.strip():
            if leader.done() or time.monotonic() >= deadline:
                raise RuntimeError("Rank zero did not begin listening")
            time.sleep(0.05)
        peers = [pool.submit(run, rank) for rank in range(1, 6)]
        results = [future.result() for future in [leader, *peers]]
    errors = []
    maps = {r: [] for r in range(6)}
    timed_ops = set()
    profiles = set()
    for rank, result in enumerate(results):
        receipt = False
        for line in result.stdout.splitlines():
            row = json.loads(line)
            op = row.get("op")
            if op and op != "rank_map":
                timed_ops.add(op)
            if op == "all_sum":
                profiles.add(row.get("profile", -1))
            row.update(transport=sums.get("libjaccl.dylib"), binary=sums["rdma_latency"],
                       linkage="dynamic" if dynamic else "embedded",
                       qos="user-interactive" if args.interactive else "default")
            if row.get("op") == "rank_map":
                if row["rank"] != rank:
                    raise RuntimeError("Received a receipt from an unexpected rank")
                maps[rank].append(tuple(i - 100 - 10 * row["pass"] for i in row["peers"]))
            print(json.dumps(row), flush=True)
            receipt |= row.get("complete_rank") == rank
        if result.returncode or not receipt:
            errors.append(f"rank {rank} status {result.returncode}: {result.stderr.strip()}")
    if errors:
        raise SystemExit("\n".join(errors))
    if ((args.compare_credits and timed_ops != {"credit_echo"})
            or (args.protocol and (timed_ops != {"all_sum"} or profiles != {1, 2}))
            or (args.gpu_broadcast and timed_ops != {"gpu_broadcast"})
            or (args.metal_handoff and timed_ops != {"metal_handoff"})
            or (args.bandwidth and timed_ops != {"confirmed_transfer"})):
        raise RuntimeError("The binary did not execute the requested diagnostic")
    if args.write_hostfile:
        for rank, row in enumerate(hosts):
            seen = maps[rank]
            if (len(seen) != 3 or len(set(seen)) != 1 or sorted(seen[0]) != list(range(6))
                    or seen[0][rank] != rank):
                raise RuntimeError("Unstable peer permutation; hostfile was not written")
            row["rdma"] = [row["rdma"][seen[0].index(i)] for i in range(6)]
        with args.write_hostfile.open("x") as output:
            json.dump(hosts, output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
