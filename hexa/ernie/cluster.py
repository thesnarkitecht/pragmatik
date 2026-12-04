"""Operate an ERNIE Mac Studio cluster. See the project README for setup."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

from .layout import filenames, layout, resolve_shards
from .topology import backend, discover, on, ssh

MODEL = "ERNIE-5.5-Flash-Preview"
DEFAULT_API = "http://127.0.0.1:8199/v1"

# Fixed prompts for comparing fresh Python generation across serving releases.
PYTHON_TASKS = {
    "merge": "Write a Python function merge_sorted(left, right) to merge two sorted lists. Return only the implementation and two short examples.",
    "intervals": "Implement a Python function coalesce(intervals) that merges overlapping closed integer intervals and returns a new sorted list. Include two short examples. Return only Python code.",
    "lru": "Write a Python class LRUCache with get and put using collections.OrderedDict. Include one usage example. Return only Python code.",
    "parser": "Write a Python function parse_duration(text) that parses strings like 2h15m, 45s and 1h3s into total seconds and rejects malformed input. Include two examples. Return only Python code.",
}


def config():
    from .model import Config
    return Config(Path(__file__).parent)


def doctor(args):
    """Runs inside the selected interpreter on each host."""
    from importlib.metadata import version
    import mlx.core as mx
    cfg = config()
    required = filenames(cfg.n_layer)
    weight_paths = {}
    for kind, names in (("trunk", required[:-1]), ("draft", required[-1:])):
        dirs, donors = resolve_shards(args.root, cfg, args.rank, args.size, names)
        if dirs and not donors and len(dirs) == 1 and args.size == 6:
            from .weights import check_file
            for name in names:
                check_file(dirs[0] / name, args.rank, args.size)
        weight_paths[kind] = [str(d) for d in dirs]
    source = False
    index = Path(args.source).expanduser() / "model.safetensors.index.json"
    if not all(weight_paths.values()) and index.is_file():
        files = set(json.loads(index.read_text())["weight_map"].values())
        source = bool(files) and all((index.parent / name).is_file() for name in files)
    tok = Path(args.tokenizer).expanduser()
    busy = False
    lock = Path.home() / ".cache/hexa/ernie-inference.lock"
    if lock.exists():
        with lock.open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                busy = True
    print(json.dumps({"rank": args.rank, "mlx": version("mlx"), "metal": mx.metal.is_available(),
                      "weights": weight_paths,
                      "source_checkpoint": source,
                      "engine_busy": busy, "tokenizer": tok.is_file(),
                      "free_GiB_home": shutil.disk_usage(Path.home()).free // 1024**3}), flush=True)
    if not mx.metal.is_available() or not (all(weight_paths.values()) or source) or (args.rank == 0 and not tok.is_file()):
        raise ValueError("Need Metal, a complete shard set or HF checkpoint, and the tokenizer on rank zero")
    if args.require_idle and busy:
        raise ValueError("The existing inference server holds the engine lock. Stop it before cutover.")


def read_hosts(args):
    hosts = json.loads(Path(args.hostfile).read_text())
    implementation = backend(hosts)
    return hosts, implementation


def check_nodes(args, hosts):
    failures = []
    for rank, host in enumerate(hosts):
        # Login accounts differ across nodes. Resolve these two relative paths from each home.
        cmd = [args.python, "-m", "hexa.ernie.cluster", "_doctor", "--size", str(len(hosts)),
               "--rank", str(rank), "--root", args.root, "--source", args.source, "--tokenizer", args.tokenizer]
        if args.command == "serve":
            cmd.append("--require-idle")
        try:
            message = on(host["ssh"], "/bin/sh", "-c", 'cd "$HOME" && ' +
                         shlex.join(["env", "PYTHONPATH=" + args.code, *cmd]))
            print(host["ssh"], message.strip(), flush=True)
        except (ValueError, OSError, subprocess.TimeoutExpired) as e:
            failures.append(str(e))
    if failures:
        raise ValueError("\n".join(failures))


@contextlib.contextmanager
def tunnels(hosts, port):
    # Use private, per-run control sockets. A failed or interrupted run releases its own forwards.
    with tempfile.TemporaryDirectory(prefix="ernie-", dir="/tmp") as temp:
        active = []
        try:
            for i, item in enumerate(hosts[1:], 1):
                ctl = str(Path(temp) / str(i))
                host = item["ssh"]
                subprocess.run([ssh(), "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                                "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
                                "-M", "-S", ctl, "-fNT", "-R", f"{port}:127.0.0.1:{port}", host], check=True)
                active.append((ctl, host))
            yield
        finally:
            for ctl, host in reversed(active):
                subprocess.run([ssh(), "-S", ctl, "-O", "exit", host], capture_output=True)


@contextlib.contextmanager
def coordinated(command, hosts, port, **popen):
    """Start rank zero before opening the remote loopback rendezvous forwards."""
    listener = ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"]
    if subprocess.run(listener, capture_output=True).stdout:
        raise ValueError(f"Coordinator port {port} is already listening")
    with tempfile.TemporaryDirectory(prefix="pragmatik-ssh-") as wrappers:
        executable = shutil.which(ssh())
        if not executable:
            raise ValueError(f"SSH executable unavailable: {ssh()}")
        (Path(wrappers) / "ssh").symlink_to(Path(executable).resolve())
        env = dict(os.environ, PATH=wrappers + os.pathsep + os.environ["PATH"])
        with subprocess.Popen(command, env=env, **popen) as child:
            try:
                deadline = time.monotonic() + 30
                while not subprocess.run(listener, capture_output=True).stdout:
                    if child.poll() is not None:
                        detail = child.stdout.read() if child.stdout else ""
                        raise RuntimeError(f"Rank zero exited before listening: {detail}")
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Rank zero did not open its coordinator socket")
                    time.sleep(.05)
                with tunnels(hosts, port):
                    yield child
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                    try:
                        child.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()


def run_probe(command, size, cwd=None, *, token_check=False, hosts=None, port=None):
    # Some mlx.launch releases exit zero even if one of their children failed.
    options = dict(cwd=cwd, text=True, stdout=subprocess.PIPE,
                   stderr=subprocess.STDOUT, start_new_session=True)
    process = coordinated(command, hosts, port, **options) if hosts else subprocess.Popen(command, **options)
    with process as child:
        try:
            output, _ = child.communicate(timeout=600 if token_check else 90)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # Let mlx.launch unwind its SSH jobs, then collect any remaining local helpers.
            os.killpg(child.pid, signal.SIGINT)
            try:
                output, _ = child.communicate(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                output, _ = child.communicate()
            print(output, end="", flush=True)
            raise
    print(output, end="", flush=True)
    passed = set()
    for line in output.splitlines():
        if line.startswith("{"):
            record = json.loads(line)
            if token_check:
                from .check_model import EXPECTED
                passed_check = record.get("predictions") == EXPECTED and record.get("layers") == 43
            else:
                errors = record["max_abs_errors_across_ranks"].values()
                passed_check = all(error < 0.001 for error in errors)
            if passed_check:
                passed.add(record["rank"])
    if child.returncode or passed != set(range(size)):
        raise ValueError(f"Only ranks {sorted(passed)} passed out of {size}. See launcher output above.")


def launch(args):
    hosts, implementation = read_hosts(args)
    if args.command in ("doctor", "check-model", "serve"):
        check_nodes(args, hosts)
    if args.command == "doctor":
        return
    exe = Path(sys.executable).parent / "mlx.launch"
    command = [str(exe), "--backend", implementation, "--hostfile", str(Path(args.hostfile).resolve()),
               "--starting-port", str(args.coordinator_port), "--env", "MLX_METAL_FAST_SYNCH=1",
               "--env", "PYTHONUNBUFFERED=1", "--env", "PYTHONPATH=" + args.code,
               "--env", f"ERNIE_EXPECT_RANKS={len(hosts)}", "--env", "ERNIE_SHARD_ROOT=" + args.root, "--env", "ERNIE_CHECKPOINT=" + args.source,
               "--", args.python, "-m"]
    if args.command == "probe":
        command += ["hexa.ernie.probe", "--backend", "jaccl", "--expect", str(len(hosts))]
    elif args.command == "check-model":
        command += ["hexa.ernie.check_model", "--size", str(len(hosts))]
    else:
        command += ["hexa.ernie.serve", "--host", args.bind, "--port", str(args.port),
                    "--max-context", str(args.context), "--tokenizer", args.tokenizer]
    print(f"Launching {len(hosts)} ranks using {implementation}", flush=True)
    if args.command in ("probe", "check-model"):
        run_probe(command, len(hosts), cwd=Path.home(), token_check=args.command == "check-model",
                  hosts=hosts, port=args.coordinator_port)
    else:
        reader, writer = os.pipe()
        try:
            with coordinated(command, hosts, args.coordinator_port, cwd=Path.home(), stdin=reader) as child:
                child.wait()
        finally:
            os.close(reader)
            os.close(writer)
        raise RuntimeError("The foreground server exited. Check the worker messages above.")


def local_probe(args):
    with tempfile.TemporaryDirectory() as tmp:
        hostfile = Path(tmp) / "loopback.json"
        hostfile.write_text(json.dumps([{"ssh": "127.0.0.1", "ips": ["127.0.0.1"]}] * args.size))
        exe = Path(sys.executable).parent / "mlx.launch"
        cmd = [str(exe), "--backend", "ring", "--connections-per-ip", "1", "--hostfile", str(hostfile),
               "--starting-port", str(args.coordinator_port), "--env", "PYTHONPATH=" + str(Path(__file__).resolve().parents[2]),
               "--", sys.executable, "-m", "hexa.ernie.probe", "--backend", "ring", "--expect", str(args.size)]
        run_probe(cmd, args.size)


def status(url):
    with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=5) as resp:
        data = json.load(resp)["data"]
    model = next((m for m in data if m["id"] == MODEL), None)
    if model is None or model.get("max_model_len", 0) < 64000:
        raise ValueError(f"Hermes needs {MODEL} with at least 64000 tokens. Received {data}")
    ranks = model.get("tensor_parallel_size")
    topology = f"  {ranks} tensor-parallel ranks" if ranks is not None else ""
    print(f"{url}  {MODEL}  context {model['max_model_len']}{topology}", flush=True)


def benchmark(args):
    if args.trials < 1 or args.tokens < 1:
        raise ValueError("Use positive trial and token counts")
    status(args.url)
    prompt = PYTHON_TASKS[args.python_task] if args.python_task else args.prompt
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": args.tokens, "stream": True, "stream_options": {"include_usage": True},
               "chat_template_kwargs": {"enable_thinking": False}}
    for trial in range(args.trials):
        req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        first = usage = None
        done = False
        with urllib.request.urlopen(req, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                event = line[6:].strip()
                if event == b"[DONE]":
                    done = True
                    break
                obj = json.loads(event)
                if "error" in obj:
                    raise ValueError(str(obj["error"]))
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices", []):
                    if first is None and choice.get("delta", {}).get("content"):
                        first = time.perf_counter()
        end = time.perf_counter()
        if not done or first is None or not usage or not usage.get("completion_tokens"):
            raise ValueError("Stream ended without text, completion usage, or [DONE]")
        tokens = usage["completion_tokens"]
        decode_rate = round((tokens - 1) / (end - first), 2) if tokens > 1 and end > first else None
        print(json.dumps({"trial": trial+1, "first_text_s": round(first-start, 4),
                          "total_s": round(end-start, 4), "decode_tokens_per_s": decode_rate,
                          "tokens_per_s_including_prompt": round(tokens/(end-start), 2),
                          "usage": usage}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="show exact group, head, FFN and vocab intervals")
    p.add_argument("--size", type=int, default=6)
    p = sub.add_parser("discover", help="measure Thunderbolt links and write an ordered hostfile")
    p.add_argument("--hosts", nargs="+", required=True)
    p.add_argument("--link-local-rdma", action="store_true", help="discover ports for the patched Ergo IPv6 JACCL transport")
    p.add_argument("--output", required=True)
    for name in ("prepare", "receive"):
        p = sub.add_parser(name, help=("convert trunk and draft locally" if name=="prepare" else "receive a streamed converter archive on stdin"))
        p.add_argument("--rank", type=int, required=True)
        p.add_argument("--size", type=int, default=6)
        p.add_argument("--root", default="~/models")
        if name == "prepare":
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--source", help="original HF checkpoint")
            source.add_argument("--tp4-root", help="parent of the existing TP4 files")
    p = sub.add_parser("probe-local", help="run small kernels and collectives on one Mac, without weights")
    p.add_argument("--size", type=int, choices=range(2, 9), default=6)
    p.add_argument("--coordinator-port", type=int, default=32570)
    for name, help_text in [("doctor","check the runtime and weights on every rank"), ("probe","run small Metal kernels over physical RDMA"), ("check-model","verify real tokens through all layers with bounded memory"), ("serve","run the cluster API in the foreground")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--hostfile", required=True)
        p.add_argument("--code", default="ernie-six", help="source directory, relative to each user's home or absolute")
        p.add_argument("--python", default="hexa-venv/bin/python", help="interpreter, relative to each user's home or absolute")
        p.add_argument("--root", default="~/models")
        p.add_argument("--tokenizer", default="~/ernie-mlx/tokenizer.json")
        p.add_argument("--source", default="~/models/ERNIE-5.5-Flash-Preview")
        if name != "doctor":
            p.add_argument("--coordinator-port", type=int, default=32326)
        if name == "serve":
            p.add_argument("--context", type=int, default=65536)
            p.add_argument("--bind", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8199)
    p = sub.add_parser("_doctor", help="inspect this node (called by doctor)")
    for flag in ("rank", "size"):
        p.add_argument("--"+flag, type=int, required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--require-idle", action="store_true")
    for name in ("status", "bench", "hermes"):
        p = sub.add_parser(name, help={"status":"verify the live model and context", "bench":"time a streaming HTTP request", "hermes":"open a Hermes terminal chat on the verified API"}[name])
        p.add_argument("--url", default=DEFAULT_API)
        if name == "bench":
            p.add_argument("--trials", type=int, default=3)
            p.add_argument("--tokens", type=int, default=128)
            prompts = p.add_mutually_exclusive_group()
            prompts.add_argument("--prompt", default="Write a Python function that merges two sorted lists, with an example.")
            prompts.add_argument("--python-task", choices=PYTHON_TASKS, help="use a fixed Python code generation task")
            records = "\n".join(f"Bin {n:02d} contains {n * 7 + 13} units of part {chr(65 + n)}-{83 - n}."
                                for n in range(1, 18))
            prompts.add_argument("--copy-records", dest="prompt", action="store_const",
                                 const="Copy these inventory records verbatim, including punctuation. Output only the records.\n" + records,
                                 help="measure verified copying with a fixed inventory of 17 records")
    args = ap.parse_args(argv)
    # On the original cluster this shim also supplies the configured management jump host.
    ssh_dir = Path.home() / "ernie-mlx/bin"
    if (ssh_dir / "ssh").is_file():
        os.environ["PATH"] = str(ssh_dir) + os.pathsep + os.environ["PATH"]
    try:
        if args.command == "plan":
            cfg = config()
            layout(cfg, 0, args.size)
            for i in range(args.size):
                print(f"rank {i}", layout(cfg, i, args.size))
        elif args.command == "discover":
            discover(args)
        elif args.command in ("prepare", "receive"):
            from .weights import prepare
            prepare(config(), args)
        elif args.command == "_doctor":
            doctor(args)
        elif args.command == "probe-local":
            local_probe(args)
        elif args.command in ("doctor", "serve", "probe", "check-model"):
            launch(args)
        elif args.command == "bench":
            benchmark(args)
        else:
            status(args.url)
            if args.command == "hermes":
                exe = shutil.which("hermes") or str(Path.home()/".local/bin/hermes")
                os.execlp(exe, exe, "chat", "--provider", "custom", "--model", MODEL, "--base-url", args.url)
    except KeyboardInterrupt:
        ap.exit(130, "Interrupted.\n")
    except (OSError, RuntimeError, ValueError, tarfile.TarError, subprocess.SubprocessError) as exc:
        ap.exit(1, f"ernie-cluster: {exc}\n")


if __name__ == "__main__":
    main()
