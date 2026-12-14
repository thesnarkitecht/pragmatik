"""Registration and lifecycle hooks for Pragmatik inference backends."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import distribution, entry_points
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Callable


@dataclass(frozen=True)
class Launch:
    hostfile: Path
    port: int
    context: int
    coordinator_port: int | None
    checkout: Path | None
    code: str | None
    worker: str | None = None


@dataclass(frozen=True)
class ModelAdapter:
    model_id: str
    port: int
    context: int
    coordinator_port: int | None = None
    serve: Callable[[Launch], None] | None = None
    deploy: Callable[[Path, Path | None], None] | None = None
    draft_widths: tuple[int, ...] = ()
    chat_options: tuple[tuple[str, object], ...] = ()


@contextmanager
def ergo_tree(checkout=None, build=False):
    """Source runs use their checkout. Wheel installations build in a writable temporary tree."""
    root = Path(checkout).expanduser().resolve() if checkout else Path(__file__).resolve().parents[1]
    if (root / "scripts/ergo/serve_ergo.py").is_file():
        yield root
        return
    if checkout:
        raise ValueError(f"No Ergo engine in {root}")
    installed_files = distribution("pragmatik").files or ()
    marker = "share/pragmatik/scripts/ergo/serve_ergo.py"
    server = next((p.locate() for p in installed_files if p.as_posix().endswith(marker)), None)
    if server is None or not server.is_file():
        raise ValueError("The bundled Ergo server is missing. Reinstall Pragmatik or specify --checkout.")
    installed = server.parents[2]
    if build:
        with tempfile.TemporaryDirectory(prefix="pragmatik-build-") as tmp:
            yield Path(shutil.copytree(installed, Path(tmp) / "engine"))
    else:
        yield installed


def ergo_serve(run):
    with ergo_tree(run.checkout) as root:
        subprocess.run([sys.executable, str(root / "scripts/ergo/launch_tp.py"), str(run.hostfile),
                        "--link-local-rdma", "--shard-head", "--draft-head", "--prompt-lookup",
                        "--draft-length", "7", "--max-context", str(run.context),
                        "--serve", str(run.port), "--port", str(run.coordinator_port)], check=True)


def ergo_deploy(hostfile, checkout):
    with ergo_tree(checkout, build=True) as root:
        for script in ("deploy_draft_head.py", "deploy_tp.py"):
            subprocess.run([sys.executable, str(root / "scripts/ergo" / script), str(hostfile)], check=True)


def deepseek_serve(run, checkpoint=None):
    script = Path("scripts/deepseek41/bench_cluster.py")
    root = Path(run.checkout or Path(__file__).resolve().parents[1])
    launcher = root / script
    if not launcher.is_file() and not run.checkout:
        marker = "share/pragmatik/" + script.as_posix()
        launcher = next((f.locate() for f in distribution("pragmatik").files or ()
                         if f.as_posix().endswith(marker)), launcher)
    cmd = [sys.executable, str(launcher), str(run.hostfile), "--serve", str(run.port),
           "--context", str(run.context), "--coordinator-port", str(run.coordinator_port),
           "--profile", "adaptive", "--layout", "rows"]
    if checkpoint:
        cmd.extend(["--checkpoint", checkpoint])
    if run.code:
        cmd.extend(["--checkout", run.code])
    if run.worker:
        cmd.extend(["--worker", run.worker])
    subprocess.run(cmd, check=True)


def ernie_serve(run):
    from .ernie.cluster import main
    from .ernie.deploy import selection
    path = selection(run.hostfile)
    release = path.read_text().strip() if path.exists() else None
    args = ["serve", "--hostfile", str(run.hostfile), "--code", run.code or release or "pragmatik",
            "--port", str(run.port), "--context", str(run.context),
            "--coordinator-port", str(run.coordinator_port)]
    if release:
        args.extend(["--python", release + "/rdma-ipv6-worker"])
    main(args)


def ernie_deploy(hostfile, checkout):
    from .ernie.deploy import stage
    with ergo_tree(checkout) as root:
        stage(hostfile, root)


def models():
    catalog = {
        "deepseek": ModelAdapter("deepseek-ai/DeepSeek-V4.1-Flash-1017", 8217, 100000, 33427, deepseek_serve,
                                 draft_widths=(0, 2, 3, 5)),
        "deepseek-1214": ModelAdapter(
            "deepseek-ai/DeepSeek-V4.1-Flash-1214", 8214, 100000, 33428,
            lambda run: deepseek_serve(run, "~/models/DeepSeek-V4.1-Flash-1214"),
            draft_widths=(0, 2, 3, 5)),
        "ergo": ModelAdapter("Amazon-FMR/Ergo", 8200, 100000, 33020, ergo_serve,
                             ergo_deploy, tuple(range(9))),
        "ernie": ModelAdapter("ERNIE-5.5-Flash-Preview", 8199, 65536, 32326, ernie_serve, ernie_deploy,
                              chat_options=(("reasoning_effort", "none"),)),
    }
    for entry in entry_points(group="pragmatik.models"):
        if entry.name in catalog:
            raise ValueError(f"Duplicate model alias {entry.name!r}")
        adapter = entry.load()
        if not isinstance(adapter, ModelAdapter):
            raise ValueError(f"Model entry point {entry.name!r} must export a ModelAdapter instance")
        catalog[entry.name] = adapter
    return catalog
