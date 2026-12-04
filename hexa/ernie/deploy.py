"""Stage identical ERNIE source and link-local JACCL workers before selecting a hostfile."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

from .topology import backend, remote_shell


def selection(hostfile):
    # Rank order and port assignments are part of the deploy target.
    key = hashlib.sha256(Path(hostfile).read_bytes()).hexdigest()
    return Path.home() / ".local/share/pragmatik/ernie" / key


def stage(hostfile, tree):
    hosts = json.loads(hostfile.read_text())
    backend(hosts)
    package = Path(__file__).resolve().parents[1]
    paths = [package / name for name in ("__init__.py", "comm.py", "plan.py", "ernie/ssh")]
    paths.extend(p for p in (package / "ernie").rglob("*") if p.suffix in (".py", ".c", ".json"))
    files = {"hexa/" + str(p.relative_to(package)): p.read_bytes() for p in sorted(paths)}
    files["rdma-ipv6-worker"] = (tree / "scripts/ergo/rdma-ipv6-worker").read_bytes()
    with tempfile.TemporaryDirectory() as build:
        subprocess.run([tree / "scripts/ergo/jaccl/build.sh", build], check=True)
        files["libjaccl.dylib"] = (Path(build) / "libjaccl.dylib").read_bytes()
    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items())
    digest = hashlib.sha256(manifest.encode()).hexdigest()
    release = "pragmatik-ernie/" + digest
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.mode = 0o755 if name in ("rdma-ipv6-worker", "hexa/ernie/ssh") else 0o644
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    archive = buf.getvalue()
    cmd = f'''set -eu
mkdir -p "$HOME/pragmatik-ernie"
cd "$HOME/pragmatik-ernie"
tmp=$(mktemp -d .stage.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
tar -xzf - -C "$tmp"
verify() {{ (cd "$1" && shasum -a 256 -c >/dev/null <<'EXPECTED'
{manifest}EXPECTED
); }}
verify "$tmp"
"$HOME/hexa-venv/bin/python" - "$tmp" {digest} <<'SELECT'
import errno, os, sys
try:
    os.rename(sys.argv[1], sys.argv[2])
except OSError as error:
    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
        raise
SELECT
verify {digest}'''
    def send(host):
        remote_shell(host["ssh"], cmd, input=archive, timeout=120)
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        list(pool.map(send, hosts))
    dest = selection(hostfile)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as handle:
        handle.write(release + "\n")
    os.replace(handle.name, dest)
    print(f"ERNIE runtime and transport verified on {len(hosts)} ranks ({digest[:12]})")
