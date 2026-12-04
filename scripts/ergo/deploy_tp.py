"""Stage and verify every Ergo worker before selecting the new release on the mesh."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

from hexa.ernie.topology import backend, remote_shell as remote
from revision import MODULES, DEPENDENCIES, source_id


def selected(host):
    result = remote(host, 'cd "$HOME"; if test -L ergo-bench/current; then readlink ergo-bench/current; fi',
                    capture_output=True, text=True)
    target = result.stdout.strip()
    if target and not re.fullmatch(r"releases/[a-f0-9]{64}", target):
        raise ValueError(f"Unexpected release selector on {host}")
    return target


def select(host, target):
    if not target:
        remote(host, 'cd "$HOME/ergo-bench" && if test -L current; then unlink current; fi')
        return
    if not re.fullmatch(r"releases/[a-f0-9]{64}", target):
        raise ValueError("Invalid worker release")
    remote(host, f'''set -eu
cd "$HOME/ergo-bench"
test -d {target}
tmp=$(mktemp -d .select.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
ln -s {target} "$tmp/current"
mv -fh "$tmp/current" current''')


def restore(prior):
    errors = []
    for host, target in reversed(list(prior.items())):
        try:
            select(host, target)
        except (OSError, subprocess.CalledProcessError) as exc:
            errors.append(f"{host}: {exc}")
    if errors:
        raise RuntimeError("Could not restore worker selections: " + ", ".join(errors))


def activate(hosts, revision):
    prior = {host: selected(host) for host in hosts}
    attempted = {}
    try:
        for host in hosts:
            attempted[host] = prior[host]
            select(host, "releases/" + revision)
    except (OSError, subprocess.CalledProcessError):
        restore(attempted)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hostfile", type=Path)
    p.add_argument("--rdma-library", type=Path, help="Link-local build of libjaccl.dylib")
    args = p.parse_args()
    entries = json.loads(args.hostfile.read_text())
    backend(entries)
    hosts = [entry["ssh"] for entry in entries]
    root = Path(__file__).resolve().parent
    project = root.parents[1]
    revision = source_id(root, project)
    subprocess.run([root / "build-native.sh"], check=True)
    library = project / "local-data/build/ergo-rust/release/libergo_native.dylib"
    transport = args.rdma_library
    if transport is None:
        recipe = (root/"jaccl/build.sh", root/"jaccl/link-local.patch", root/"jaccl/verified-latency.patch", root/"jaccl/coalesced-stripes.patch")
        digest = hashlib.sha256(b"".join(path.read_bytes() for path in recipe)).hexdigest()
        directory = project / "local-data/build/ergo-transport" / digest
        transport = directory / "libjaccl.dylib"
        if not transport.is_file():
            subprocess.run([root/"jaccl/build.sh", directory],check=True)
    checksums = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                 (("ergo_native.so", library), ("libjaccl.dylib", transport))}
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for name in MODULES:
            archive.add(root / name, arcname=name)
        for name in DEPENDENCIES:
            archive.add(project / name, arcname=name)
        archive.add(root / "bench-cases.json", arcname="bench-cases.json")
        archive.add(library, arcname="ergo_native.so")
        archive.add(transport, arcname="libjaccl.dylib")
        manifest = tarfile.TarInfo("native-sha256")
        data = (checksums["ergo_native.so"] + "\n").encode()
        manifest.size = len(data)
        archive.addfile(manifest, io.BytesIO(data))
    verify = f'''(cd "$1" &&
        echo "{checksums['ergo_native.so']}  ergo_native.so" | shasum -a 256 -c - >/dev/null &&
        echo "{checksums['libjaccl.dylib']}  libjaccl.dylib" | shasum -a 256 -c - >/dev/null &&
        "$HOME/hexa-venv/bin/python" -c 'from pathlib import Path; from revision import source_id; from serving_policy import TransportProfile; TransportProfile(); import ergo_native; assert source_id(Path("."),Path(".")) == "{revision}"; assert ergo_native.verify_block([1],[1,2]) == (1,[1,2])'
    )'''
    stage = f'''set -eu
mkdir -p "$HOME/ergo-bench/releases"
cd "$HOME/ergo-bench"
temp=$(mktemp -d .stage.XXXXXX)
trap 'rm -rf "$temp"' EXIT
tar -xf - -C "$temp"
verify() {{ {verify}; }}
verify "$temp"
if test -d releases/{revision}; then verify releases/{revision}; else mv "$temp" releases/{revision}; fi'''
    data = payload.getvalue()
    for host in hosts:
        # Covers dark wake during installation and the interval before workers start.
        remote(host,'/usr/bin/caffeinate -u -t 2 </dev/null >/dev/null 2>&1 & /usr/bin/caffeinate -is -t 180 </dev/null >/dev/null 2>&1 &')
    for host in hosts:
        remote(host, stage, input=data)
        print(f"Verified candidate on {host}", flush=True)
    activate(hosts, revision)
    print(f"Selected {revision} on {len(hosts)} workers", flush=True)


if __name__ == "__main__":
    main()
