"""Distribute the pinned DSpark Markov embedding and each rank's output rows."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import mlx.core as mx
from hexa.ernie.topology import backend, remote_shell
from parallel import bounds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hostfile",type=Path)
    p.add_argument("--draft",type=Path,default=Path.home()/"models/Ergo-dspark")
    args = p.parse_args()
    hosts = json.loads(args.hostfile.read_text())
    backend(hosts)
    source = args.draft/"model.safetensors"
    with source.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != "810d1b73e35a941ed39f85b8531ece1ba4e3dc279b6c1328a52e760e87efae84":
            raise ValueError("Source weights do not match the official pinned DSpark release")
    weights = mx.load(str(source))
    w1 = weights["markov_head.markov_w1.weight"]
    w2 = weights["markov_head.markov_w2.weight"]
    if w1.shape != (262144,256) or w2.shape != w1.shape:
        raise ValueError("Unexpected DSpark Markov head geometry")
    with tempfile.TemporaryDirectory() as tmp:
        for rank, host in enumerate(hosts):
            lo, hi = (v*32 for v in bounds(w1.shape[0]//32,rank,len(hosts)))
            name = f"markov-{len(hosts)}-{rank}.safetensors"
            path = Path(tmp)/name
            mx.save_safetensors(str(path),{"w1":w1,"w2":mx.contiguous(w2[lo:hi])})
            with path.open("rb") as file:
                sha = hashlib.file_digest(file,"sha256").hexdigest()
                file.seek(0)
                command = f"""set -eu
mkdir -p "$HOME/ergo-bench/draft-heads"
cd "$HOME/ergo-bench/draft-heads"
part=$(mktemp .markov.XXXXXX)
trap 'rm -f "$part"' EXIT
cat > "$part"
echo "{sha}  $part" | shasum -a 256 -c - >/dev/null
mv "$part" {name}
"""
                remote_shell(host["ssh"], command, stdin=file)
            print(f'Verified {name} on {host["ssh"]}',flush=True)
            path.unlink()


if __name__=="__main__":
    main()
