"""Atomic preparation and validation of a serving rank."""
import json
from pathlib import Path
import shutil
import struct
import sys
import tarfile
from tempfile import TemporaryDirectory

from .layout import filenames, layout


def check_file(path, rank, size):
    # Read only the header. A truncated payload must fail even if its header survived.
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: incomplete safetensors header")
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= 64 * 1024**2:
            raise ValueError(f"{path}: invalid safetensors header length")
        hdr = json.loads(f.read(length))
    meta = hdr.pop("__metadata__", {})
    if (meta.get("ernie_rank"), meta.get("ernie_size")) != (str(rank), str(size)):
        raise ValueError(f"{path}: expected rank {rank} of {size}")
    if not hdr or path.stat().st_size != 8 + length + max(t["data_offsets"][1] for t in hdr.values()):
        raise ValueError(f"{path}: incomplete payload")


def prepare(cfg, args):
    layout(cfg, args.rank, args.size)
    dest = Path(args.root).expanduser() / f"ernie55-tp{args.size}" / f"rank{args.rank}"
    expected = set(filenames(cfg.n_layer))
    if dest.exists():
        if args.command == "receive":
            raise ValueError(f"{dest} already exists; leave the sender stopped")
        for name in expected:
            check_file(dest / name, args.rank, args.size)
        print(f"{dest} already complete")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=f".rank{args.rank}-") as tmp:
        staging = Path(tmp) / "weights"
        staging.mkdir()
        if args.command == "receive":
            with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
                for member in tar:
                    if not member.isfile() or member.name not in expected:
                        raise ValueError(f"Unexpected or duplicate archive entry {member.name!r}")
                    path = staging / member.name
                    with tar.extractfile(member) as src, path.open("xb") as out:
                        shutil.copyfileobj(src, out, length=4 * 1024**2)
                    check_file(path, args.rank, args.size)
                    expected.remove(member.name)
            if expected:
                raise ValueError(f"Incomplete rank, missing {sorted(expected)}")
        else:
            import mlx.core as mx
            from .convert import convert, convert_tp4
            mx.set_cache_limit(512 * 1024**2)

            def emit(name, arrays, meta):
                path = staging / name
                mx.save_safetensors(str(path), arrays, metadata=dict(meta, ernie_rank=str(args.rank), ernie_size=str(args.size)))
                check_file(path, args.rank, args.size)
                expected.remove(name)

            converter = convert_tp4 if args.tp4_root else convert
            converter(str(Path(args.tp4_root or args.source).expanduser()), args.rank, args.size, emit)
            if expected:
                raise ValueError(f"Incomplete conversion, missing {sorted(expected)}")
        staging.rename(dest)
    print(f"Ready: {dest}")
