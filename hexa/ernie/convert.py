"""Stream one ERNIE rank from the HF checkpoint or existing TP4 files, one layer at a time."""
import argparse
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import mlx.core as mx

from .layout import filenames, layout, tp4_sources
from .model import Config, flatten_draft, flatten_layer, load_draft, load_rank, slice_tp4
from .st import Checkpoint


def convert(src, rank, size, emit, *, trunk=True, draft=True):
    cfg = Config(src)
    layout(cfg, rank, size)
    ck = Checkpoint(src)
    # All writes complete before the generator advances to the next large layer.
    if trunk:
        params = load_rank(ck, cfg, rank, size, layers=[], log=None)
        arrays = {k: v for k, v in params.items() if isinstance(v, mx.array)}
        arrays["lm_head.w"] = params["lm_head"].w
        emit("global.safetensors", arrays, {})
        del params, arrays
        for i in range(cfg.n_layer):
            layer = load_rank(ck, cfg, rank, size, layers=[i], log=None, include_globals=False)["layers"][0]
            arrays, meta = flatten_layer(layer)
            emit(f"layer{i:02d}.safetensors", arrays, {"lin": json.dumps(meta)})
            del layer, arrays
            print(f"rank {rank}: wrote layer {i + 1}/{cfg.n_layer}", file=sys.stderr, flush=True)
    if draft:
        arrays, meta = flatten_draft(load_draft(ck, cfg, rank, size, log=None))
        emit("draft.safetensors", arrays, meta)


def convert_tp4(root, rank, size, emit, *, trunk=True, draft=True):
    cfg = Config(Path(__file__).parent)
    target = layout(cfg, rank, size)
    names = filenames(cfg.n_layer)
    required = (names[:-1] if trunk else []) + (names[-1:] if draft else [])
    donors = tp4_sources(root, cfg, rank, size, required)
    if not donors:
        raise ValueError(f"Incomplete TP4 source files under {root} for rank {rank} of {size}")
    select = slice_tp4(donors, target)
    for name in required:
        files = [mx.load(str(directory / name), return_metadata=True) for directory, _ in donors]
        arrays = {key: select(key, [tensors[key] for tensors, _ in files]) for key in files[0][0]}
        emit(name, arrays, files[0][1])
        del files, arrays
        print(f"rank {rank}: wrote {name}", file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--src", help="original HF checkpoint")
    src.add_argument("--tp4-root", help="parent of existing ernie55-tp4/rank* directories")
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--size", type=int, default=4)
    ap.add_argument("--tmp", default=None)
    kind = ap.add_mutually_exclusive_group()
    kind.add_argument("--draft-only", action="store_true")
    kind.add_argument("--with-draft", action="store_true", help="stream the trunk and draft in one archive")
    a = ap.parse_args()
    if a.tmp:
        Path(a.tmp).mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(512 * 1024**2)
    with TemporaryDirectory(dir=a.tmp) as scratch, tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
        def emit(name, arrays, meta):
            path = Path(scratch) / name
            # A receiver checks these tags before making a streamed rank visible.
            meta = dict(meta, ernie_rank=str(a.rank), ernie_size=str(a.size))
            mx.save_safetensors(str(path), arrays, metadata=meta)
            tar.add(path, arcname=name)
            path.unlink()
        converter = convert_tp4 if a.tp4_root else convert
        converter(a.tp4_root or a.src, a.rank, a.size, emit, trunk=not a.draft_only, draft=a.draft_only or a.with_draft)


if __name__ == "__main__":
    main()
