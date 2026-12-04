"""ERNIE tensor-parallel ranges, shared by conversion and inference."""
from dataclasses import dataclass
from pathlib import Path

from hexa.plan import Range, split_columns, split_units


@dataclass(frozen=True)
class Layout:
    groups: Range
    heads: Range
    dense: Range
    expert: Range
    vocab: Range


def layout(cfg, rank, size):
    if not 0 <= rank < size <= cfg.o_groups or cfg.n_head % cfg.o_groups:
        raise ValueError("Each rank needs at least one intact HCA group of equally many heads")
    groups = split_units(cfg.o_groups, size)[rank]
    heads = tuple(i * (cfg.n_head // cfg.o_groups) for i in groups)

    def columns(width):
        # Give the narrower FFN slices to the ranks with more attention groups.
        a, b = split_columns(width, size, 32)[size - rank - 1]
        return width - b, width - a

    return Layout(groups, heads, columns(cfg.dense_ff), columns(cfg.moe_ff),
                  split_units(cfg.vocab, size)[rank])


def filenames(layers):
    return ["global.safetensors", *(f"layer{i:02d}.safetensors" for i in range(layers)),
            "draft.safetensors"]


def shard_dirs(root, rank, size, required):
    """Prefer native shards. Consecutive TP4 shards also serve 1 or 2 ranks."""
    root = Path(root).expanduser()
    candidates = [[root / f"ernie55-tp{size}" / f"rank{rank}"]]
    if size in (1, 2):
        per = 4 // size
        candidates.append([root / "ernie55-tp4" / f"rank{i}"
                           for i in range(rank * per, (rank + 1) * per)])
    for dirs in candidates:
        if all((path / name).is_file() for path in dirs for name in required):
            return dirs
    return []


def tp4_sources(root, cfg, rank, size, required):
    """All TP4 donors covering this target's independent dimension ranges, in source rank order."""
    target = layout(cfg, rank, size)
    sources = []
    for old_rank in range(4):
        old = layout(cfg, old_rank, 4)
        if any(max(a, c) < min(b, d) for (a, b), (c, d) in
               ((old.heads, target.heads), (old.expert, target.expert),
                (old.dense, target.dense), (old.vocab, target.vocab))):
            path = Path(root).expanduser() / "ernie55-tp4" / f"rank{old_rank}"
            if not all((path / name).is_file() for name in required):
                return []
            sources.append((path, old))
    return sources


def resolve_shards(root, cfg, rank, size, required):
    dirs = shard_dirs(root, rank, size, required)
    if dirs:
        return dirs, []
    sources = tp4_sources(root, cfg, rank, size, required)
    return [d for d, _ in sources], sources
