"""Contiguous shard ranges shared by the ERNIE loader and converter."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

Range = Tuple[int, int]


def split_units(total: int, n: int, weights: Optional[Sequence[float]] = None) -> List[Range]:
    """Split ``total`` units into ``n`` contiguous ranges, as evenly as possible.

    With ``weights`` the split is proportional (largest-remainder rounding), which
    is how a mixed cluster (say M3 Ultra + M5 Ultra) is balanced by bandwidth.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if weights is None:
        weights = [1.0] * n
    if len(weights) != n:
        raise ValueError("need one weight per rank")
    wsum = float(sum(weights))
    exact = [total * w / wsum for w in weights]
    sizes = [int(math.floor(e)) for e in exact]
    rem = total - sum(sizes)
    order = sorted(range(n), key=lambda i: (-(exact[i] - sizes[i]), i))
    for i in order[:rem]:
        sizes[i] += 1
    out, a = [], 0
    for s in sizes:
        out.append((a, a + s))
        a += s
    assert a == total
    return out


def split_columns(total: int, n: int, align: int, weights=None) -> List[Range]:
    """Split ``total`` columns into n ranges whose boundaries are multiples of ``align``."""
    if total % align:
        raise ValueError(f"{total} columns is not a multiple of the packing alignment {align}")
    return [(a * align, b * align) for a, b in split_units(total // align, n, weights)]
