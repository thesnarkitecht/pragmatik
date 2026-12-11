"""Thin wrapper over mx.distributed so the model code reads the same on 1 or N ranks."""

from __future__ import annotations

from typing import Optional

import mlx.core as mx


class Comm:
    def __init__(self, group: Optional["mx.distributed.Group"] = None, enabled: bool = True):
        if group is None and enabled and mx.distributed.is_available():
            group = mx.distributed.init()
        self.group = group
        self.rank = group.rank() if group is not None else 0
        self.size = group.size() if group is not None else 1
        self.rounds = 0  # communication rounds issued (graph nodes), for accounting
        self._last = None  # previous round's result: rounds are chained to fix their order

    @property
    def distributed(self) -> bool:
        return self.size > 1

    def all_sum(self, x: mx.array) -> mx.array:
        if self.size == 1:
            return x
        self.rounds += 1
        # MLX schedules a lazy graph breadth-first with a width limit, so two rounds
        # that do not depend on each other may run in a different order on ranks whose
        # graphs differ slightly (different slice shapes, padding).  The transport
        # pairs messages by arrival order, so that would silently add the wrong
        # tensors together.  Chaining every round to the previous one makes the order
        # total and identical on all ranks.
        if self._last is not None:
            x = mx.depends(x, [self._last])
        y = mx.distributed.all_sum(x, group=self.group)
        self._last = y
        return y

    def gather(self, x: mx.array) -> mx.array:
        """Stack every rank's ``x`` along a new leading axis: result[r] is rank r's x.

        Implemented as an all-sum of zero-padded placements.  Every slot has exactly
        one non-zero contributor, so the result is bit-identical on every rank no
        matter in which order the transport adds things up - which is what keeps
        token sampling and top-k merges in lock-step without a coordinator.
        """
        if self.size == 1:
            return x[None]
        zeros = mx.zeros_like(x)
        placed = mx.stack([x if r == self.rank else zeros for r in range(self.size)])
        return self.all_sum(placed)

    def gather_width(self, x: mx.array) -> mx.array:
        """Concatenate equal-width last-axis shards in rank order."""
        if self.size == 1:
            return x
        self.rounds += 1
        first_axis = mx.contiguous(mx.moveaxis(x, -1, 0))
        if self._last is not None:
            first_axis = mx.depends(first_axis, [self._last])
        merged = mx.distributed.all_gather(first_axis, group=self.group)
        self._last = merged
        return mx.contiguous(mx.moveaxis(merged, 0, -1))

    def warmup(self):
        if self.size > 1:
            mx.eval(mx.distributed.all_sum(mx.array(1.0), group=self.group))
