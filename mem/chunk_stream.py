from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ExpertWork:
    expert: int
    card: int
    ring_slot: int | None
    rows: np.ndarray
    ranks: np.ndarray


class Backend(Protocol):
    def route(self, layer, start: int, stop: int) -> np.ndarray | None: ...

    def stage(self, expert: int, source: int, card: int, ring_slot: int) -> None: ...

    def run_wave(self, layer, start: int, work: tuple[ExpertWork, ...]) -> None: ...

    def finish(self, layer, start: int, stop: int) -> None: ...


class ChunkStream:
    def __init__(self, batch=8192, tile=2048, slots=(128, 128)):
        if batch <= 0 or tile <= 0 or not slots or min(slots) < 0 or sum(slots) == 0:
            raise ValueError("need a positive batch, tile and ring capacity")
        self.batch, self.tile = batch, tile
        self.cards = len(slots)
        order = sorted(((i + 0.5) / n, c, i) for c, n in enumerate(slots, 1) for i in range(n))
        self.ring = tuple((c, i) for _, c, i in order)

    def _route(self, backend, layer, start, stop):
        picks = None
        for at in range(start, stop, self.tile):
            end = min(at + self.tile, stop)
            ids = backend.route(layer, at, end)
            if ids is None:
                if picks is not None:
                    raise ValueError("a layer changed from routed to dense")
                continue
            ids = np.asarray(ids)
            if ids.ndim != 2 or ids.shape[0] != end - at or not ids.shape[1] or ids.dtype.kind not in "iu":
                raise ValueError("expected an integer expert id per token and rank")
            if at == start:
                picks = np.empty((stop - start, ids.shape[1]), dtype=np.int64)
            if picks is None or picks.shape[1] != ids.shape[1]:
                raise ValueError("inconsistent routes within a layer")
            picks[at - start:end - start] = ids
        return picks

    def _waves(self, picks, place):
        flat = picks.ravel()
        if flat.min() < 0 or flat.max() >= len(place):
            raise ValueError("expert outside the placement table")
        order = np.argsort(flat, kind="stable")
        ids = flat[order]
        edges = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        experts = ids[edges[:-1]]
        owners = place[experts]
        if owners.min() < -1 or owners.max() > self.cards:
            raise ValueError("unknown expert location")
        rows, ranks = np.divmod(order, picks.shape[1])
        work = []
        cold = 0
        for i in np.r_[np.flatnonzero(owners > 0), np.flatnonzero(owners <= 0)]:
            card, slot = int(owners[i]), None
            if card <= 0:
                if cold == len(self.ring):
                    yield tuple(work)
                    work, cold = [], 0
                card, slot = self.ring[cold]
                cold += 1
            span = slice(edges[i], edges[i + 1])
            work.append(ExpertWork(int(experts[i]), card, slot, rows[span], ranks[span]))
        yield tuple(work)

    def run(self, layers, start, count, place, backend: Backend):
        layers, place = tuple(layers), np.asarray(place)
        if start < 0 or count < 0 or place.ndim != 1 or place.dtype.kind not in "iu":
            raise ValueError("invalid token range or expert placement")
        for first in range(start, start + count, self.batch):
            stop = min(first + self.batch, start + count)
            for layer in layers:
                picks = self._route(backend, layer, first, stop)
                if picks is not None:
                    for wave in self._waves(picks, place):
                        for w in wave:
                            if w.ring_slot is not None:
                                backend.stage(w.expert, int(place[w.expert]), w.card, w.ring_slot)
                        backend.run_wave(layer, first, wave)
                backend.finish(layer, first, stop)
