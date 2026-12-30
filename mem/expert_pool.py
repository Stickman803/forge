from dataclasses import dataclass

import numpy as np

GIB = 1 << 30
SSD, RAM = -1, 0


@dataclass(frozen=True)
class Card:
    name: str
    slots: int
    swaps: int = 0


@dataclass(frozen=True)
class Swap:
    id: int
    out: int
    into: int
    card: int
    slot: int
    ram_from: tuple
    ram_to: tuple


@dataclass(frozen=True)
class Read:
    expert: int
    plane: int
    slot: int


@dataclass(frozen=True)
class Served:
    place: np.ndarray
    reads: list
    waits: list


@dataclass
class Flight:
    swap: Swap
    down: bool
    up: bool = False
    settled: bool = False


@dataclass(frozen=True)
class RamLock:
    plane_bytes: tuple
    most: tuple
    least: tuple = (0, 0)
    mix: tuple = (1.0, 1.0)
    reserve: int = 12 * GIB
    slack: int = GIB

    def start(self, avail):
        return self.slots(avail - self.reserve)

    def follow(self, avail, have):
        if self.reserve <= avail <= self.reserve + self.slack:
            return tuple(have)
        held = sum(n * b for n, b in zip(have, self.plane_bytes))
        return self.slots(held + avail - self.reserve - (self.slack if avail > self.reserve else 0))

    def slots(self, budget):
        budget = max(0, budget)
        unit = sum(m * b for m, b in zip(self.mix, self.plane_bytes))
        n = [0] * len(self.plane_bytes)
        for add in (lambda p: int(budget * self.mix[p] / unit), lambda p: (budget - sum(k * b for k, b in zip(n, self.plane_bytes))) // self.plane_bytes[p]):
            for p in range(len(n)):
                n[p] = max(self.least[p], min(self.most[p], n[p] + add(p)))
        return tuple(n)


def split_planes(heat_any, heat_both, bytes_a, bytes_b, budget):
    heat_any, heat_both = np.asarray(heat_any, float), np.asarray(heat_both, float)
    density = np.concatenate([heat_any / bytes_a, heat_both / bytes_b])
    size = np.repeat([bytes_a, bytes_b], [len(heat_any), len(heat_both)])
    order = np.argsort(-density, kind="stable")
    take = order[np.cumsum(size[order]) <= budget]
    a = int((take < len(heat_any)).sum())
    return a, len(take) - a


class ExpertPool:
    def __init__(self, hottest_first, cards, ram_slots, spare=6, admit=2, halve=64):
        order = np.asarray(hottest_first, np.int64)
        n = self.n = len(order)
        if not np.array_equal(np.sort(order), np.arange(n)):
            raise ValueError("hottest_first must name every expert once")
        ram_slots = (int(ram_slots),) if np.isscalar(ram_slots) else tuple(int(s) for s in ram_slots)
        self.order = order
        self.cards = (Card("ram", 0),) + tuple(cards)
        self.planes = len(ram_slots)
        self.admit, self.halve = admit, halve
        self.place = np.full(n, SSD, np.int8)
        self.card_slot = np.full(n, -1, np.int32)
        self.card_owner = [np.full(k.slots, -1, np.int32) for k in self.cards]
        self.ram = np.full((self.planes, n), -1, np.int32)
        self.ram_owner = [np.full(s, -1, np.int32) for s in ram_slots]
        self.open = [np.ones(s, bool) for s in ram_slots]
        self.stamp = np.tile(n - 1 - np.argsort(order, kind="stable"), (self.planes, 1)).astype(np.int64)
        self.seq = self.step_start = n
        self.uses = np.zeros(n, np.int64)
        self.moving = np.zeros(n, bool)
        self.arriving = np.zeros(n, bool)
        self.pins = np.zeros(n, np.int32)
        self.flights = []
        self.wanted = []
        self.changed = []
        self.in_use = {}
        self.steps = self.swap_count = 0
        self.count = dict.fromkeys(("picks", "card", "ram", "reads_a", "reads_b", "waits", "bounced"), 0)
        spare = min(spare if any(k.swaps for k in self.cards) else 0, *ram_slots, n)
        self.free = [list(range(s - 1, spare - 1, -1)) for s in ram_slots]
        self.spare = [list(range(spare - 1, -1, -1)) for _ in ram_slots]
        self._settle()

    def _settle(self):
        fill = [0] * len(self.cards)
        i = 0
        for swaps in (False, True):
            group = [c for c, k in enumerate(self.cards) if c and bool(k.swaps) == swaps]
            while i < self.n:
                room = [c for c in group if fill[c] < self.cards[c].slots]
                if not room:
                    break
                c = min(room, key=lambda c: (fill[c] / self.cards[c].slots, c))
                self._seat(int(self.order[i]), c, fill[c])
                fill[c] += 1
                i += 1
        for p in range(self.planes):
            for e in self.order[i:i + len(self.free[p])]:
                self._house(p, int(e), self.free[p].pop())

    def _seat(self, e, c, slot):
        self.place[e], self.card_slot[e], self.card_owner[c][slot] = c, slot, e

    def _house(self, p, e, slot):
        self.ram[p][e] = slot
        self.ram_owner[p][slot] = e
        if p == 0:
            self.place[e] = RAM

    def _drop(self, p, slot):
        e = int(self.ram_owner[p][slot])
        if e >= 0:
            self.ram[p][e] = self.ram_owner[p][slot] = -1
            if p == 0 and self.place[e] == RAM:
                self.place[e] = SSD

    def _coldest(self, owner, p, k, before):
        slot = np.flatnonzero(owner >= 0)
        e = owner[slot]
        age = self.stamp[p][e]
        ok = (age < before) & (self.pins[e] == 0) & ~self.moving[e] & ~self.arriving[e]
        slot, age = slot[ok], age[ok]
        if k < len(slot):
            part = np.argpartition(age, k)[:k]
            slot, age = slot[part], age[part]
        return [int(s) for s in slot[np.argsort(age, kind="stable")]]

    def begin_step(self):
        self.changed = []
        self._commit()
        swaps = self._plan()
        self.wanted = []
        self.steps += 1
        if self.steps % self.halve == 0:
            self.uses >>= 1
        self.step_start = self.seq
        return swaps

    def _commit(self):
        still = []
        for f in self.flights:
            s = f.swap
            if f.down and not f.settled:
                f.settled = True
                if s.out >= 0:
                    self.arriving[s.out] = False
            if not (f.down and f.up) or self.pins[s.into]:
                still.append(f)
                continue
            for p in range(self.planes):
                self._drop(p, s.ram_from[p])
                (self.spare if s.out >= 0 else self.free)[p].append(s.ram_from[p])
            self.moving[s.into] = False
            self._seat(s.into, s.card, s.slot)
            self.changed.append(s.into)
        self.flights = still

    def _plan(self):
        keys = [e for e in dict.fromkeys(self.wanted) if self.uses[e] >= self.admit and self.place[e] == RAM and not self.moving[e] and not self.arriving[e] and (self.ram[:, e] >= 0).all()]
        keys.sort(key=lambda e: -self.uses[e])
        out = []
        for c, card in enumerate(self.cards):
            flying = {f.swap.slot for f in self.flights if f.swap.card == c}
            room = card.swaps - len(flying)
            if room <= 0 or not keys:
                continue
            owner = self.card_owner[c]
            empty = [int(s) for s in np.flatnonzero(owner < 0) if int(s) not in flying]
            cold = self._coldest(owner, 0, room, self.step_start)
            while keys and room > 0 and (empty or (cold and all(self.spare))):
                e = keys.pop(0)
                victim, slot, ram_to = -1, empty.pop(0) if empty else -1, ()
                if slot < 0:
                    slot = cold.pop(0)
                    victim = int(owner[slot])
                    ram_to = tuple(s.pop() for s in self.spare)
                    owner[slot] = self.card_slot[victim] = -1
                    self.arriving[victim] = True
                    self.uses[victim] = 0
                    self.changed.append(victim)
                    for p, to in enumerate(ram_to):
                        self._house(p, victim, to)
                self.moving[e] = True
                swap = Swap(self.swap_count, victim, e, c, slot, tuple(int(x) for x in self.ram[:, e]), ram_to)
                self.swap_count += 1
                self.flights.append(Flight(swap, victim < 0))
                out.append(swap)
                room -= 1
        return out

    def landed(self, swap_id, down=True, up=True):
        for f in self.flights:
            if f.swap.id == swap_id:
                f.down |= down
                f.up |= up

    def serve(self, experts, both=None, stage=0):
        e = np.asarray(experts, np.int64)
        both = np.ones(len(e), bool) if both is None else np.asarray(both, bool)
        self.done(stage)
        self.in_use[stage] = e
        np.add.at(self.pins, e, 1)
        at = self.seq + np.arange(len(e))
        self.stamp[0][e] = at
        if self.planes > 1:
            self.stamp[1][e[both]] = at[both]
        self.seq += len(e)
        off = self.place[e] <= RAM
        cold = e[off]
        np.add.at(self.uses, cold, 1)
        self.wanted.extend(cold.tolist())
        waits = [int(x) for x in dict.fromkeys(cold[self.arriving[cold]].tolist())]
        reads = []
        for p in range(self.planes):
            need = cold if p == 0 else e[off & both]
            missing = [int(x) for x in dict.fromkeys(need[self.ram[p][need] < 0].tolist())]
            if missing:
                reads += self._load(p, missing)
        for key, k in (("picks", len(e)), ("card", len(e) - len(cold)), ("ram", len(cold)), ("waits", len(waits))):
            self.count[key] += k
        return Served(self.place[e].copy(), reads, waits)

    def done(self, stage=0):
        if stage in self.in_use:
            np.subtract.at(self.pins, self.in_use.pop(stage), 1)

    def _load(self, p, missing):
        victims = self._coldest(self.ram_owner[p], p, max(0, len(missing) - len(self.free[p])), self.seq)
        reads = []
        for e in missing:
            slot = self.free[p].pop() if self.free[p] else victims.pop(0) if victims else -1
            if slot >= 0:
                self._drop(p, slot)
                self._house(p, e, slot)
            else:
                self.count["bounced"] += 1
            reads.append(Read(e, p, slot))
        self.count["reads_b" if p else "reads_a"] += len(reads)
        return reads

    def ram_open(self, p=0):
        return int(self.open[p].sum())

    def shut_slots(self, k, p=0):
        shut = np.flatnonzero(~self.open[p])[:k].tolist()
        return shut + list(range(len(self.open[p]), len(self.open[p]) + k - len(shut)))

    def resize_ram(self, slots, p=0):
        have = self.ram_open(p)
        if slots < have:
            k = have - slots
            shut = [self.free[p].pop() for _ in range(min(k, len(self.free[p])))]
            for s in self._coldest(self.ram_owner[p], p, k - len(shut), self.seq):
                self._drop(p, s)
                shut.append(s)
            self.open[p][shut] = False
            return shut
        opened = self.shut_slots(slots - have, p)
        grow = max(opened, default=-1) + 1 - len(self.open[p])
        if grow > 0:
            self.open[p] = np.concatenate([self.open[p], np.zeros(grow, bool)])
            self.ram_owner[p] = np.concatenate([self.ram_owner[p], np.full(grow, -1, np.int32)])
        self.open[p][opened] = True
        self.free[p].extend(reversed(opened))
        return opened

    def fill(self, limit, p=0):
        reads = []
        for e in self.order[(self.place[self.order] <= RAM) & (self.ram[p][self.order] < 0)]:
            if len(reads) >= limit or not self.free[p]:
                break
            reads.append(Read(int(e), p, self.free[p].pop()))
            self._house(p, int(e), reads[-1].slot)
        return reads

    def check(self):
        on_card, in_ram = self.place > RAM, self.ram >= 0
        if (on_card & in_ram.any(0)).any():
            raise AssertionError("an expert is on a card and in RAM")
        if not np.array_equal(self.place == RAM, in_ram[0]):
            raise AssertionError("the place table and the RAM table disagree")
        for c, owner in enumerate(self.card_owner):
            s = np.flatnonzero(owner >= 0)
            if not ((self.place[owner[s]] == c).all() and (self.card_slot[owner[s]] == s).all() and len(set(owner[s].tolist())) == len(s)):
                raise AssertionError("two homes for a card slot")
            if c and (self.place == c).sum() != len(s):
                raise AssertionError("an expert points at a card slot it does not own")
        for p in range(self.planes):
            s = np.flatnonzero(self.ram_owner[p] >= 0)
            idle = self.free[p] + self.spare[p]
            if not ((self.ram[p][self.ram_owner[p][s]] == s).all() and in_ram[p].sum() == len(s)):
                raise AssertionError("two homes for a RAM slot")
            if len(set(idle)) != len(idle) or (self.ram_owner[p][idle] >= 0).any() or not self.open[p][idle].all() or not self.open[p][s].all() or len(s) + len(idle) != self.ram_open(p):
                raise AssertionError("a RAM slot is lost, shut while used, or free while owned")
        if self.moving.sum() != len(self.flights) or self.arriving.sum() != sum(not f.settled and f.swap.out >= 0 for f in self.flights):
            raise AssertionError("a swap is lost")
