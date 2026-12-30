from __future__ import annotations

import heapq
from collections import deque, namedtuple
from dataclasses import dataclass

from prefix_cache import Bookmarks, CopyIndex, StateSpec

READ, FORK, WRITE, IDLE = 'read', 'fork', 'write', 'idle'
QUEUED, READING, WRITING, ENDED = 'queued', 'reading', 'writing', 'ended'
MASK = (1 << 64) - 1
BRANCHES = 24
COPY_CHANCE = ((32, 0.996), (16, 0.963), (8, 0.911), (6, 0.78), (5, 0.62), (0, 0.51))

Ended = namedtuple('Ended', 'id branch reason last')
Status = namedtuple('Status', 'id phase slot prompt cached long read live out turns parked_us ran_us queued_us first_us')
VerifyResult = namedtuple('VerifyResult', 'path out rows ended')


def uniform(seed, position, stream=0):
    z = (seed * 0x9E3779B97F4A7C15 + position * 0xBF58476D1CE4E5B9 + stream * 0x94D049BB133111EB + 0x2545F4914F6CDD1D) & MASK
    z ^= z >> 30
    z = z * 0xBF58476D1CE4E5B9 & MASK
    z ^= z >> 27
    z = z * 0x94D049BB133111EB & MASK
    z ^= z >> 31
    z ^= z >> 29
    z = z * 0x9E3779B97F4A7C15 & MASK
    z ^= z >> 32
    return (z >> 11) * (1.0 / 9007199254740992.0)


def lane_seed(seed, branch):
    if not branch:
        return seed & MASK
    z = (seed + branch * 0x9E3779B97F4A7C15) & MASK
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & MASK
    z = (z ^ z >> 27) * 0x94D049BB133111EB & MASK
    return z ^ z >> 31


@dataclass(frozen=True)
class DraftProposal:
    tokens: tuple = ()
    parents: tuple = ()
    reach: tuple = ()
    source: str = 'plain'

    @classmethod
    def chain(cls, tokens, chances, source='model'):
        reach, up = [], 1.0
        for chance in chances:
            up *= chance
            reach.append(up)
        return cls(tuple(tokens), tuple(range(len(tokens))), tuple(reach), source)

    @classmethod
    def copied(cls, found):
        chances = [next(c for least, c in COPY_CHANCE if found.matched + i >= least) for i in range(len(found.tokens))]
        return cls.chain(found.tokens, chances, 'copy')

    @classmethod
    def grow(cls, expand, nodes, depth, source='model'):
        tokens, parents, reach, paths, offers, heap = [], [], [], [()], [expand(())], []

        def offer(row, rank):
            if len(paths[row]) < depth and rank < len(offers[row]):
                token, chance = offers[row][rank]
                heapq.heappush(heap, (-(reach[row - 1] if row else 1.0) * chance, row, rank, token))

        offer(0, 0)
        while heap and len(tokens) < nodes:
            up, row, rank, token = heapq.heappop(heap)
            tokens.append(token)
            parents.append(row)
            reach.append(-up)
            paths.append(paths[row] + (token,))
            offers.append(expand(paths[-1]) if len(paths[-1]) < depth and len(tokens) < nodes else ())
            offer(row, rank + 1)
            offer(len(tokens), 0)
        return cls(tuple(tokens), tuple(parents), tuple(reach), source)

    @property
    def rows(self):
        return 1 + len(self.tokens)

    @property
    def depths(self):
        deep = [0]
        for parent in self.parents:
            deep.append(deep[parent] + 1)
        return tuple(deep)

    def check(self):
        if not len(self.tokens) == len(self.parents) == len(self.reach):
            raise ValueError('a draft needs a parent and a chance for every token')
        if len(set(zip(self.parents, self.tokens))) != len(self.tokens):
            raise ValueError('a draft holds the same continuation twice')
        for i, (parent, reach) in enumerate(zip(self.parents, self.reach)):
            if not 0 <= parent <= i:
                raise ValueError('a draft row must come after its parent')
            if not 0.0 <= reach <= (self.reach[parent - 1] if parent else 1.0):
                raise ValueError('a draft row cannot be likelier than its parent')
        return self

    def pick(self, nodes):
        if len(nodes) == len(self.tokens):
            return self
        nodes = sorted(nodes)
        row = {0: 0, **{node + 1: i + 1 for i, node in enumerate(nodes)}}
        return DraftProposal(tuple(self.tokens[i] for i in nodes), tuple(row[self.parents[i]] for i in nodes),
                             tuple(self.reach[i] for i in nodes), self.source)

    def shallow(self, depth):
        return self.pick([i for i, d in enumerate(self.depths[1:]) if d <= depth])


PLAIN = DraftProposal()


def verify(draft, draw, pos, room, stops=()):
    rows = {(parent, token): i + 1 for i, (parent, token) in enumerate(zip(draft.parents, draft.tokens))}
    path, out = [0], []
    while True:
        token = draw(path[-1], pos + len(out) + 1)
        out.append(token)
        if token in stops or len(out) >= room:
            return VerifyResult(tuple(path), tuple(out), draft.rows, True)
        row = rows.get((path[-1], token))
        if row is None:
            return VerifyResult(tuple(path), tuple(out), draft.rows, False)
        path.append(row)


def fill(drafts, cap, cost):
    lanes = len(drafts)
    if not 1 <= lanes <= cap:
        raise ValueError('every answer in a pass needs a row')
    order = sorted((-reach, lane, node) for lane, draft in enumerate(drafts) for node, reach in enumerate(draft.reach))
    expected = best = float(lanes)
    best_us, take = cost(lanes), 0
    for n, spot in enumerate(order[:cap - lanes], 1):
        expected -= spot[0]
        us = cost(lanes + n)
        if expected * best_us > best * us:
            best, best_us, take = expected, us, n
    nodes = [[] for _ in drafts]
    for _, lane, node in order[:take]:
        nodes[lane].append(node)
    return [draft.pick(chosen) for draft, chosen in zip(drafts, nodes)]


@dataclass(frozen=True)
class Profile:
    pass_us: tuple
    state: StateSpec = StateSpec()
    name: str = ''
    ctx: int = 65536
    slots: int = 2
    chunk: int = 128
    reads_open: int = 2
    lanes: int = BRANCHES
    mix: bool = False
    read_us: int = 1000
    lane_us: int = 0
    draft_us: int = 0
    draft_lanes: int = BRANCHES
    short: int = 1024
    burst: int = 128
    cycles: int = 4
    age_us: int = 30_000_000
    hold: int = 2048
    copy_match: int = 24
    copy_least: int = 8
    forms: tuple = ('plain',)

    def __post_init__(self):
        if not self.pass_us or min(self.pass_us) < 1:
            raise ValueError('pass_us holds the time of a pass with 1, 2, ... rows')
        if min(self.slots, self.chunk, self.reads_open, self.lanes, self.burst, self.cycles) < 1:
            raise ValueError('a profile cannot have zero of these')
        if self.state.ring and self.state.ring < self.state.window + self.state.slack + max(self.chunk, self.rows):
            raise ValueError('a chunk or a pass would overwrite the window it reads')

    @property
    def rows(self):
        return len(self.pass_us)


GLIMMER = Profile(
    name='glimmer', pass_us=tuple(24_500 + 150 * r for r in range(16)) + (45_000,) * 16, draft_us=5_250, read_us=1_070,
    state=StateSpec(ring=8192, window=2048, slack=64, block=32), ctx=65536, chunk=128, copy_match=24)
QWEN4 = Profile(
    name='qwen4', pass_us=tuple(4_620 + 640 * r for r in range(1, 25)), lane_us=222, draft_us=630, draft_lanes=4, read_us=390, mix=True,
    state=StateSpec(fold=16, block=4, tail=32), ctx=65536, chunk=256, copy_match=24)
MISTRAL = Profile(
    name='mistral', pass_us=(12_800, 16_100, 18_600, 21_300), draft_us=2_800, read_us=970,
    state=StateSpec(fold=1, tail=32), ctx=65536, chunk=128, copy_match=6, forms=('plain', 'json'))


@dataclass(frozen=True)
class Request:
    id: int
    prompt: tuple
    max_new: int
    branches: int = 1
    seed: int = 0
    source: tuple = ()
    stops: frozenset = frozenset()
    background: bool = False
    chat: object = None


@dataclass(frozen=True)
class Lane:
    id: int
    branch: int
    slot: int
    seat: int
    pos: int
    cell: int
    anchor: int
    rows: int
    room: int
    seed: int
    stops: frozenset
    draft: DraftProposal = PLAIN
    fold: int = -1
    own: bool = True


@dataclass(frozen=True)
class Work:
    kind: str = IDLE
    ticket: int = 0
    id: int = -1
    slot: int = -1
    start: int = 0
    count: int = 0
    tokens: tuple = ()
    open: bool = False
    restore: int = -1
    save: int = -1
    last: bool = False
    seeds: tuple = ()
    copy: int = 0
    rows: int = 0
    lanes: tuple = ()


@dataclass(frozen=True)
class Done:
    ok: bool = True
    first: tuple = ()
    lanes: tuple = ()


class _Slot:
    def __init__(self, number, spec):
        self.number, self.state, self.index = number, Bookmarks(spec), CopyIndex()
        self.job, self.used = None, 0

    def forget(self):
        self.state.forget()
        self.index = CopyIndex()


class _Branch:
    def __init__(self, job, number, seat, base, index):
        self.job, self.number, self.seat, self.base, self.index = job, number, seat, base, index
        self.pos = len(job.prompt)
        self.folded = job.slot.state.spec.folded(self.pos)
        self.own = seat < 0
        self.served, self.wrote, self.cut = 0, 1, False
        self.seed = lane_seed(job.request.seed, number)
        index.extend([job.first[number]])


class _Job:
    def __init__(self, request, room, now):
        self.request, self.prompt, self.room = request, list(request.prompt), room
        self.background = bool(request.background)
        self.phase, self.slot, self.order, self.need, self.long = QUEUED, None, 0, 0, False
        self.waiting, self.live, self.first, self.source = deque(range(request.branches)), [], (), None
        self.seats, self.base, self.size = [], 0, 0
        self.opened, self.closing, self.open, self.epoch, self.served = False, False, 0, 0, 0
        self.arrived, self.admitted, self.first_at = now, -1, -1
        self.cached = self.out = self.turns = self.parked = self.ran = 0
        self.running = False

    @property
    def left(self):
        return len(self.prompt) - len(self.slot.state.seq) if self.opened else self.need

    @property
    def rank(self):
        return 2 * self.background + (self.phase == READING and self.long and self.left > 0)

    @property
    def text(self):
        return self.slot.index.text if self.phase == WRITING else self.prompt


class Scheduler:
    def __init__(self, profile):
        self.p = profile
        self.slots = [_Slot(k, profile.state) for k in range(profile.slots)]
        self.jobs, self.queue, self.flight, self.past = {}, [], deque(), deque(maxlen=64)
        self.reading, self.run, self.cycled = False, 0, profile.cycles
        self.tick = self.tickets = self.admissions = self.landed = 0

    def add(self, request, now):
        p, n = self.p, len(request.prompt)
        room = min(request.max_new, p.ctx - n - p.rows)
        if request.id in self.jobs:
            raise ValueError('a request with this id is still running')
        if not 1 <= request.branches <= BRANCHES:
            raise ValueError('a request has 1 to 24 branches')
        if n < 1 or room < 1:
            raise ValueError('the prompt leaves no room for an answer')
        job = _Job(request, room, now)
        if request.branches > 1:
            s = p.state
            job.base = -(-n // s.block) * s.block
            job.size = -(-(n % s.block + room + p.rows) // s.block) * s.block
            cells = min(p.ctx, max(0, n - s.window) + s.ring - s.slack) if s.ring else p.ctx
            seats = min(request.branches, p.lanes, (cells - job.base) // job.size)
            if seats < 1:
                raise ValueError('no cells left for a branch of its own')
            job.seats = list(range(seats))
        self.jobs[request.id] = job
        self.queue.append(job)

    def cancel(self, id, branch=-1):
        job = self.jobs.get(id)
        if job is None:
            return []
        gone = [k for k in job.waiting if branch in (-1, k)]
        cut = [b for b in job.live if branch in (-1, b.number) and not b.cut]
        for k in gone:
            job.waiting.remove(k)
        for b in cut:
            b.cut = True
        ended = self._ended(job, [(k, 'cancelled') for k in sorted(gone + [b.number for b in cut])])
        self._tidy(job)
        return ended

    def next(self, now):
        if self.flight and (self.flight[-1].work.kind != READ or len(self.flight) >= self.p.reads_open):
            return Work()
        self._admit(now)
        job = self._pick()
        if job is None or (self.flight and job.phase != READING):
            return Work()
        if job.phase == READING:
            return self._read(job, now)
        if job.waiting and job.seats:
            return self._fork(job, now)
        return self._write(job, now)

    def fill(self, work, drafts):
        p = self.p
        drafts = [draft.shallow(lane.room - 1) for lane, draft in zip(work.lanes, drafts, strict=True)]
        fixed = p.lane_us * (len(drafts) - 1) + p.draft_us * sum(d.source == 'model' for d in drafts)
        return fill(drafts, work.rows, lambda rows: fixed + p.pass_us[rows - 1])

    def done(self, work, result=Done(), now=0):
        if not self.flight or self.flight[0].work.ticket != work.ticket:
            raise ValueError('done() must come in the order of next()')
        flight = self.flight.popleft()
        self._clock(flight, now)
        ended = []
        for job, epoch in flight.jobs:
            job.open -= 1
            if epoch == job.epoch:
                if not result.ok:
                    ended += self._failed(job, flight.work)
                elif work.kind == READ and work.last and not job.closing:
                    ended += self._start(job, result.first, now)
        if work.kind == WRITE and result.ok:
            ended += self._wrote(flight, result.lanes)
        for job, _ in flight.jobs:
            self._tidy(job)
        return ended

    def status(self, id):
        job = self.jobs.get(id)
        return self._status(job) if job else next((s for s in reversed(self.past) if s.id == id), None)

    def statuses(self):
        return [self._status(job) for job in self.jobs.values()]

    def _status(self, job):
        n = len(job.prompt)
        live = len(job.waiting) + sum(not b.cut for b in job.live)
        read = 0 if job.slot is None or not job.opened else n - job.left if job.phase == READING else n
        return Status(job.request.id, job.phase if live else ENDED, job.slot.number if job.slot else -1, n, job.cached, job.long, read, live,
                      job.out, job.turns, job.parked, job.ran, job.admitted - job.arrived if job.admitted >= 0 else -1,
                      job.first_at - job.arrived if job.first_at >= 0 else -1)

    def _ended(self, job, branches):
        over = bool(branches) and not job.waiting and all(b.cut for b in job.live)
        if over:
            del self.jobs[job.request.id]
            self.past.append(self._status(job))
        return [Ended(job.request.id, k, reason, over and i == len(branches)) for i, (k, reason) in enumerate(branches, 1)]

    def _tidy(self, job):
        if job.open == 0:
            for b in [b for b in job.live if b.cut]:
                job.live.remove(b)
                if b.seat >= 0:
                    job.seats.append(b.seat)
        if job.waiting or any(not b.cut for b in job.live):
            return
        job.closing = True
        if job in self.queue:
            self.queue.remove(job)
        elif job.open == 0 and job.slot is not None and job.slot.job is job:
            self.tick += 1
            job.slot.job, job.slot.used = None, self.tick

    def _clock(self, flight, now):
        since, self.landed = max(flight.at, self.landed), max(now, self.landed)
        mine = [job for job, _ in flight.jobs]
        for job in (s.job for s in self.slots if s.job):
            took = max(0, now - max(since, job.admitted))
            if job in mine:
                job.ran += took
                job.running = True
            else:
                job.parked += took
                job.turns += job.running
                job.running = False

    def _admit(self, now):
        p = self.p
        while self.queue:
            free = [s for s in self.slots if s.job is None]
            here = [s.job for s in self.slots if s.job]
            held = [j.background for j in here if j.phase == READING and not j.closing and j.parked > p.age_us + j.ran]
            for job in sorted(self.queue, key=lambda j: j.background) if free else ():
                if held and job.background >= min(held):
                    return
                slot, need = self._slot_for(job, free)
                if self._waits_for_text(job, need, here, now):
                    continue
                if self._has_room(job, need, len(free), here):
                    self.queue.remove(job)
                    self.admissions += 1
                    slot.job, job.slot, job.order = job, slot, self.admissions
                    job.phase, job.admitted, job.need, job.long = READING, now, need, need > p.short
                    break
                if now - job.arrived > p.age_us:
                    return
            else:
                return

    def _slot_for(self, job, free):
        best = None
        for slot in free:
            plan = slot.state.plan(job.prompt)
            need = len(job.prompt) - plan.keep
            loses = len(slot.state.seq) - plan.shared > self.p.hold
            key = need + 256 * loses, slot.used, slot.number
            if best is None or key < best[0]:
                best = key, slot, need
        return best[1:]

    def _waits_for_text(self, job, need, here, now):
        p, n = self.p, len(job.prompt)
        for j in here:
            if job.request.chat and j.request.chat == job.request.chat:
                return True
            saves = need - n + j.slot.state.promise(j.text, job.prompt)
            if j.closing and saves > p.chunk:
                return True
            if j.background <= job.background and saves > p.hold and now - job.arrived < saves * p.read_us:
                return True
        return False

    def _has_room(self, job, need, free, here):
        rivals = [j for j in here if not j.closing and j.background <= job.background]
        if not rivals or free > 1:
            return True
        if job.background:
            return False
        return need <= self.p.short or all(j.phase == READING and 2 * need < j.left for j in rivals)

    def _pick(self):
        p = self.p
        here = [s.job for s in self.slots if s.job and not s.job.closing]
        rank = min((j.rank for j in here), default=0)
        readers = [j for j in here if j.rank == rank and j.phase == READING and j.left > 0]
        writers = [j for j in here if j.rank == rank and j.phase == WRITING]
        reader = min(readers, key=lambda j: (j.left, j.order), default=None)
        writer = min(writers, key=lambda j: (j.served, j.order), default=None)
        if reader is None or writer is None:
            return reader or writer
        return reader if (self.run < p.burst if self.reading else self.cycled >= p.cycles) else writer

    def _issue(self, work, jobs, now, branches=()):
        self.flight.append(_Flight(work, [(job, job.epoch) for job in jobs], now, branches))
        for job in jobs:
            job.open += 1
        return work

    def _ticket(self):
        self.tickets += 1
        return self.tickets

    def _read(self, job, now):
        p, slot, state, n = self.p, job.slot, job.slot.state, len(job.prompt)
        fresh, place = not job.opened, -1
        if fresh:
            job.cached, place, _ = state.open(job.prompt)
            slot.index.cut(job.cached)
            job.opened = True
        at = len(state.seq)
        count = min(p.chunk, n - at)
        due = state.due(n)
        if due:
            count = min(count, due.pos - at)
        if any(s.job and not s.job.closing and s.job.phase == WRITING and s.job.rank == job.rank for s in self.slots):
            if not self.reading:
                self.reading, self.run = True, 0
            count = min(count, p.burst - self.run)
            self.run += count
        else:
            self.reading, self.cycled = False, p.cycles
        tokens = tuple(job.prompt[at:at + count])
        state.wrote(at, count)
        state.extend(tokens)
        slot.index.extend(tokens)
        save = -1
        if due and due.pos == at + count:
            state.mark(due)
            save = due.place
        last = at + count == n
        seeds = tuple(lane_seed(job.request.seed, k) for k in range(job.request.branches)) if last else ()
        return self._issue(Work(READ, self._ticket(), job.request.id, slot.number, at, count, tokens, fresh, place, save, last, seeds), [job], now)

    def _start(self, job, first, now):
        if len(first) != job.request.branches:
            raise ValueError('the last read draws one token per branch')
        job.phase, job.first_at, job.first = WRITING, now, tuple(first)
        job.out += len(job.waiting)
        over = [(k, self._reason(job, first[k])) for k in job.waiting if job.room == 1 or first[k] in job.request.stops]
        if job.request.branches == 1:
            job.live.append(_Branch(job, job.waiting.popleft(), -1, 0, job.slot.index))
            job.live[0].cut = bool(over)
        else:
            for k, _ in over:
                job.waiting.remove(k)
        return self._ended(job, over)

    def _reason(self, job, token, full=True):
        return 'length' if full and token not in job.request.stops else 'stop'

    def _lane(self, b, rows=0, draft=PLAIN, fold=-1, own=True):
        job, block = b.job, self.p.state.block
        cell = b.pos if b.seat < 0 else b.base + b.pos - len(job.prompt) // block * block
        return Lane(job.request.id, b.number, job.slot.number, b.seat, b.pos, cell, b.index.text[-1], rows, job.room - b.wrote,
                    b.seed, job.request.stops, draft, fold, own)

    def _writes(self, passes):
        if self.reading:
            self.reading, self.cycled = False, 0
        self.cycled += passes

    def _fork(self, job, now):
        n, lanes = len(job.prompt), []
        self._writes(0)
        while job.waiting and job.seats:
            seat = min(job.seats)
            job.seats.remove(seat)
            b = _Branch(job, job.waiting.popleft(), seat, job.base + seat * job.size, CopyIndex(base=job.slot.index))
            job.slot.state.wrote(b.base, job.size)
            job.live.append(b)
            lanes.append(self._lane(b, own=False))
        work = Work(FORK, self._ticket(), job.request.id, job.slot.number, n, copy=n % self.p.state.block, lanes=tuple(lanes))
        return self._issue(work, [job], now)

    def _write(self, job, now):
        p, spec = self.p, self.p.state
        self._writes(1)
        jobs = [job]
        if p.mix:
            jobs = [s.job for s in self.slots if s.job and not s.job.closing and s.job.phase == WRITING and s.job.rank == job.rank]
        ready = sorted((b for j in jobs for b in j.live if not b.cut), key=lambda b: (b.served, b.job.slot.number, b.number))[:min(p.rows, p.lanes)]
        for b in ready:
            self.tick += 1
            b.served = b.job.served = self.tick
        ready.sort(key=lambda b: (b.job.slot.number, b.number))
        lanes = []
        for i, b in enumerate(ready):
            room = b.job.room - b.wrote
            share = p.rows // len(ready) + (i < p.rows % len(ready)) if len(ready) <= p.draft_lanes else 1
            fold = spec.folded(b.pos)
            fold, own = fold if fold > b.folded else -1, b.own
            if fold >= 0:
                b.folded, b.own = fold, True
            draft = self._copy(b, min(p.rows - len(ready), room - 1))
            lanes.append(self._lane(b, min(share, room), draft, fold, own))
        taking = [j for j in jobs if any(b.job is j for b in ready)]
        work = Work(WRITE, self._ticket(), job.request.id, job.slot.number, rows=p.rows, lanes=tuple(lanes))
        return self._issue(work, taking, now, ready)

    def _copy(self, b, cap):
        p, job = self.p, b.job
        if cap < 1:
            return PLAIN
        if job.source is None:
            job.source = CopyIndex(job.request.source)
        text = b.index.text
        found = max(b.index.follow(text, cap), job.source.follow(text, cap), key=lambda f: (f.matched, len(f.tokens)))
        if found.matched < p.copy_match or len(found.tokens) < min(p.copy_least, cap):
            return PLAIN
        return DraftProposal.copied(found)

    def _wrote(self, flight, results):
        ended = []
        if sum(r.rows for r in results) > flight.work.rows:
            raise ValueError('a pass had more rows than it may')
        for lane, b, r in zip(flight.work.lanes, flight.branches, results, strict=True):
            job, state = b.job, b.job.slot.state
            if not 1 <= len(r.out) == len(r.path) <= min(lane.room, r.rows) or r.path[0] != 0:
                raise ValueError('a pass keeps the anchor and gives one token for every row it keeps')
            if b.seat < 0:
                state.wrote(b.pos, r.rows)
                state.extend([lane.anchor, *r.out[:-1]])
            b.pos += len(r.path)
            b.wrote += len(r.out)
            job.out += len(r.out)
            b.index.extend(r.out)
            if b.cut or not (r.ended or b.wrote >= job.room or r.out[-1] in job.request.stops):
                continue
            b.cut = True
            ended += self._ended(job, [(b.number, self._reason(job, r.out[-1], b.wrote >= job.room))])
        return ended

    def _failed(self, job, work):
        job.epoch += 1
        job.slot.forget()
        if job.closing:
            return []
        if work.kind == READ and work.open and work.restore >= 0:
            job.opened, job.need, job.long = False, len(job.prompt), len(job.prompt) > self.p.short
            return []
        branches = sorted([*job.waiting, *(b.number for b in job.live if not b.cut)])
        job.waiting.clear()
        for b in job.live:
            b.cut = True
        return self._ended(job, [(k, 'failed') for k in branches])

    def audit(self):
        def holds(fact, name):
            if not fact:
                raise AssertionError(name)

        waiting = [f for f in self.flight if f.work.kind != READ]
        holds(len(self.flight) <= self.p.reads_open and (not waiting or len(self.flight) == 1), 'only reads overlap')
        for slot in self.slots:
            state, spec, job = slot.state, slot.state.spec, slot.job
            n = len(state.seq)
            holds(state.top >= n, 'the high-water mark covers the text')
            holds(not state.low or state.low <= max(0, n - spec.window), 'the window below the text is held')
            holds(n or not state.top, 'reading from 0 forgets the old high-water mark')
            holds(all(0 < m.pos <= n for m in state.marks), 'a bookmark lies on the text')
            holds(len({m.place for m in state.marks}) == len(state.marks), 'one bookmark per place')
            if job is None:
                continue
            holds(job.slot is slot and job not in self.queue, 'one request per slot')
            holds(job.open == sum(job in (j for j, _ in f.jobs) for f in self.flight), 'open work is counted')
            if job.phase == READING:
                holds(not job.opened or state.seq == job.prompt[:n], 'the slot holds the start of its prompt')
                continue
            seats = [b.seat for b in job.live if b.seat >= 0]
            if job.request.branches == 1:
                for b in job.live:
                    holds(slot.index.text == job.prompt + slot.index.text[len(job.prompt):], 'the text starts with the prompt')
                    holds(state.seq + slot.index.text[-1:] == slot.index.text and b.pos == n, 'the state holds all but the last token')
                continue
            holds(state.seq == job.prompt, 'the shared prompt is frozen')
            holds(len(set(seats) | set(job.seats)) == len(seats) + len(job.seats), 'one branch per seat')
            for b in job.live:
                first = b.base + b.pos - len(job.prompt) // spec.block * spec.block
                holds(b.base == job.base + b.seat * job.size and b.base >= len(job.prompt), 'private cells lie above the prompt')
                holds(b.base <= first and first + (0 if b.cut else 1) <= b.base + job.size, 'a branch stays in its cells')
                holds(b.own == (b.folded > spec.folded(len(job.prompt))), 'a private state is made at the first fold')
                holds(not spec.fold or b.pos - b.folded < spec.fold + self.p.rows, 'the log never overflows')


class _Flight:
    def __init__(self, work, jobs, at, branches):
        self.work, self.jobs, self.at, self.branches = work, jobs, at, branches


def step(scheduler, engine, clock):
    work = scheduler.next(clock())
    if work.kind == IDLE:
        return work, []
    if work.kind == READ:
        result = Done(first=tuple(engine.read(work)))
    elif work.kind == FORK:
        engine.fork(work)
        result = Done()
    else:
        cap = work.rows - len(work.lanes)
        drafts = [engine.draft(lane, cap) if lane.rows > 1 and not lane.draft.tokens else lane.draft for lane in work.lanes]
        drafts = scheduler.fill(work, drafts)
        draws = engine.write(work, drafts)
        results = tuple(verify(draft, draw, lane.pos, lane.room, lane.stops) for lane, draft, draw in zip(work.lanes, drafts, draws))
        engine.keep(work, results)
        result = Done(lanes=results)
    return work, scheduler.done(work, result, clock())
