from __future__ import annotations

import itertools
import json
import random
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from forge_paths import cxx

import prefix_cache as pc
import scheduler as sc
from prefix_cache import Bookmarks, CopyIndex, Item, StateSpec
from scheduler import FORK, GLIMMER, IDLE, MISTRAL, QWEN4, READ, WRITE, Done, DraftProposal, Profile, Request, Scheduler

SECOND = 1_000_000
NOISE = [0.192525421086, 0.693550867185, 0.172564774913]
M64 = (1 << 64) - 1


def mix(h, token):
    return ((h ^ (token + 0x9E3779B9)) * 0x100000001B3 + 0x51ED27) & M64


def hashes(tokens, h=1):
    out = []
    for token in tokens:
        h = mix(h, token)
        out.append(h)
    return out


class World:
    def __init__(self, vocab=40, script=None):
        self.vocab, self.script = vocab, script or {}

    def offers(self, a, b):
        habit = (a * 31 + b * 17 + 7) % self.vocab
        return habit, (habit * 5 + 3) % self.vocab

    def says(self, h, a, b, seed, position):
        if h in self.script:
            return self.script[h]
        u = sc.uniform(seed, position)
        first, second = self.offers(a, b)
        return first if u < 0.8 else second if u < 0.93 else h % self.vocab

    def tells(self, prompt, seed, room, stops=()):
        h, a, b = hashes(prompt)[-1], prompt[-2] if len(prompt) > 1 else 0, prompt[-1]
        out = []
        while True:
            token = self.says(h, a, b, seed, len(prompt) + len(out))
            out.append(token)
            if len(out) == room or token in stops:
                return out
            h, a, b = mix(h, token), b, token

    def learn(self, prompt, answer):
        h = hashes(prompt)[-1]
        for token in answer:
            self.script[h] = token
            h = mix(h, token)


class Cells:
    def __init__(self, count, ring):
        self.ring, self.pos, self.hash = ring, np.full(count, -1, np.int64), np.zeros(count, np.uint64)

    def at(self, cells):
        cells = np.asarray(cells)
        return cells % self.ring if self.ring else cells

    def put(self, cells, pos, hash):
        at = self.at(cells)
        self.pos[at], self.hash[at] = pos, np.array(hash, np.uint64)

    def move(self, source, target, pos):
        a, b = self.at(source), self.at(target)
        self.hash[b], self.pos[b] = self.hash[a].copy(), pos

    def holds(self, cells, pos, hash):
        at = self.at(cells)
        return bool((self.pos[at] == pos).all() and (self.hash[at] == np.array(hash, np.uint64)).all())


class Text:
    def __init__(self, tokens=(), offset=0, floor=0, folded=0, log=(), own=True):
        self.tokens = list(tokens)
        self.hashes = hashes(self.tokens)
        self.offset, self.floor, self.own = offset, floor, own
        self.state, self.log = (folded, self.hashes[folded - 1] if folded else 1), list(log)

    def cut(self, n):
        del self.tokens[n:], self.hashes[n:]

    def grow(self, tokens):
        self.hashes += hashes(tokens, self.hashes[-1] if self.hashes else 1)
        self.tokens += tokens


class Engine:
    def __init__(self, profile, world=None):
        self.p, self.spec, self.world, self.read_us = profile, profile.state, world or World(), profile.read_us
        count = self.spec.ring or profile.ctx + 64
        self.cells = [Cells(count, self.spec.ring) for _ in range(profile.slots)]
        self.texts = [Text() for _ in range(profile.slots)]
        self.marks = [{} for _ in range(profile.slots)]
        self.branches, self.frozen = {}, {}
        self.now, self.state_copies, self.cell_copies, self.passes, self.rows = 0, 0, 0, 0, 0
        self.said, self.last = {}, None

    def clock(self):
        return self.now

    def window(self, slot, text, pos):
        lo = max(0, pos - self.spec.window) if self.spec.ring else 0
        at = np.arange(lo, pos)
        cells = np.where(at >= text.floor, at + text.offset, at)
        assert self.cells[slot].holds(cells, at, text.hashes[lo:pos]), 'the window below a row is not what was written'
        if self.spec.fold:
            folded, h = text.state
            assert folded <= pos and text.log == text.tokens[folded:pos], 'the log is not the text since the last fold'
            assert h == (text.hashes[folded - 1] if folded else 1), 'the recurrent state is not the folded text'
            assert len(text.log) < self.spec.fold + self.p.rows

    def fold(self, text, to):
        folded, h = text.state
        assert folded < to <= len(text.tokens) and to % self.spec.fold == 0
        for token in text.log[:to - folded]:
            h = mix(h, token)
        text.state, text.log = (to, h), text.log[to - folded:]

    def read(self, w):
        text, cells = self.texts[w.slot], self.cells[w.slot]
        if w.open and w.restore >= 0:
            pos, tokens, held, state, log = self.marks[w.slot][w.restore]
            assert pos == w.start
            text = self.texts[w.slot] = Text(tokens)
            text.state, text.log = state, list(log)
            if self.spec.ring:
                cells.put(*held)
        elif w.open:
            if w.start == 0:
                text = self.texts[w.slot] = Text()
            else:
                assert not self.spec.fold or w.start >= text.state[0], 'a fold cannot be undone'
                text.cut(w.start)
                text.log = text.tokens[text.state[0]:] if self.spec.fold else []
        assert len(text.tokens) == w.start and w.count == len(w.tokens) > 0
        self.window(w.slot, text, w.start)
        text.grow(list(w.tokens))
        if self.spec.fold:
            text.log += w.tokens
            to = w.start + w.count
            if self.spec.folded(to) > text.state[0]:
                self.fold(text, self.spec.folded(to))
        at = np.arange(w.start, w.start + w.count)
        cells.put(at, at, text.hashes[w.start:])
        self.window(w.slot, text, w.start + w.count)
        if w.save >= 0:
            lo = max(0, len(text.tokens) - self.spec.window)
            held = np.arange(lo, len(text.tokens))
            self.marks[w.slot][w.save] = (len(text.tokens), list(text.tokens), (held, held, text.hashes[lo:]), text.state, tuple(text.log))
            assert len(self.marks[w.slot]) <= self.spec.places and w.save < self.spec.places
        self.now += w.count * self.read_us
        if not w.last:
            return []
        a, b = ([0] + text.tokens)[-2:]
        first = [self.world.says(text.hashes[-1], a, b, seed, len(text.tokens)) for seed in w.seeds]
        for k, token in enumerate(first):
            self.said[w.id, k] = [token]
        return first

    def fork(self, w):
        text, cells, n = self.texts[w.slot], self.cells[w.slot], w.start
        assert len(text.tokens) == n
        floor = n - w.copy
        assert w.copy == n % self.spec.block
        if self.frozen.get(w.slot, (0,))[0] != w.id:
            self.frozen[w.slot] = w.id, n, list(text.hashes), text.state
        for lane in w.lanes:
            assert (lane.cell - lane.pos) % self.spec.block == 0 and lane.pos == n and not lane.own
            branch = Text(text.tokens, lane.cell - n, floor, text.state[0], text.log, own=False)
            at = np.arange(floor, n)
            cells.move(at, at + branch.offset, at)
            self.cell_copies += w.copy
            self.branches[w.slot, lane.seat] = branch
        self.now += 500

    def text(self, lane):
        return self.texts[lane.slot] if lane.seat < 0 else self.branches[lane.slot, lane.seat]

    def draft(self, lane, cap):
        text = self.text(lane)

        def expand(path):
            a, b = [*text.tokens[-1:], lane.anchor, *path][-2:]
            one, two = self.world.offers(a, b)
            return ((one, 0.8), (two, 0.13)) if one != two else ((one, 0.9),)
        return DraftProposal.grow(expand, cap, 15)

    def write(self, w, drafts):
        self.last = drafts
        total = sum(d.rows for d in drafts)
        assert len(drafts) == len(w.lanes) and len(w.lanes) <= total <= w.rows == self.p.rows
        seen, tables = set(), []
        for lane, draft in zip(w.lanes, drafts):
            text = self.text(lane)
            assert len(text.tokens) == lane.pos and lane.own == text.own
            if lane.fold >= 0:
                if not text.own:
                    text.own = True
                    self.state_copies += 1
                self.fold(text, lane.fold)
            assert not self.spec.fold or len(text.log) < self.spec.fold
            draft.check()
            deep = draft.depths
            assert max(deep) < lane.room
            h = [mix(text.hashes[-1], lane.anchor)]
            for token, parent in zip(draft.tokens, draft.parents):
                h.append(mix(h[parent], token))
            spots = range(lane.cell, lane.cell + draft.rows)
            mine = {(lane.slot, int(c)) for c in self.cells[lane.slot].at(spots)}
            assert not mine & seen, 'two answers write the same cell'
            seen |= mine
            self.cells[lane.slot].put(spots, [lane.pos + d for d in deep], h)
            last = [lane.anchor, *draft.tokens]
            table = []
            for row in range(draft.rows):
                a = text.tokens[-1] if row == 0 else last[draft.parents[row - 1]]
                table.append(self.world.says(h[row], a, last[row], lane.seed, lane.pos + deep[row] + 1))
            tables.append((table, deep, lane.pos))
        for lane in w.lanes:
            self.window(lane.slot, self.text(lane), lane.pos)
        for slot in {lane.slot for lane in w.lanes if lane.seat >= 0}:
            self.unchanged(slot)
        self.passes += 1
        self.rows += total
        self.now += self.p.pass_us[total - 1] + self.p.lane_us * (len(drafts) - 1) + self.p.draft_us * sum(d.source == 'model' for d in drafts)

        def draw(table, deep, pos, row, position):
            assert position == pos + deep[row] + 1
            return table[row]
        return [lambda row, position, t=t: draw(*t, row, position) for t in tables]

    def unchanged(self, slot):
        _, n, hash, state = self.frozen[slot]
        lo = max(0, n - self.spec.window) if self.spec.ring else 0
        at = np.arange(lo, n)
        assert self.cells[slot].holds(at, at, hash[lo:]), 'the shared prompt changed'
        assert self.texts[slot].state == state, 'the shared recurrent state changed'

    def wreck(self, slot):
        self.texts[slot], self.marks[slot] = Text((7, 7, 7)), {}
        self.cells[slot].pos[:] = -1
        self.frozen.pop(slot, None)

    def keep(self, w, results):
        for lane, r, draft in zip(w.lanes, results, self.last):
            text = self.text(lane)
            path = np.array(r.path)
            at = np.arange(len(path))
            self.cells[lane.slot].move(lane.cell + path, lane.cell + at, lane.pos + at)
            kept = [lane.anchor, *(draft.tokens[row - 1] for row in r.path[1:])]
            text.grow(kept)
            if self.spec.fold:
                text.log += kept
            self.said[lane.id, lane.branch] += r.out


def play(s, e, arrivals=(), limit=100_000, watch=None):
    todo, log = sorted(arrivals, key=lambda a: a[0]), []
    for _ in range(limit):
        while todo and todo[0][0] <= e.now:
            at, request = todo.pop(0)
            s.add(request, at)
        began = e.now
        work, ended = sc.step(s, e, e.clock)
        s.audit()
        if work.kind == IDLE:
            if not todo:
                assert not s.jobs and not s.queue
                return log
            e.now = max(e.now, todo[0][0])
            continue
        log.append((work, began, e.now, ended))
        if watch:
            watch(work, began)
    raise AssertionError('the scheduler never came to rest')


def text(n, seed=0, vocab=40):
    r = random.Random(seed)
    return tuple(r.randrange(vocab) for _ in range(n))


def told(e, request, room=None):
    room = min(request.max_new, e.p.ctx - len(request.prompt) - e.p.rows) if room is None else room
    for k in range(request.branches):
        expected = e.world.tells(list(request.prompt), sc.lane_seed(request.seed, k), room, request.stops)
        assert e.said[request.id, k] == expected, (request.id, k)


TINY = StateSpec(ring=128, window=24, slack=8, block=8, every=32, grid=6, learned=3, early=4, near=4, worth=8)
SPECS = {
    'dense': StateSpec(),
    'ring': TINY,
    'hybrid': StateSpec(fold=16, block=4, every=32, grid=6, early=4, near=4, worth=8, tail=6),
    'recurrent': StateSpec(fold=1, block=1, every=32, grid=6, early=4, near=4, worth=8, tail=6),
    'ring and state': replace(TINY, fold=16, tail=6),
}


def tiny(kind='dense', **more):
    base = {'pass_us': tuple(1000 + 40 * r for r in range(16)), 'state': SPECS[kind], 'ctx': 4096, 'chunk': 16, 'short': 24, 'burst': 16,
            'cycles': 3, 'hold': 40, 'copy_match': 6, 'copy_least': 4, 'age_us': 200_000, 'draft_us': 100, 'lane_us': 20}
    return Profile(**{**base, **more})


@pytest.mark.parametrize('profile', [GLIMMER, QWEN4, MISTRAL], ids=lambda p: p.name)
def test_presets_answer_like_plain_decoding(profile):
    e = Engine(profile)
    s = Scheduler(profile)
    r = Request(1, text(3000), 200, seed=5)
    play(s, e, [(0, r)])
    told(e, r)
    assert e.passes < 200


class Fuzz:
    def __init__(self, seed, kind, make=Scheduler, **more):
        self.r = r = random.Random(seed)
        self.p = tiny(kind, slots=r.choice((1, 2, 2, 3)), mix=r.random() < 0.5, reads_open=r.choice((1, 2, 3)),
                      lanes=r.choice((2, 5, 24)), chunk=r.choice((7, 16, 40)), short=r.choice((24, 300, 2000)), hold=r.choice((40, 4000)),
                      burst=r.choice((5, 16, 64)), **more)
        self.e, self.s = Engine(self.p, World(r.choice((3, 12, 40)))), make(self.p)
        self.requests, self.ended, self.pending, self.chats, self.ids = {}, {}, [], [text(r.randrange(1, 200), seed)], itertools.count(1)
        self.kin, self.busy = r.choice((0.1, 0.9)), r.choice((0.04, 0.12))

    def prompt(self):
        r = self.r
        old = r.choice(self.chats) if r.random() < self.kin else ()
        kept = old[:r.randrange(len(old) + 1)] if r.random() < 0.6 else old
        fresh = text(r.choice((0, 1, 5, 30, 150, 600)), r.random())
        new = (kept + fresh)[:3000] or (1,)
        return new

    def request(self):
        r = self.r
        prompt = self.prompt()
        branches = r.choice((1, 1, 1, 2, 5, 24))
        return Request(next(self.ids), prompt, r.choice((1, 2, 9, 40, 90)), branches, r.randrange(1 << 30), prompt[:r.randrange(200)],
                       frozenset(r.sample(range(40), r.choice((0, 0, 1)))), r.random() < 0.25, r.choice((None, None, 'a', 'b')))

    def note(self, ended):
        for end in ended:
            assert (end.id, end.branch) not in self.ended, 'a branch ends once'
            self.ended[end.id, end.branch] = end
            if end.last:
                q = self.requests[end.id]
                assert all((q.id, k) in self.ended for k in range(q.branches)), 'the last branch ends the request'
                assert self.s.status(end.id).phase == sc.ENDED
                self.chats = [*self.chats[-6:], q.prompt + tuple(self.e.said.get((q.id, end.branch), ()))]

    def add(self):
        q = self.request()
        self.requests[q.id] = q
        try:
            self.s.add(q, self.e.now)
        except ValueError:
            assert q.branches > 1 and self.p.state.ring, 'only a ring can be too small for private answers'
            del self.requests[q.id]

    def ranks(self):
        out = {}
        for st in self.s.statuses():
            q = self.requests[st.id]
            if st.slot >= 0:
                out[st.id] = 2 * q.background + (st.phase == sc.READING and st.long and st.read < st.prompt)
        return out

    def ask(self):
        work = self.s.next(self.e.now)
        if work.kind == IDLE:
            return False
        for i in {lane.id for lane in work.lanes} | {work.id}:
            rank = 2 * self.requests[i].background + (work.kind == READ and self.s.status(i).long)
            assert all(rank <= other for k, other in self.ranks().items() if k != i), 'a lower class never goes first'
        if work.kind == READ:
            result = Done(first=tuple(self.e.read(work)))
        elif work.kind == FORK:
            self.e.fork(work)
            result = Done()
        else:
            cap = work.rows - len(work.lanes)
            drafts = [self.e.draft(lane, cap) if lane.rows > 1 and not lane.draft.tokens else lane.draft for lane in work.lanes]
            drafts = self.s.fill(work, drafts)
            draws = self.e.write(work, drafts)
            results = tuple(sc.verify(d, draw, lane.pos, lane.room, lane.stops) for lane, d, draw in zip(work.lanes, drafts, draws))
            self.e.keep(work, results)
            result = Done(lanes=results)
        self.pending.append((work, result))
        return True

    def land(self, ok=True):
        work, result = self.pending.pop(0)
        self.note(self.s.done(work, result if ok else Done(ok=False), self.e.now))

    def crash(self):
        for work, _ in self.pending:
            for slot in {lane.slot for lane in work.lanes} | {work.slot}:
                self.e.wreck(slot)
        while self.pending:
            self.land(ok=False)

    def run(self, steps, crashes=0.0, cancels=0.02):
        r = self.r
        for _ in range(steps):
            x = r.random()
            if x < self.busy and len(self.s.jobs) < 6:
                self.add()
            elif x < self.busy + cancels and self.s.jobs:
                self.cancel(r.choice(list(self.s.jobs)))
            elif x < self.busy + cancels + crashes and self.pending:
                self.crash()
            elif self.pending and r.random() < 0.5:
                self.land()
            elif not self.ask() and self.pending:
                self.land()
            else:
                self.e.now += r.choice((0, 0, 50, 3000))
            self.s.audit()
        while self.s.jobs or self.pending:
            if not self.ask():
                assert self.pending, 'work is left and nothing runs'
                self.land()
            self.s.audit()

    def cancel(self, id):
        q = self.requests[id]
        self.note(self.s.cancel(id, self.r.choice((-1, self.r.randrange(q.branches)))))

    def verdict(self):
        assert not self.s.jobs and not self.s.queue and all(s.job is None for s in self.s.slots)
        for q in self.requests.values():
            for k in range(q.branches):
                end = self.ended[q.id, k]
                got = self.e.said.get((q.id, k), [])
                room = min(q.max_new, self.p.ctx - len(q.prompt) - self.p.rows)
                want = self.e.world.tells(list(q.prompt), sc.lane_seed(q.seed, k), room, q.stops)
                if end.reason in ('stop', 'length'):
                    assert got == want, 'an answer differs from plain decoding'
                    assert end.reason == ('stop' if want[-1] in q.stops else 'length')
                else:
                    assert got == want[:len(got)], 'an answer cut short differs from plain decoding'
                    assert end.reason in ('cancelled', 'failed')


@pytest.mark.parametrize('kind', SPECS)
@pytest.mark.parametrize('seed', range(12))
def test_anything_goes(kind, seed):
    f = Fuzz(seed, kind)
    f.run(700)
    f.verdict()


@pytest.mark.parametrize('kind', SPECS)
@pytest.mark.parametrize('seed', range(6))
def test_anything_goes_while_passes_fail(kind, seed):
    f = Fuzz(1000 + seed, kind)
    f.run(700, crashes=0.02)
    f.verdict()


def alone(profile, request, world=None):
    e = Engine(profile, world)
    s = Scheduler(profile)
    log = play(s, e, [(0, request)])
    return e, log


def passes(log, id):
    return [(w.kind, began, ended, sum(len(lane.stops) >= 0 for lane in w.lanes)) for w, began, ended, _ in log if id in {w.id, *(lane.id for lane in w.lanes)}]


LONG = 60_000


@pytest.mark.parametrize('profile', [GLIMMER, replace(GLIMMER, slots=3), QWEN4, MISTRAL], ids=['glimmer', 'three slots', 'qwen4', 'mistral'])
def test_a_short_chat_behind_a_64k_read_waits_less_than_one_chunk(profile):
    r = random.Random(1)
    long, base = Request(1, text(LONG, 1), 40, chat='reader'), Engine(profile)
    chunk = profile.chunk * base.read_us
    for arrives in [0, 1, chunk - 1, chunk, *(r.randrange(LONG * base.read_us - chunk) for _ in range(6 if profile is GLIMMER else 1))]:
        chat = Request(2, text(199, 2), 60, chat='writer')
        e = Engine(profile)
        log = play(Scheduler(profile), e, [(0, long), (arrives, chat)])
        under_way = [(began, ended) for w, began, ended, _ in log if w.id == 1 and began < arrives < ended]
        mine = [(w, began, ended, over) for w, began, ended, over in log if w.id == 2]
        first = mine[0][1]
        assert first == (under_way[0][1] if under_way else arrives) or arrives == 0
        assert first - arrives < chunk
        assert not [w for w, began, _, _ in log if w.id == 1 and mine[0][1] <= began < mine[-1][2]], 'the read waits until the chat has its answer'
        told(e, long)
        told(e, chat)
        assert e.now == sum(ended - began for _, began, ended, _ in log), 'the card never idles'


def test_the_same_chat_behind_the_same_read_without_the_slots_waits_for_all_of_it():
    long, chat = Request(1, text(6505, 1), 40), Request(2, text(199, 2), 60)
    waits = {}
    for slots in (1, 2):
        p = replace(GLIMMER, slots=slots)
        e = Engine(p)
        log = play(Scheduler(p), e, [(0, long), (SECOND, chat)])
        waits[slots] = next(ended for w, _, ended, _ in log if w.id == 2 and w.last) - SECOND
    assert waits[1] > 5.5 * SECOND and waits[2] < 0.33 * SECOND


@pytest.mark.parametrize('open_reads', [2, 3])
def test_a_short_chat_goes_right_behind_the_chunks_in_flight(open_reads):
    p = replace(GLIMMER, reads_open=open_reads)
    s = Scheduler(p)
    s.add(Request(1, text(LONG, 1), 10), 0)
    flying = [s.next(0) for _ in range(open_reads)]
    assert [w.id for w in flying] == [1] * open_reads and s.next(0).kind == IDLE
    s.add(Request(2, text(150, 2), 10), 5)
    assert s.next(5).kind == IDLE
    s.done(flying.pop(0), Done(), 10)
    mine = s.next(10)
    assert (mine.id, mine.start, mine.count, mine.open) == (2, 0, 128, True)
    s.done(flying.pop(0), Done(), 20)
    rest = s.next(20)
    assert (rest.id, rest.start, rest.last) == (2, 128, True)
    for w in [*flying, mine]:
        s.done(w, Done(), 30)
        assert s.next(30).kind == IDLE, 'a chat about to write keeps the long read out'
    s.done(rest, Done(first=(3,)), 40)
    assert [lane.id for lane in s.next(40).lanes] == [2]


@pytest.mark.parametrize('profile', [GLIMMER, replace(GLIMMER, slots=3), QWEN4, MISTRAL], ids=['glimmer', 'three slots', 'qwen4', 'mistral'])
def test_a_long_read_behind_a_writer_costs_it_nothing(profile):
    writer = Request(1, text(300, 1), 400)
    e, plain = alone(profile, writer)
    span = plain[-1][2]
    r = random.Random(2)
    for arrives in [1, span // 2, span - 1, *(r.randrange(span) for _ in range(5))]:
        long = Request(2, text(LONG // 6, 3), 10)
        e = Engine(profile)
        log = play(Scheduler(profile), e, [(0, writer), (arrives, long)])
        assert passes(log, 1) == passes(plain, 1), 'every pass of the writer starts and ends when it would have alone'
        assert min(began for w, began, _, _ in log if w.id == 2) >= span
        told(e, writer)
        told(e, long)


@pytest.mark.parametrize('left', [130, 250, 700, 1024, 1025, 3000])
def test_the_tail_of_a_long_read_stays_parked_too(left):
    long, chat = Request(1, text(7000, 1), 10), Request(2, text(100, 2), 300)
    e = Engine(GLIMMER)
    log = play(Scheduler(GLIMMER), e, [(0, long), ((7000 - left) * e.read_us - 1, chat)])
    mine = [(began, ended) for w, began, ended, _ in log if w.id == 2]
    assert all(b == a for (_, a), (b, _) in itertools.pairwise(mine)), 'nothing runs between two passes of the chat'
    assert log[-1][0].id == 1


@pytest.mark.parametrize('writers', [2, 3, 4])
def test_writers_share_evenly(writers):
    p = tiny(slots=writers, short=100)
    e = Engine(p)
    order = []
    play(Scheduler(p), e, [(0, Request(k, text(50, k), 200)) for k in range(writers)], watch=lambda w, _: order.append(w.id) if w.kind == WRITE else None)
    for k in range(writers):
        told(e, Request(k, text(50, k), 200))
    busy = order[max(order.index(k) for k in range(writers)):min(len(order) - order[::-1].index(k) for k in range(writers))]
    assert len(busy) > 20 * writers and all(len(set(busy[i:i + writers])) == writers for i in range(len(busy) - writers))


def test_writers_that_may_mix_share_one_pass():
    p = tiny('hybrid', slots=2, short=100, mix=True)
    e = Engine(p)
    seen = []
    play(Scheduler(p), e, [(0, Request(k, text(50, k), 100)) for k in (1, 2)], watch=lambda w, _: seen.append(len(w.lanes)))
    assert seen.count(2) > 10
    for k in (1, 2):
        told(e, Request(k, text(50, k), 100))


def test_a_short_read_and_a_writer_take_turns():
    p = tiny(short=100, burst=16, cycles=3)
    e = Engine(p)
    log = play(Scheduler(p), e, [(0, Request(1, text(20, 1), 400)), (30_000, Request(2, text(90, 2), 10))])
    kinds = [w.kind for w, began, _, _ in log if began >= 30_000]
    reads = [i for i, kind in enumerate(kinds) if kind == READ]
    assert reads[0] == 0 and [b - a for a, b in itertools.pairwise(reads)] == [4] * (len(reads) - 1)
    assert all(w.count <= 16 for w, began, _, _ in log if w.id == 2 and w.kind == READ)


def test_the_shorter_of_two_long_reads_goes_first():
    p = tiny(short=24)
    for size, first in ((300, 2), (700, 1)):
        e = Engine(p)
        log = play(Scheduler(p), e, [(0, Request(1, text(1000, 1), 5)), (1, Request(2, text(size, 2), 5))])
        assert next(w.id for w, _, _, _ in log if w.kind == WRITE) == first


def test_a_long_read_is_never_starved():
    p = tiny(short=100, age_us=300_000)
    long = Request(0, text(1500, 1), 5)
    work = 1500 * 1000
    chats = [(k * 60_000, Request(k + 1, text(60, k), 60)) for k in range(200)]
    e = Engine(p)
    log = play(Scheduler(p), e, [(0, long), *chats])
    done = next(ended for w, _, ended, _ in log if w.id == 0 and w.last)
    one = max(sum(ended - began for w, began, ended, _ in log if w.id == k) for k in range(1, 201))
    assert work < done <= 2 * work + p.age_us + 2 * one
    for _, q in chats:
        told(e, q)
    between = [(w.id, began) for w, began, _, _ in log if w.kind == WRITE]
    reads = [(began, ended) for w, began, ended, _ in log if w.id == 0 and w.kind == READ]
    for k in range(1, 201):
        mine = [began for id, began in between if id == k]
        assert not [b for b, _ in reads if mine and mine[0] < b < mine[-1]], 'closing the door never slows the answer being written'


def test_background_work_waits_for_every_chat():
    p = tiny(short=100, slots=3)
    quiet = Request(1, text(60, 1), 900, branches=6, background=True)
    chats = [(20_000 + k * 150_000, Request(k + 2, text(60, k), 40)) for k in range(5)]
    e = Engine(p)
    log = play(Scheduler(p), e, [(0, quiet), *chats])
    for at, q in chats:
        spans = [(began, ended) for w, began, ended, _ in log if w.id == q.id]
        assert spans[0][0] - at < 3000 + 16_000 and all(b == a for (_, a), (b, _) in itertools.pairwise(spans))
        told(e, q)
    told(e, quiet)


def test_one_slot_is_kept_for_a_short_chat():
    p = tiny(short=100)
    s = Scheduler(p)
    s.add(Request(1, text(2000, 1), 50), 0)
    s.add(Request(2, text(1900, 2), 50), 0)
    s.add(Request(3, text(500, 3), 50, background=True), 0)
    s.next(0)
    assert [s.status(k).phase for k in (1, 2, 3)] == ['reading', 'queued', 'queued']
    s.add(Request(4, text(50, 4), 50), 1)
    assert s.next(1).id == 4


def test_a_request_waits_for_the_slot_that_already_holds_its_text():
    p = tiny(short=1000, hold=40)
    shared = text(600, 1)
    first, second = Request(1, shared + (1,), 60), Request(2, shared + (2, 3), 20)
    e = Engine(p)
    log = play(Scheduler(p), e, [(0, first), (610_000, second)])
    assert {w.slot for w, *_ in log} == {0} and sum(w.count for w, *_ in log if w.id == 2) == 2
    e = Engine(p)
    log = play(Scheduler(p), e, [(0, replace(first, max_new=3000)), (610_000, second)])
    began = min(began for w, began, _, _ in log if w.id == 2)
    assert 0 <= began - 610_000 - 599 * p.read_us < 3000, 'it waits no longer than the reading it hopes to save'
    e = Engine(p)
    log = play(Scheduler(p), e, [(0, replace(first, background=True)), (610_000, second)])
    assert min(began for w, began, _, _ in log if w.id == 2) < 613_000, 'nobody waits for background work'
    e = Engine(p)
    log = play(Scheduler(p), e, [(0, replace(first, chat='x')), (610_000, Request(2, text(50, 9), 20, chat='x'))])
    assert min(began for w, began, _, _ in log if w.id == 2) >= max(ended for w, _, ended, _ in log if w.id == 1), 'one chat runs one request at a time'


def test_a_chat_that_waits_for_itself_keeps_nobody_else_out():
    p = tiny(short=100, slots=2)
    e = Engine(p)
    first, second, other = Request(1, text(50, 1), 3000, chat='x'), Request(2, text(50, 2), 20, chat='x'), Request(3, text(50, 3), 20)
    log = play(Scheduler(p), e, [(0, first), (1000, second), (2 * p.age_us, other)])
    began = {id: min(began for w, began, _, _ in log if w.id == id) for id in (2, 3)}
    assert began[3] - 2 * p.age_us < 3000 and began[2] >= max(ended for w, _, ended, _ in log if w.id == 1)


@pytest.mark.parametrize('chat', ['x', None])
def test_a_chat_that_stops_and_asks_again_keeps_its_text(chat):
    p = tiny(short=100, hold=4000)
    e, s = Engine(p), Scheduler(p)
    asked = text(600, 1)
    s.add(Request(1, asked, 60, chat=chat), 0)
    while s.status(1).phase != 'writing':
        sc.step(s, e, e.clock)
    w = s.next(e.now)
    assert [end.reason for end in s.cancel(1)] == ['cancelled'] and s.status(1).phase == 'ended'
    s.add(Request(2, asked + (5, 6), 20, chat=chat), e.now)
    assert s.next(e.now).kind == IDLE
    drafts = s.fill(w, [e.draft(lane, 4) for lane in w.lanes])
    draws = e.write(w, drafts)
    results = [sc.verify(d, draw, lane.pos, lane.room) for d, draw, lane in zip(drafts, draws, w.lanes)]
    e.keep(w, results)
    assert s.done(w, Done(lanes=results), e.now) == []
    play(s, e)
    assert s.status(2).slot == 0 and s.status(2).cached >= 600
    told(e, Request(2, asked + (5, 6), 20))


@pytest.mark.parametrize('n', range(1, 25))
def test_branches_share_one_prompt_until_they_fold(n):
    p = QWEN4
    asked = text(1003 + n, n)
    r = Request(1, asked, 70, branches=n, seed=11)
    e, s = Engine(p), Scheduler(p)
    copies = []

    def watch(w, _):
        if w.kind == WRITE:
            assert len(w.lanes) == min(n, len(w.lanes)) and all(lane.fold < 0 or lane.pos >= p.state.folded(len(asked)) + 16 for lane in w.lanes)
            folded = sum(lane.fold >= 0 and not lane.own for lane in w.lanes)
            copies.append((max(lane.pos for lane in w.lanes) - len(asked), folded, e.state_copies))
    play(s, e, [(0, r)], watch=watch)
    told(e, r)
    before = [total for grown, _, total in copies if grown < 16 - len(asked) % 16]
    assert before and not any(before), 'one recurrent state serves every branch until its first fold'
    assert e.state_copies == (n if n > 1 else 0)
    assert e.cell_copies == (n * (len(asked) % 4) if n > 1 else 0), 'only the last partial block is ever copied'
    single, _ = alone(p, replace(r, branches=1))
    assert e.said[1, 0] == single.said[1, 0]
    assert len({tuple(e.said[1, k]) for k in range(n)}) == n or n == 1


@pytest.mark.parametrize('n', [2, 8, 24])
def test_branches_beside_a_chat(n):
    for mix in (False, True):
        p = replace(QWEN4, mix=mix)
        many, chat = Request(1, text(900, 1), 60, branches=n, seed=3), Request(2, text(200, 2), 120, seed=4)
        e = Engine(p)
        log = play(Scheduler(p), e, [(0, many), (360_000, chat)])
        told(e, many)
        told(e, chat)
        together = sum(len({lane.id for lane in w.lanes}) == 2 for w, *_ in log)
        assert (together > 0) == mix


def test_more_branches_than_seats_come_in_waves():
    p = replace(QWEN4, lanes=5)
    r = Request(1, text(500, 1), 40, branches=17, seed=9)
    e = Engine(p)
    log = play(Scheduler(p), e, [(0, r)])
    told(e, r)
    assert max(len(w.lanes) for w, *_ in log if w.kind == WRITE) == 5 and sum(w.kind == FORK for w, *_ in log) > 3
    p = replace(QWEN4, pass_us=QWEN4.pass_us[:6])
    e = Engine(p)
    log = play(Scheduler(p), e, [(0, r)])
    told(e, r)
    turns = [lane.branch for w, *_ in log if w.kind == WRITE for lane in w.lanes][:17 * 6]
    assert all(turns.count(k) == 6 for k in range(17)), 'every branch gets a turn before any gets a second'


def test_a_pruned_branch_leaves_the_others_alone():
    r = Request(1, text(500, 1), 60, branches=8, seed=2)
    e, s = Engine(QWEN4), Scheduler(QWEN4)
    s.add(r, 0)
    gone = {}
    while s.jobs:
        w, _ = sc.step(s, e, e.clock)
        s.audit()
        if w.kind == WRITE and len(gone) < 5 and w.ticket % 2:
            k = 7 - len(gone)
            gone[k] = s.cancel(1, k)
            assert not gone[k] or gone[k][0].reason == 'cancelled'
    for k in range(3):
        assert e.said[1, k] == e.world.tells(list(r.prompt), sc.lane_seed(2, k), 60)


def test_a_ring_too_small_for_private_answers_says_so():
    s = Scheduler(GLIMMER)
    s.add(Request(1, text(9000), 1000, branches=8), 0)
    with pytest.raises(ValueError, match='no cells'):
        s.add(Request(2, text(9000), 8000, branches=2), 0)
    for bad in (Request(3, (), 5), Request(3, text(5), 0), Request(3, text(5), 5, branches=25), Request(3, text(70_000), 5), Request(1, text(5), 5)):
        with pytest.raises(ValueError):
            s.add(bad, 0)
    assert list(s.jobs) == [1]


OPENCODE = 'Read file src/a.py, lines 1-4\n1: def f(x):\n2:     return x + 1\n3: \n4: print(f(2))'
OLD = '<file>\n00001| def f(x):\n00002|     return x + 1\n00003| \n00004| print(f(2))\n</file>'
CAT = '   1\tdef f(x):\n   2\t    return x + 1\n   3\t\n   4\tprint(f(2))'
ARROW = '1\u2192def f(x):\n2\u2192    return x + 1\n3\u2192\n4\u2192print(f(2))'
CODE = 'def f(x):\n    return x + 1\n\nprint(f(2))'
WRAPS = {
    'glimmer': '<|start|>tool<|message|><tool_output name="read">\n%s\n</tool_output><|eot|>',
    'qwen': '<|im_start|>user\n<tool_response>\n%s\n</tool_response><|im_end|>',
    'result': '<tool_result>%s</tool_result>',
    'mistral': '[TOOL_RESULTS]%s[/TOOL_RESULTS]',
}


@pytest.mark.parametrize('wrap', WRAPS)
@pytest.mark.parametrize(('body', 'head'), [(OPENCODE, 'Read file src/a.py, lines 1-4\n'), (OLD, ''), (CAT, ''), (ARROW, '')], ids=['opencode 2.4.1', 'old', 'cat -n', 'arrow'])
def test_numbered_files_lose_their_numbers(wrap, body, head):
    assert pc.copy_source_texts('before ' + WRAPS[wrap] % body + ' after') == [head + CODE]
    assert pc.message_source_texts([{'role': 'user', 'content': body}, {'role': 'tool', 'content': body}]) == [head + CODE]
    assert pc.message_source_texts([{'role': 'tool', 'content': [{'type': 'text', 'text': body}, {'type': 'image_url'}]}]) == [head + CODE]


def test_only_mostly_numbered_output_is_a_source():
    assert pc.unnumbered('Exit code 0\nall 12 tests passed') is None
    assert pc.unnumbered('1: a = 1\n2: b = 2\n\n[Output truncated. Continue reading with offset: 3]') == 'a = 1\nb = 2\n\n[Output truncated. Continue reading with offset: 3]'
    assert pc.unnumbered('1: a\nx\ny') is None and pc.unnumbered('') is None and pc.message_source_texts([{'role': 'tool', 'content': None}]) == []
    two = WRAPS['glimmer'] % 'ok' + WRAPS['qwen'] % CAT + WRAPS['glimmer'] % OLD
    assert pc.copy_source_texts(two) == [CODE, CODE]
    assert pc.copy_source_texts('<tool_output>\n1: never closed') == []


class Words:
    def __init__(self):
        self.ids, self.calls = {}, 0

    def encode(self, text):
        self.calls += 1
        return [self.ids.setdefault(w, len(self.ids)) for w in re.findall(r'\n| +|\w+|[^\w\s]', text)]

    def decode(self, ids):
        words = {i: w for w, i in self.ids.items()}
        return ''.join(words[i] for i in ids)


def test_a_source_is_tokenized_once():
    tok = Words()
    plain = pc.source_ids(tok, 'say "hi"\n')
    assert pc.source_ids(tok, 'say "hi"\n') is plain and tok.calls == 1
    both = pc.source_ids(tok, 'say "hi"\n', ('plain', 'json'))
    assert both[:len(plain)] == plain and both[len(plain)] == -1 and tok.decode(both[len(plain) + 1:]) == json.dumps('say "hi"\n')[1:-1]


def test_sources_are_joined_newest_last_and_capped():
    assert pc.join_source([]) == [] and pc.join_source([(), (1, 2)]) == [1, 2]
    assert pc.join_source([(1, 2), (3,), (1, 2)]) == [3, -1, 1, 2]
    assert pc.join_source([(1, 2, 3), (4, 5), (6, 7, 8)], cap=8) == [1, -1, 4, 5, -1, 6, 7, 8]
    for cap in range(1, 12):
        got = pc.join_source([(1, 2, 3), (4, 5), (6, 7, 8)], cap=cap)
        assert len(got) <= cap and got[-1] == (6, 7, 8)[min(cap, 3) - 1]


def by_hand(text, tail, cap, own, tries=32, longest=64, gram=4):
    n, best, seen = len(tail), (0, 0), 0
    if n < gram or cap < 1:
        return (0, ())
    for end in range(len(text) - 1, gram - 1, -1):
        if text[end] < 0 or min(text[end - gram:end]) < 0 or tuple(text[end - gram:end]) != tuple(tail[-gram:]):
            continue
        seen += 1
        if seen > tries:
            break
        k = next((k for k in range(longest) if k >= end or k >= n or text[end - 1 - k] != tail[n - 1 - k]), longest)
        if k > best[0]:
            best = (k, end)
    if not best[0]:
        return (0, ())
    chain = []
    for i in range(cap):
        at = best[1] + i
        token = text[at] if at < len(text) else chain[at - len(text)] if own else -1
        if token < 0:
            break
        chain.append(token)
    return (best[0], tuple(chain))


@pytest.mark.parametrize('seed', range(40))
def test_the_copy_index_finds_what_a_search_by_hand_finds(seed):
    r = random.Random(seed)
    vocab, tries, longest = r.choice((2, 3, 8)), r.choice((2, 32)), r.choice((6, 64))
    draw = lambda n: [r.randrange(-1 if r.random() < 0.05 else 0, vocab) for _ in range(n)]
    base = CopyIndex(draw(60))
    index, plain, branch = CopyIndex(), [], False
    for _ in range(60):
        if r.random() < 0.3 and len(plain) > (60 if branch else 0):
            n = r.randrange(60 if branch else 0, len(plain))
            index.cut(n)
            del plain[n:]
        elif r.random() < 0.1:
            index, plain, branch = CopyIndex(base=base), list(base.text), True
        more = draw(r.randrange(12))
        index.extend(more)
        plain += more
        cap = r.randrange(20)
        assert index.text == plain and index.follow(index.text, cap, tries, longest) == by_hand(plain, plain, cap, True, tries, longest)
        assert index.follow(base.text, cap, tries, longest) == by_hand(plain, base.text, cap, False, tries, longest)
    if branch:
        with pytest.raises(ValueError):
            index.cut(59)


def rewritten(lines=160, seed=4):
    r = random.Random(seed)
    names = ['count', 'total', 'index', 'value', 'left', 'right', 'name', 'size']
    code = [f'    {r.choice(names)}_{k} = {r.choice(names)}({r.randrange(1000)}, {r.choice(names)}[{k}])' for k in range(lines)]
    new = list(code)
    new[lines // 2] = '    changed = True'
    return code, new


READS = {
    'opencode 2.4.1': lambda code: '\n'.join([f'Read file a.py, lines 1-{len(code)}', *(f'{i}: {line}' for i, line in enumerate(code, 1))]),
    'old': lambda code: '\n'.join(['<file>', *(f'{i:05d}| {line}' for i, line in enumerate(code, 1)), '</file>']),
    'cat -n': lambda code: '\n'.join(f'{i:6d}\t{line}' for i, line in enumerate(code, 1)),
}


@pytest.mark.parametrize('style', READS)
def test_writing_a_file_back_is_copied_from_what_was_read(style):
    code, new = rewritten()
    tok, passed = Words(), {}
    prompt_text = WRAPS['glimmer'] % READS[style](code) + ' now change the middle line'
    answer = tok.encode('{"path": "a.py", "content": "' + '\n'.join(new) + '"}')
    prompt = tuple(tok.encode(prompt_text))
    for with_source in (True, False):
        source = pc.join_source([pc.source_ids(tok, t, GLIMMER.forms) for t in pc.copy_source_texts(prompt_text)]) if with_source else ()
        world = World(vocab=len(tok.ids))
        world.learn(prompt, answer)
        e = Engine(replace(GLIMMER, draft_us=0), world)
        e.draft = lambda lane, cap: sc.PLAIN
        r = Request(1, prompt, len(answer), source=tuple(source))
        log = play(Scheduler(e.p), e, [(0, r)])
        assert e.said[1, 0] == answer, 'the file on disk is the file that was meant'
        passed[with_source] = sum(w.kind == WRITE for w, *_ in log)
        copied = [lane.draft for w, *_ in log if w.kind == WRITE for lane in w.lanes if lane.draft.tokens]
        assert all(d.source == 'copy' and len(d.tokens) <= 31 for d in copied)
    assert len(answer) / passed[True] > 12 and passed[True] * 4 < passed[False]


def test_a_file_source_beats_the_numbered_view_only_when_it_matches_further():
    p = tiny(copy_match=4, copy_least=2)
    s = Scheduler(p)
    s.add(Request(1, (1, 2, 3, 4, 9, 9, 7, 1, 2, 3), 20, source=(8, 7, 1, 2, 3, 4, 5, 6)), 0)
    s.done(s.next(0), Done(first=(4,)), 1)
    lane = s.next(1).lanes[0]
    assert lane.draft.tokens == (5, 6)
    s = Scheduler(p)
    s.add(Request(1, (7, 1, 2, 3, 4, 9, 9, 7, 1, 2, 3), 20, source=(1, 2, 3, 4, 5, 6)), 0)
    s.done(s.next(0), Done(first=(4,)), 1)
    assert s.next(1).lanes[0].draft.tokens[:3] == (9, 9, 7)


def test_reading_from_the_start_forgets_the_old_high_water_mark():
    b = Bookmarks(GLIMMER.state)
    b.wrote(0, 30_000)
    b.extend(list(text(30_000, 1)))
    fresh = list(text(3000, 2))
    assert b.open(fresh) == (0, -1, 0) and b.top == 0 and b.low == 0
    b.wrote(0, 3000)
    b.extend(fresh)
    assert b.top == 3000
    for back in (1, 500, 2000, 2999):
        assert b.plan(fresh[:3000 - back] + [99]) == (3000 - back, -1, 3000 - back), 'the next question steps back for free'
    b.top = 30_000
    assert b.plan(fresh[:2500] + [99]).keep == 0


def test_a_new_chat_after_a_long_one_steps_back_for_free():
    e, s = Engine(GLIMMER), Scheduler(replace(GLIMMER, slots=1))
    e.p = s.p
    old, new = text(20_000, 1), text(3000, 2)
    play(s, e, [(0, Request(1, old, 20))])
    play(s, e, [(e.now, Request(2, new, 200))])
    again = new[:-40] + text(100, 3)
    play(s, e, [(e.now, Request(3, again, 20))])
    assert s.status(3).cached == len(new) - 40
    told(e, Request(3, again, 20))


@pytest.mark.parametrize('seed', range(30))
def test_the_ring_rule_is_exact(seed):
    r = random.Random(seed)
    spec = StateSpec(ring=64, window=12, slack=0, block=1, every=10**6)
    b, owner, unseen = Bookmarks(spec), [-1] * 64, itertools.count(100)

    def put(pos, rows):
        b.wrote(pos, rows)
        for q in range(pos, pos + rows):
            owner[q % 64] = q
    for _ in range(40):
        old = b.seq
        reachable = [c for c in range(len(old) + 1) if c == 0 or all(owner[q % 64] == q for q in range(max(0, c - 12), c))]
        assert [c for c in range(len(old) + 1) if b.reaches(c)] == reachable
        keep = r.randrange(len(old) + 1) if r.random() < 0.7 else 0
        ids = old[:keep] + [next(unseen)] + [r.randrange(9) for _ in range(r.randrange(80))]
        plan = b.open(ids)
        assert plan.shared == keep and plan.keep == (keep if keep in reachable else 0)
        while len(b.seq) < len(ids):
            n = min(r.randrange(1, 20), len(ids) - len(b.seq))
            put(len(b.seq), n)
            b.extend(ids[len(b.seq):len(b.seq) + n])
        for _ in range(r.randrange(12)):
            rows = r.randrange(1, 16)
            put(len(b.seq), rows)
            b.extend([r.randrange(9) for _ in range(r.randrange(1, rows + 1))])


def test_the_live_step_back_rule_is_kept_and_widened():
    s = GLIMMER.state
    for length in (100, 5000, 8128, 9000, 40_000):
        b = Bookmarks(s)
        b.extend(list(range(length)))
        b.wrote(0, length)
        for pos in range(0, length, 7):
            live = pos == 0 or (length - pos <= 8192 - 2048 - 64 and max(0, pos - 2048) >= max(0, length - 8192))
            assert not live or b.reaches(pos)
            assert not b.reaches(pos) or pos == 0 or max(0, pos - 2048) >= length + 64 - 8192


def test_bookmarks_go_where_chats_part():
    s = GLIMMER.state
    b = Bookmarks(s)

    def turn(ids):
        plan = b.open(ids)
        saved = []
        while len(b.seq) < len(ids):
            due = b.due(len(ids))
            to = min(due.pos if due else len(ids), len(b.seq) + 128)
            b.wrote(len(b.seq), to - len(b.seq))
            b.extend(ids[len(b.seq):to])
            if due and due.pos == to:
                b.mark(due)
                saved.append(to)
        return plan, saved
    system = list(text(13_000, 1))
    assert turn(system + list(text(9000, 2)))[1] == [4096, 8192, 12288, 16384, 20480]
    plan, saved = turn(system + [50] + list(text(9000, 3)))
    assert plan.keep == 12288 and saved == [12_968, 16384, 20480]
    plan, saved = turn(system + [51] + list(text(9000, 4)))
    assert plan.keep == 12_968 and max(m.place for m in b.marks) < s.places
    assert turn(list(text(6, 9)))[0].keep == 0 and b.marks == []


def test_a_recurrent_model_keeps_the_end_of_each_question():
    p = QWEN4
    e, s = Engine(p), Scheduler(p)
    asked = text(9000, 1)
    play(s, e, [(0, Request(1, asked, 100))])
    follow = asked + text(700, 2)
    play(s, e, [(e.now, Request(2, follow, 50))])
    assert s.status(2).cached == 9000 - 32
    play(s, e, [(e.now, Request(3, follow + text(80, 3), 50))])
    assert s.status(3).cached == 9700 - 32
    told(e, Request(3, follow + text(80, 3), 50))


def test_the_reach_guard_never_rewrites_what_is_out_of_reach():
    r = random.Random(3)
    for _ in range(200):
        steps = [[Item(r.randrange(20, 2900), r.choice((None, 'screen', 'file')), 15) for _ in range(r.randrange(1, 4))] for _ in range(30)]
        reach = r.choice((800, 5200))
        full = pc.taken_out(steps, reach)
        for t in range(len(steps)):
            now = pc.taken_out(steps[:t + 1], reach)
            before = pc.taken_out(steps[:t], reach) if t else []
            assert now == [spot for spot in full if spot in now] and set(before) <= set(now), 'what was sent once stays as it was sent'
            sizes = [steps[i][k].stub if (i, k) in before else steps[i][k].size for i in range(t) for k in range(len(steps[i]))]
            order = [(i, k) for i in range(t) for k in range(len(steps[i]))]
            for spot in set(now) - set(before):
                assert sum(sizes[order.index(spot):]) <= reach
                assert steps[spot[0]][spot[1]].key in {item.key for item in steps[t]}


def test_a_screenshot_goes_when_the_next_one_comes_and_costs_no_second_reading():
    def rendered(steps, out):
        ids = []
        for t, step in enumerate(steps):
            for k, item in enumerate(step):
                ids += text(item.stub if (t, k) in out else item.size, (t, k, (t, k) in out).__hash__() & 0xFFFF)
        return ids
    r = random.Random(5)
    steps = [[Item(12_000)]]
    b = Bookmarks(GLIMMER.state)
    read, sent = [], []
    for t in range(1, 40):
        steps.append([Item(2800, 'screen', 15), Item(r.randrange(60, 400))])
        ids = rendered(steps, pc.taken_out(steps))
        plan = b.open(ids)
        read.append(len(ids) - plan.keep)
        sent.append(len(ids))
        b.wrote(plan.keep, len(ids) - plan.keep)
        b.extend(ids[plan.keep:])
        assert t == 1 or (plan.place < 0 and plan.keep > 0), 'every turn steps back for free'
    assert max(read[1:]) < 2 * 2800 + 1000 and sent[-1] < 12_000 + 2800 + 40 * 420


def test_shared_noise_matches_the_engines():
    assert [round(sc.uniform(seed, pos, stream), 12) for seed, pos, stream in ((0, 0, 0), (1, 2, 3), (M64, 70_000, 15))] == NOISE
    assert sc.lane_seed(7, 0) == 7 and len({sc.lane_seed(7, k) for k in range(24)}) == 24
    draws = [sc.uniform(sc.lane_seed(5, k), pos) for k in range(24) for pos in range(400)]
    assert abs(sum(draws) / len(draws) - 0.5) < 0.01 and 0 <= min(draws) < max(draws) < 1


def tree(r, nodes):
    parents, tokens, reach = [], [], []
    while len(tokens) < nodes:
        parent, token = r.randrange(len(tokens) + 1), r.randrange(12)
        if (parent, token) not in zip(parents, tokens):
            parents.append(parent)
            tokens.append(token)
            reach.append((reach[parent - 1] if parent else 1.0) * r.choice((0.25, 0.5, 0.9, 1.0)))
    return DraftProposal(tuple(tokens), tuple(parents), tuple(reach), 'model').check()


@pytest.mark.parametrize('seed', range(60))
def test_a_drafted_walk_says_what_plain_decoding_says(seed):
    r = random.Random(seed)
    draft = tree(r, r.randrange(12))
    after = {}
    says = lambda path: after.setdefault(path, r.randrange(12))
    paths = [()]
    for token, parent in zip(draft.tokens, draft.parents):
        paths.append((*paths[parent], token))
    room, stops = r.randrange(1, 9), set(r.sample(range(12), r.randrange(3)))
    got = sc.verify(draft, lambda row, position: says(paths[row]), 100, room, stops)
    plain = []
    while True:
        plain.append(says(tuple(plain)))
        over = plain[-1] in stops or len(plain) == room
        if over or tuple(plain) not in paths:
            break
    assert (list(got.out), got.ended, got.rows) == (plain, over, draft.rows)
    assert [paths[row] for row in got.path] == [tuple(plain[:k]) for k in range(len(plain))]


def test_a_broken_draft_is_refused():
    for bad in (DraftProposal((1, 2), (0,), (1.0, 1.0)), DraftProposal((1,), (1,), (0.5,)), DraftProposal((1, 1), (0, 0), (0.5, 0.4)),
                DraftProposal((1, 2), (0, 1), (0.5, 0.6)), DraftProposal((1,), (0,), (1.5,)), DraftProposal((1,), (-1,), (0.5,))):
        with pytest.raises(ValueError):
            bad.check()


@pytest.mark.parametrize('seed', range(40))
def test_growing_takes_the_likeliest_nodes(seed):
    r = random.Random(seed)
    table = {}

    def expand(path):
        if path not in table:
            chances = sorted((r.random() / 2 for _ in range(r.randrange(1, 4))), reverse=True)
            table[path] = [(k, c) for k, c in enumerate(chances)]
        return table[path]
    depth, nodes = r.randrange(1, 5), r.randrange(0, 20)
    draft = DraftProposal.grow(expand, nodes, depth).check()
    everything, walk = [], [((), 1.0)]
    while walk:
        path, up = walk.pop()
        if len(path) < depth:
            for token, chance in expand(path):
                everything.append(up * chance)
                walk.append(((*path, token), up * chance))
    assert sorted(draft.reach, reverse=True) == pytest.approx(sorted(everything, reverse=True)[:nodes])
    assert list(draft.reach) == sorted(draft.reach, reverse=True)


@pytest.mark.parametrize('seed', range(60))
def test_rows_go_where_they_bring_most_tokens_a_second(seed):
    r = random.Random(seed)
    drafts = [tree(r, r.randrange(5)) for _ in range(r.randrange(1, 4))]
    cap = r.randrange(len(drafts), len(drafts) + 9)
    us = list(itertools.accumulate(r.choice((0, 10, 200, 3000)) for _ in range(cap)))
    cost = lambda rows: 1000 + us[rows - 1]
    got = sc.fill(drafts, cap, cost)
    for draft in got:
        draft.check()

    def closed(draft):
        for size in range(len(draft.tokens) + 1):
            for nodes in itertools.combinations(range(len(draft.tokens)), size):
                if all(draft.parents[i] == 0 or draft.parents[i] - 1 in nodes for i in nodes):
                    yield nodes
    value = lambda picks: (len(drafts) + sum(d.reach[i] for d, nodes in picks for i in nodes)) / cost(len(drafts) + sum(len(nodes) for _, nodes in picks))
    best = max(value(list(zip(drafts, picks))) for picks in itertools.product(*map(closed, drafts)) if len(drafts) + sum(map(len, picks)) <= cap)
    mine = (len(drafts) + sum(sum(d.reach) for d in got)) / cost(sum(d.rows for d in got))
    assert sum(d.rows for d in got) <= cap and mine == pytest.approx(best)
    assert all(set(d.tokens) <= set(o.tokens) for d, o in zip(got, drafts))


def test_times_add_up():
    p = tiny(short=100)
    e, s = Engine(p), Scheduler(p)
    log = play(s, e, [(0, Request(1, text(900, 1), 50)), (100_000, Request(2, text(40, 2), 80))])
    for id in (1, 2):
        st, spans = s.status(id), [(began, ended) for w, began, ended, _ in log if w.id == id]
        assert st.ran_us == sum(b - a for a, b in spans) and st.queued_us + st.parked_us + st.ran_us == spans[-1][1] - (0 if id == 1 else 100_000)
        assert st.phase == 'ended' and st.out == len(e.said[id, 0]) and st.first_us > 0
    assert s.status(1).turns == 1 and s.status(3) is None and s.statuses() == []


def test_work_must_come_back_in_order():
    s = Scheduler(GLIMMER)
    s.add(Request(1, text(1000), 5), 0)
    a, b = s.next(0), s.next(0)
    with pytest.raises(ValueError, match='order'):
        s.done(b, Done(), 1)
    s.done(a, Done(), 1)
    s.done(b, Done(), 1)


def test_a_failed_restore_is_read_again_from_the_start():
    p = tiny('ring', chunk=16, reads_open=2, slots=1)
    e, s = Engine(p), Scheduler(p)
    old = text(300, 1)
    play(s, e, [(0, Request(1, old, 10))])
    again = old[:120] + text(60, 2)
    s.add(Request(2, again, 10), e.now)
    first, second = s.next(e.now), s.next(e.now)
    assert first.restore >= 0 and first.open and first.start > 0 and second.start == first.start + first.count
    e.wreck(first.slot)
    assert s.done(first, Done(ok=False), e.now) == []
    third = s.next(e.now)
    assert (third.open, third.restore, third.start) == (True, -1, 0)
    assert s.done(second, Done(ok=False), e.now) == []
    s.done(third, Done(first=tuple(e.read(third))), e.now)
    play(s, e)
    told(e, Request(2, again, 10))
    s.add(Request(3, text(50, 3), 10), e.now)
    w = s.next(e.now)
    assert [end.reason for end in s.done(w, Done(ok=False), e.now)] == ['failed'] and s.status(3).phase == 'ended'


KINDS = {IDLE: 0, READ: 1, FORK: 2, WRITE: 3}
PHASES = {'queued': 0, 'reading': 1, 'writing': 2, 'ended': 3}
REASONS = {'stop': 0, 'length': 1, 'cancelled': 2, 'failed': 3}
SOURCES = {'plain': 0, 'copy': 1, 'model': 2}


def many(values):
    values = [int(v) for v in values]
    return [len(values), *values]


def coded(text):
    return 'x' + text.encode().hex()


def bits(x):
    return struct.unpack('<Q', struct.pack('<d', x))[0]


def draft_words(d):
    return [SOURCES[d.source], *many(d.tokens), *many(d.parents), *many(map(bits, d.reach))]


def ended_words(ended):
    return ['ended', *(v for end in ended for v in (end.id, end.branch, REASONS[end.reason], int(end.last)))]


def status_words(s):
    return ['status', s.id, PHASES[s.phase], *(int(v) for v in s[2:])]


def work_words(w):
    words = ['work', KINDS[w.kind], w.ticket, w.id, w.slot, w.start, w.count, int(w.open), w.restore, w.save, int(w.last), w.copy, w.rows, *many(w.tokens), *many(w.seeds)]
    for lane in w.lanes:
        words += ['lane', lane.id, lane.branch, lane.slot, lane.seat, lane.pos, lane.cell, lane.anchor, lane.rows, lane.room, lane.seed, lane.fold, int(lane.own), len(lane.stops)]
        words += draft_words(lane.draft)
    return words


def profile_words(p):
    s = p.state
    return ['profile', s.ring, s.window, s.slack, s.block, s.fold, s.every, s.grid, s.learned, s.early, s.near, s.worth, s.tail, p.ctx, p.slots, p.chunk, p.reads_open,
            p.lanes, p.draft_lanes, p.short, p.burst, p.cycles, p.hold, p.copy_match, p.copy_least, int(p.mix), p.read_us, p.lane_us, p.draft_us, p.age_us, *many(p.pass_us)]


def line(words):
    return ' '.join(map(str, words))


class Recorder(Scheduler):
    def __init__(self, profile):
        super().__init__(profile)
        self.asked, self.told = [line(profile_words(profile))], ['ok']

    def note(self, asked, told):
        self.asked.append(line(asked))
        self.told.append(line(told))

    def add(self, request, now):
        r = request
        asked = ['add', now, r.id, r.max_new, r.branches, r.seed, int(r.background), coded(r.chat or ''), *many(r.prompt), *many(r.source), *many(sorted(r.stops))]
        try:
            super().add(request, now)
        except ValueError:
            self.note(asked, ['refused'])
            raise
        self.note(asked, ['ok'])

    def cancel(self, id, branch=-1):
        ended = super().cancel(id, branch)
        self.note(['cancel', id, branch], ended_words(ended))
        return ended

    def next(self, now):
        work = super().next(now)
        self.note(['next', now], work_words(work))
        return work

    def fill(self, work, drafts):
        chosen = super().fill(work, drafts)
        self.note(['fill', len(drafts), *(v for d in drafts for v in draft_words(d))], ['fill', *(v for d in chosen for v in draft_words(d))])
        return chosen

    def done(self, work, result=Done(), now=0):
        ended = super().done(work, result, now)
        lanes = [v for r in result.lanes for v in (*many(r.path), *many(r.out), r.rows, int(r.ended))]
        self.note(['done', now, int(result.ok), *many(result.first), len(result.lanes), *lanes], ended_words(ended))
        self.note(['statuses'], [v for s in super().statuses() for v in status_words(s)])
        for end in ended:
            if end.last:
                self.note(['status', end.id], status_words(super().status(end.id)))
        return ended


@pytest.fixture(scope='session')
def native(tmp_path_factory):
    compiler = next((str(c) for c in (cxx(), shutil.which('g++')) if c and Path(c).exists()), None)
    if compiler is None:
        pytest.skip('no C++20 compiler on this machine')
    exe = tmp_path_factory.mktemp('sched') / 'trace.exe'
    quiet = {'creationflags': 0x4000} if sys.platform == 'win32' else {}
    built = subprocess.run([compiler, '-std=c++20', '-O1', '-Wall', '-Wextra', '-Werror', str(HERE / 'trace.cpp'), '-o', str(exe)], capture_output=True, text=True, **quiet)
    assert built.returncode == 0, built.stderr[-4000:]

    def same(asked, told):
        ran = subprocess.run([str(exe)], input='\n'.join(asked) + '\n', capture_output=True, text=True, **quiet)
        got = [' '.join(row.split()) for row in ran.stdout.splitlines()]
        assert ran.returncode == 0 and len(got) == len(asked)
        for i, (question, mine, theirs) in enumerate(zip(asked, told, got)):
            assert mine == theirs, f'line {i}: {question[:300]}'
    return same


@pytest.mark.parametrize('kind', SPECS)
def test_the_header_takes_every_decision_the_reference_takes(native, kind):
    for seed in range(8):
        f = Fuzz(seed, kind, Recorder)
        f.run(500, crashes=0.01 * (seed % 2))
        f.verdict()
        native(f.s.asked, f.s.told)


@pytest.mark.parametrize('profile', [GLIMMER, QWEN4, MISTRAL], ids=lambda p: p.name)
def test_the_header_agrees_at_full_size(native, profile):
    e, s = Engine(profile), Recorder(profile)
    old = text(9000, 1)
    play(s, e, [(0, Request(1, old, 60, seed=1)), (700_000, Request(2, text(199, 2), 80, seed=2)), (900_000, Request(3, old[:7000] + text(900, 3), 40, seed=3)),
                (1_000_000, Request(4, text(500, 4), 30, branches=6, seed=4, background=True, source=old[:300]))])
    native(s.asked, s.told)
    s, state = profile, profile.state
    which = [GLIMMER, QWEN4, MISTRAL].index(profile)
    native([f'preset {which}'], [line([s.name, state.ring, state.window, state.slack, state.block, state.fold, state.tail, s.ctx, s.slots, s.chunk, s.reads_open, s.lanes, s.draft_lanes,
                                       s.short, s.burst, s.cycles, s.hold, s.copy_match, s.copy_least, int(s.mix), s.read_us, s.lane_us, s.draft_us, s.age_us, int('json' in s.forms),
                                       *many(s.pass_us)])])


def test_the_header_agrees_on_every_small_part(native):
    r, asked, told = random.Random(8), [], []

    def ask(question, answer):
        asked.append(line(question))
        told.append(line(answer))

    def offers(path):
        h = 11
        for token in path:
            h = (h * 31 + token + 7) % 1000003
        return [((h // 4 + k) % 50, (h % 97 + 1) / 98.0 / (k + 1)) for k in range(h % 4)]
    for _ in range(200):
        seed, position, stream = r.randrange(1 << 64), r.randrange(1 << 20), r.randrange(16)
        ask(['uniform', seed, position, stream], [bits(sc.uniform(seed, position, stream)), sc.lane_seed(seed, position % 24)])
        nodes, depth = r.randrange(32), r.randrange(1, 16)
        ask(['grow', nodes, depth], draft_words(DraftProposal.grow(offers, nodes, depth)))
        draft, room, stops = tree(r, r.randrange(12)), r.randrange(1, 9), r.sample(range(12), r.randrange(3))
        table = [r.randrange(12) for _ in range(draft.rows)]
        got = sc.verify(draft, lambda row, _: table[row], 5, room, stops)
        ask(['verify', 5, room, *many(stops), *many(table), *draft_words(draft)], [*many(got.path), *many(got.out), got.rows, int(got.ended), *many(draft.depths)])
        parts = [[r.randrange(5) for _ in range(r.randrange(5))] for _ in range(r.randrange(6))]
        cap = r.randrange(1, 15)
        ask(['join', cap, len(parts), *(v for part in parts for v in many(part))], many(pc.join_source(parts, cap)))
        steps = [[Item(r.randrange(2000), r.choice(('', 'a', 'b')) or None, r.randrange(20)) for _ in range(r.randrange(3))] for _ in range(r.randrange(20))]
        ask(['taken', 3000, len(steps), *(v for step in steps for v in (len(step), *(x for i in step for x in (i.size, coded(i.key or ''), i.stub))))],
            [v for spot in pc.taken_out(steps, 3000) for v in spot])
    pieces = ['1: ', '12:', '3| ', '00004|', '\t', '7\t', '9\u2192', ' ', '\n', '\n', '\r', 'x = "a"', '\\', '\x01', '\x7f', 'h\u00e9\U0001F600', '<file>\n', '\n</file>', '</file>',
              '<tool_output name="read">\n', '<tool_output', '>', '</tool_output>', '<tool_response>', '</tool_response>', '<tool_result>', '</tool_result>', '[TOOL_RESULTS]', '[/TOOL_RESULTS]']
    for k in range(1500):
        prompt = ''.join(r.choice(pieces) for _ in range(r.randrange(40)))
        ask(['texts', coded(prompt)], [v for t in pc.copy_source_texts(prompt) for v in [coded(t)]])
        body = ''.join(r.choice(pieces[:19]) for _ in range(r.randrange(14)))
        got = pc.unnumbered(body)
        ask(['unnumbered', coded(body)], [] if got is None else [coded(got)])
        ask(['json', coded(body)], [coded(json.dumps(body, ensure_ascii=False)[1:-1])])
    indexes = []
    for k in range(1500):
        x = r.random()
        if x < 0.02 or not indexes:
            base = r.randrange(-1, len(indexes))
            index = CopyIndex(base=indexes[base] if base >= 0 else None)
            if base >= 0:
                indexes[base].frozen = True
            index.frozen = False
            indexes.append(index)
            ask(['index', base], ['ok'])
            continue
        at = r.randrange(len(indexes))
        index = indexes[at]
        if x < 0.5 and not index.frozen:
            ids = [r.randrange(-1 if r.random() < 0.1 else 0, 3) for _ in range(r.randrange(400) if r.random() < 0.1 else r.randrange(20))]
            index.extend(ids)
            ask(['extend', at, *many(ids)], [len(index.text)])
        elif x < 0.6 and not index.frozen and len(index.text) > index.start:
            n = r.randrange(index.start, len(index.text))
            index.cut(n)
            ask(['cut', at, n], [n])
        else:
            tail, cap, tries, longest = r.randrange(len(indexes)), r.randrange(20), r.choice((1, 3, 32)), r.choice((5, 64))
            got = index.follow(indexes[tail].text, cap, tries, longest)
            ask(['follow', at, tail, cap, tries, longest], [got.matched, *many(got.tokens)])
    ask(['source', 1, 5, coded('ab'), coded('ab'), coded('c"'), coded('d'), coded('ab')],
        [*many([97, 98, -1, 97, 98]), *many([97, 98, -1, 97, 98]), *many([99, 34, -1, 99, 92, 34]), *many([100, -1, 100]), *many([97, 98, -1, 97, 98]), 8])
    native(asked, told)
