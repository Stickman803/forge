from __future__ import annotations

import functools
import itertools
import json
import re
from collections import namedtuple
from dataclasses import dataclass

REACH = 5200
ANYWHERE = 1 << 62

NUMBERED = re.compile(r'\s*[0-9]+(?:\| ?|: ?|\t|\u2192)(.*)', re.ASCII | re.DOTALL)
WRAPPER = re.compile(r'\A\s*<file>\n|\n?</file>\s*\Z', re.ASCII)
TOOL_OUTPUT = re.compile(
    r'<tool_output[^>]*>(.*?)</tool_output>|<tool_response>(.*?)</tool_response>'
    r'|<tool_result>(.*?)</tool_result>|\[TOOL_RESULTS\](.*?)\[/TOOL_RESULTS\]', re.DOTALL)

Open = namedtuple('Open', 'keep place shared')
Mark = namedtuple('Mark', 'pos place')
Copied = namedtuple('Copied', 'matched tokens')


def common(a, b):
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class StateSpec:
    ring: int = 0
    window: int = 0
    slack: int = 64
    block: int = 32
    fold: int = 0
    every: int = 4096
    grid: int = 56
    learned: int = 3
    early: int = 32
    near: int = 64
    worth: int = 512
    tail: int = 0

    def __post_init__(self):
        if self.ring and self.ring < self.window + self.slack + self.block:
            raise ValueError('the ring must hold the window, the slack and one block')
        if min(self.block, self.every, self.learned) < 1 or min(self.window, self.slack, self.fold, self.tail) < 0:
            raise ValueError('state sizes')

    @property
    def free(self):
        return not self.ring and not self.fold

    @property
    def reach(self):
        return 0 if self.fold else ANYWHERE if not self.ring else self.ring - self.window - self.slack

    @property
    def places(self):
        return self.learned + 1 + self.grid

    def folded(self, pos):
        return pos // self.fold * self.fold if self.fold else 0


class Bookmarks:
    def __init__(self, spec=StateSpec()):
        self.spec = spec
        self.forget()

    def forget(self):
        self.seq, self.marks, self.want = [], [], []
        self.top = self.low = self.turn = 0

    def reaches(self, pos):
        s = self.spec
        if pos == 0:
            return True
        if pos > len(self.seq) or pos < s.folded(len(self.seq)):
            return False
        return not s.ring or max(0, pos - s.window) >= max(self.low, self.top + s.slack - s.ring)

    def plan(self, ids):
        shared = min(common(self.seq, ids), len(ids) - 1)
        if self.reaches(shared):
            return Open(shared, -1, shared)
        best = max((m for m in self.marks if m.pos <= shared), default=None)
        return Open(best.pos, best.place, shared) if best else Open(0, -1, shared)

    def open(self, ids):
        plan = self.plan(ids)
        self.marks = [m for m in self.marks if m.pos <= plan.shared]
        if plan.keep < plan.shared and plan.shared >= self.spec.worth:
            self.learn(plan.shared - self.spec.early)
        if plan.keep == 0:
            self.top = self.low = 0
        elif plan.place >= 0:
            self.top, self.low = plan.keep, max(0, plan.keep - self.spec.window)
        del self.seq[plan.keep:]
        return plan

    def learn(self, pos):
        if any(abs(w - pos) <= self.spec.near for w in self.want):
            return
        self.want = self.want[-(self.spec.learned - 1):] if self.spec.learned > 1 else []
        self.want.append(pos)

    def wrote(self, pos, rows):
        self.top = max(self.top, pos + rows)

    def extend(self, ids):
        self.seq += ids

    def due(self, end):
        s, at = self.spec, len(self.seq)
        if s.free:
            return None
        spots = [Mark(q, self.turn) for q in self.want if at < q <= end]
        q = end - s.tail
        if s.tail and q > at and q - max((m.pos for m in self.marks), default=0) >= s.worth:
            spots.append(Mark(q, s.learned))
        q = (at // s.every + 1) * s.every
        if q <= end and q // s.every <= s.grid:
            spots.append(Mark(q, s.learned + q // s.every))
        spots = [m for m in spots if not any(abs(m.pos - o.pos) <= s.near for o in self.marks)]
        return min(spots, key=lambda m: (m.pos, -m.place), default=None)

    def mark(self, mark):
        s = self.spec
        if mark.pos != len(self.seq) or (s.ring and max(0, mark.pos - s.window) < max(self.low, self.top - s.ring)):
            raise AssertionError('a bookmark must describe the state as it stands')
        self.marks = [m for m in self.marks if m.place != mark.place] + [mark]
        if mark.place < s.learned:
            self.turn = (self.turn + 1) % s.learned

    def promise(self, text, ids):
        s = self.spec
        shared = min(common(text, ids), len(ids) - 1)
        if len(text) - shared <= s.reach:
            return shared
        grid = min(shared // s.every, s.grid) * s.every
        return max([grid] + [m.pos for m in self.marks if m.pos <= shared])


@dataclass(frozen=True)
class Item:
    size: int
    key: object = None
    stub: int = 0


def taken_out(steps, reach=REACH):
    out, live = [], []
    for t, step in enumerate(steps):
        fresh = {item.key for item in step if item.key is not None}
        back = 0
        for spot in reversed(live):
            back += spot[1]
            if back > reach:
                break
            if spot[2] in fresh:
                out.append(spot[0])
                spot[1:] = spot[3], None, 0
        live += [[(t, i), item.size, item.key, item.stub] for i, item in enumerate(step)]
    return sorted(out)


def unnumbered(block):
    lines = WRAPPER.sub('', block.strip('\n')).split('\n')
    hits = [NUMBERED.match(line) for line in lines]
    if 2 * sum(hit is not None for hit in hits) < len(lines):
        return None
    return '\n'.join(hit.group(1) if hit else line for hit, line in zip(hits, lines))


def copy_source_texts(prompt_text):
    blocks = (next(g for g in m.groups() if g is not None) for m in TOOL_OUTPUT.finditer(prompt_text))
    return [text for text in map(unnumbered, blocks) if text is not None]


def message_source_texts(messages):
    texts = []
    for message in messages:
        if message.get('role') == 'tool':
            parts = message.get('content') or ''
            parts = [parts] if isinstance(parts, str) else [p.get('text') or '' for p in parts if p.get('type') == 'text']
            texts += [text for text in map(unnumbered, parts) if text is not None]
    return texts


@functools.lru_cache(maxsize=64)
def source_ids(tok, text, forms=('plain',)):
    ids = []
    for form in forms:
        got = tok.encode(text if form == 'plain' else json.dumps(text, ensure_ascii=False)[1:-1])
        ids += ([-1] if ids else []) + list(getattr(got, 'ids', got))
    return tuple(ids)


def join_source(parts, cap=100_000):
    kept, seen, room = [], set(), cap
    for part in reversed(parts):
        part = tuple(part[:max(room, 0)])
        if part and part not in seen:
            seen.add(part)
            kept.append(part)
            room -= len(part) + 1
    ids = [i for part in reversed(kept) for i in (*part, -1)]
    return ids[:-1]


class CopyIndex:
    def __init__(self, ids=(), gram=4, base=None):
        self.gram, self.base = gram, base
        self.text = list(base.text) if base else []
        self.start = len(self.text)
        self.places = {}
        self.extend(ids)

    def extend(self, ids):
        at = len(self.text)
        self.text += ids
        for end in range(max(at + 1, self.gram), len(self.text) + 1):
            key = tuple(self.text[end - self.gram:end])
            if min(key) >= 0:
                self.places.setdefault(key, []).append(end)

    def cut(self, n):
        if n < self.start:
            raise ValueError('a branch cannot cut the text it shares')
        for end in range(len(self.text), max(n, self.gram - 1), -1):
            key = tuple(self.text[end - self.gram:end])
            if min(key) >= 0:
                self.places[key].pop()
                if not self.places[key]:
                    del self.places[key]
        del self.text[n:]

    def ends(self, key):
        yield from reversed(self.places.get(key, ()))
        if self.base:
            yield from self.base.ends(key)

    def follow(self, tail, cap, tries=32, longest=64):
        text, own, n = self.text, tail is self.text, len(tail)
        if n < self.gram or cap < 1:
            return Copied(0, ())
        size = len(text)
        goes_on = (e for e in self.ends(tuple(tail[-self.gram:])) if e < size and text[e] >= 0)
        matched = place = 0
        for end in itertools.islice(goes_on, tries):
            k = self.gram
            while k < min(longest, end, n) and text[end - 1 - k] == tail[n - 1 - k]:
                k += 1
            if k > matched:
                matched, place = k, end
        chain = []
        while matched and len(chain) < cap:
            at = place + len(chain)
            token = text[at] if at < size else chain[at - size] if own else -1
            if token < 0:
                break
            chain.append(token)
        return Copied(matched, tuple(chain))
