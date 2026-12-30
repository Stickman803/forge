from __future__ import annotations

import argparse
import collections
import contextvars
import datetime
import functools
import hashlib
import html
import itertools
import json
import marshal
import os
import queue
import re
import select
import shlex
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sched'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from picture_reader import KINDS, READERS, PictureError, picture_bytes
from prefix_cache import join_source, message_source_texts, source_ids
from scheduler import BRANCHES, lane_seed

CACHE_BYTES = 64 << 20
BODY_BYTES = 128 << 20
SEGMENT = 512
LOOK_S = 0.25
SILENCE_S = 10.0
LONGEST = 65536
MASK = (1 << 64) - 1
PATCH = '<|patch|>'
PICTURE = re.compile('\u2063picture-(\\d+)\u2063')
TEXT_PARTS = {'text', 'input_text', 'output_text'}
EFFORTS = {'off': 0, 'none': 0, 'minimal': 1, 'low': 2, 'medium': 3, 'high': 4, 'xhigh': 5, 'max': 6}


class Refused(Exception):
    seen = {}

    def __init__(self, message, status=400, kind='invalid_request_error', code=None):
        super().__init__(message)
        self.status, self.body = status, {'error': {'code': code or status, 'message': message, 'type': kind}}


class Generation(jinja2.ext.Extension):
    tags = {'generation'}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(('name:endgeneration',), drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method('_inside'), [], [], body).set_lineno(line)

    def _inside(self, caller):
        return caller()


_RENDER_DATE = contextvars.ContextVar('forge_render_date', default=None)


def _now_for_render():
    now = datetime.datetime.now()
    pinned = _RENDER_DATE.get()
    if pinned:
        try:
            d = datetime.date.fromisoformat(str(pinned)[:10])
            return now.replace(year=d.year, month=d.month, day=d.day)
        except ValueError:
            pass
    return now


class Template:
    PARTS, TOOL_PICTURES = TEXT_PARTS, True

    def __init__(self, folder):
        env = jinja2.sandbox.ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
        env.filters['tojson'] = lambda value, ensure_ascii=False, **how: json.dumps(value, ensure_ascii=ensure_ascii, **how)
        env.globals['raise_exception'] = self._raise
        env.globals['strftime_now'] = lambda form: _now_for_render().strftime(form)
        config = Path(folder, 'tokenizer_config.json')
        config = json.loads(config.read_text(encoding='utf-8')) if config.exists() else {}
        self.names = {}
        for key in ('bos_token', 'eos_token'):
            token = config.get(key)
            self.names[key] = (token.get('content') if isinstance(token, dict) else token) or ''
        self.text = Path(folder, 'chat_template.jinja').read_text(encoding='utf-8')
        self.body = env.from_string(re.sub(r"'reasoning strength:' not in \(.*?\| lower\)", 'true', self.text))
        self.efforts = [name for name in EFFORTS if self._takes(name)]

    @staticmethod
    def _raise(message):
        raise jinja2.exceptions.TemplateError(message)

    def _takes(self, effort):
        try:
            return bool(self.render([{'role': 'user', 'content': 'x'}], None, {'reasoning_effort': effort}))
        except jinja2.exceptions.TemplateError:
            return False

    def effort(self, asked):
        if asked in self.efforts or asked not in EFFORTS or not self.efforts:
            return asked
        return min(self.efforts, key=lambda name: (abs(EFFORTS[name] - EFFORTS[asked]), -EFFORTS[name]))

    @staticmethod
    def asked(body):
        return {}

    def render(self, messages, tools, options):
        tok = _RENDER_DATE.set(options.get('current_date'))
        try:
            return self.body.render({**self.names, **options, 'messages': messages, 'tools': tools or None, 'add_generation_prompt': True})
        finally:
            _RENDER_DATE.reset(tok)


def readable(messages, named=False):
    names, out = {}, []
    for message in messages:
        if calls := message.get('tool_calls'):
            calls = [{**call, 'function': {**call['function'], 'arguments': arguments(call['function'].get('arguments'))}} for call in calls]
            message = {**message, 'tool_calls': calls}
            names |= {call['id']: call['function'].get('name') for call in calls if call.get('id') is not None}
        out.append(Prompts._named(message, names) if named else message)
    return out


def arguments(given):
    if isinstance(given, str):
        try:
            given = json.loads(given) if given.strip() else {}
        except ValueError:
            pass
    return given if isinstance(given, dict) else {} if given is None else {'input': given}


class Tok:
    def __init__(self, folder):
        folder = Path(folder)
        if (folder / 'token_type.json').exists():
            self.t, self.ends = self._exported(folder)
        else:
            self.t, self.ends = Tokenizer.from_file(str(folder / 'tokenizer.json')), set()
        self.sampling = {}
        if (folder / 'generation_config.json').exists():
            self.sampling = json.loads((folder / 'generation_config.json').read_text(encoding='utf-8'))
            ends = self.sampling.get('eos_token_id')
            self.ends |= set(ends if isinstance(ends, list) else [ends]) - {None}

    @staticmethod
    def _exported(folder):
        vocab, kinds, about = (json.loads((folder / name).read_text(encoding='utf-8')) for name in ('vocab.json', 'token_type.json', 'tokenizer.json'))
        merges = [tuple(line.split(' ')) for line in (folder / 'merges.txt').read_text(encoding='utf-8').split('\n') if line]
        t = Tokenizer(models.BPE(vocab={k: i for k, i in vocab.items() if kinds[i] == 1}, merges=merges, ignore_merges=bool(about.get('ignore_merges'))))
        t.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(about['pre_pattern']), 'isolated'), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        t.decoder = decoders.ByteLevel()
        t.add_special_tokens([AddedToken(k, special=True, normalized=False) for k in sorted(vocab, key=vocab.get) if kinds[vocab[k]] in (3, 4)])
        return t, {i for key, i in about.get('special_ids', {}).items() if key.endswith('eos_token_id')}

    def encode(self, text):
        try:
            return self.t.encode(text, add_special_tokens=False).ids
        except (TypeError, UnicodeEncodeError):
            return self.encode(text.encode('utf-16', 'surrogatepass').decode('utf-16', 'replace'))

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)

    def id(self, text):
        return self.t.token_to_id(text)

    def cuts(self, text):
        added = self.t.get_added_tokens_decoder().values()
        found = [t.content for t in added if t.special and not (t.normalized or t.lstrip or t.single_word) and t.content in text]
        return [name for name in found if not any(name != t.content and name in t.content for t in added)]


class Kept:
    def __init__(self, cap):
        self.cap, self.size, self.items, self.lock = cap, 0, collections.OrderedDict(), threading.Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key][0]
        value, size = make()
        with self.lock:
            if key not in self.items:
                self.items[key] = value, size
                self.size += size
                while self.size > self.cap and len(self.items) > 1:
                    self.size -= self.items.popitem(last=False)[1][1]
        return value


@dataclass(frozen=True)
class Prompt:
    count: int
    line: str
    source: list
    opening: str | tuple
    pictures: tuple = ()
    mark: str = ''
    prefix: int = 0


class Prompts:
    HEAD = re.compile(
        r'\A(?:<\|startoftext\|>)?(?:<\|im_start\|>(?:system|developer)\n.*?<\|im_end\|>(?:\n(?=<\|))?)+'
        r'|\A(?:<\|begin_of_text\|>)?(?:<\|start\|>(?:system|developer)<\|message\|>.*?<\|eot\|>)+',
        re.DOTALL)

    def __init__(self, template, tok, forms=('plain',), cap=CACHE_BYTES):
        self.template, self.tok, self.forms, self.kept = template, tok, tuple(forms), Kept(cap)
        self.cut = re.compile('|'.join(map(re.escape, tok.cuts(template.text))) or r'(?!)')
        self.names_tools = 'message.get(\'tool_call_id\')' in template.text and 'message.get(\'name\')' in template.text

    def __call__(self, messages, tools, options, pictures=()):
        try:
            shown = readable(messages, self.names_tools)
            text = self.template.render(shown, tools, options)
        except Exception as error:
            raise Refused(f'the chat template refused this request: {error}') from error
        head = hit.end() if (hit := self.HEAD.match(text)) else 0
        parts, seen, prefix = [], [], 0
        for i, piece in enumerate(PICTURE.split(text) if pictures else [text]):
            if i % 2:
                found = pictures[int(piece)]
                ids = found.get('ids') or [*found['before'], *[self.tok.id(PATCH)] * found['rows'], *found['after']]
                parts.append((len(ids), ' '.join(map(str, ids))))
                seen.append((found['rows'], found['path']))
            elif piece or not i:
                at = 0
                for part in self.segments(piece):
                    got = self.kept.get(part, functools.partial(self._encoded, part))
                    parts.append(got)
                    at += len(part)
                    if not i and head and at == head:
                        prefix = sum(n for n, _ in parts)
        source = [ids for m in messages if m.get('role') == 'tool' for ids in self._source(m)]
        return Prompt(sum(n for n, _ in parts), ' '.join(line for _, line in parts if line), join_source(source), text[-64:], tuple(seen), '', prefix)

    def remember(self, prompt, ids, message):
        pass

    @staticmethod
    def _named(message, names):
        if message.get('role') != 'tool' or message.get('name'):
            return message
        key = message.get('tool_call_id')
        return {**message, 'name': names.get(key, key)}

    def segments(self, text):
        at = 0
        limit = hit.end() if (hit := self.HEAD.match(text)) else 0
        for hit in self.cut.finditer(text):
            if limit and at < limit == hit.start():
                yield text[at:limit]
                at = limit
            elif hit.start() - at >= SEGMENT:
                yield text[at:hit.start()]
                at = hit.start()
        if limit and at < limit < len(text):
            yield text[at:limit]
            at = limit
        yield text[at:]

    def _encoded(self, text):
        ids = self.tok.encode(text)
        line = ' '.join(map(str, ids))
        return (len(ids), line), sys.getsizeof(text) + len(line) + 300

    def _source(self, message):
        def make():
            found = [source_ids(self.tok, text, self.forms) for text in message_source_texts([message])]
            return found, 200 + sum(8 * len(ids) for ids in found) + sys.getsizeof(content)
        content = message.get('content')
        return self.kept.get(('source', content if isinstance(content, str) else marshal.dumps(content, 2)), make)


class ListedPrompts(Prompts):
    ANSWERS = 512

    def __init__(self, template, tok, forms=('plain',), cap=CACHE_BYTES):
        self.template, self.tok, self.forms, self.kept = template, tok, tuple(forms), Kept(cap)
        self.said, self.lock = collections.OrderedDict(), threading.Lock()

    def __call__(self, messages, tools, options, pictures=()):
        try:
            pieces, begun = self.template.pieces(messages, tools, options, PICTURE if pictures else None)
        except Exception as error:
            raise Refused(f'the chat template refused this request: {error}') from error
        parts, seen, mark = [], [], hashlib.sha1()

        def add(found, path=''):
            parts.append(found)
            mark.update(f'{found[1]} {path}\n'.encode())

        def put(piece):
            if isinstance(piece, int):
                add((1, str(piece)))
            elif isinstance(piece, str):
                if piece:
                    add(self.kept.get(piece, functools.partial(self._encoded, piece)))
            elif hasattr(piece, 'pieces'):
                if found := self._recall((mark.hexdigest(), piece.text, piece.calls), piece.thought):
                    add(found)
                else:
                    for inner in piece.pieces:
                        put(inner)
            else:
                found = pictures[piece.place]
                add((len(found['ids']), ' '.join(map(str, found['ids']))), found['path'])
                seen.append((found['rows'], found['path']))

        inst = self.template.id.get('[INST]')
        prefix = 0
        for piece in pieces:
            if not prefix and not seen and piece == inst:
                prefix = sum(n for n, _ in parts)
            put(piece)
        source = [ids for m in messages if m.get('role') == 'tool' for ids in self._source(m)]
        marked = '' if begun is None else mark.hexdigest()
        for i in begun or ():
            put(i)
        return Prompt(sum(n for n, _ in parts), ' '.join(line for _, line in parts), join_source(source), tuple(begun or ()), tuple(seen), marked, prefix)

    def _recall(self, key, thought):
        with self.lock:
            kept, found = self.said.get(key, (None, None))
            if found is None or thought and thought != kept:
                return None
            self.said.move_to_end(key)
            return found

    def remember(self, prompt, ids, message):
        if not prompt.mark or not ids or ids[-1] not in self.tok.ends:
            return
        ids = [*prompt.opening, *ids[:-1]]
        text, calls, thought = self.template.said(message)
        with self.lock:
            self.said[prompt.mark, text, calls] = thought, (len(ids), ' '.join(map(str, ids)))
            while len(self.said) > self.ANSWERS:
                self.said.popitem(last=False)


def opened(folder):
    if not Path(folder, 'tekken.json').exists():
        return Tok(folder), Template(folder), Prompts
    from mistral_chat import MistralTemplate, Tekken
    tok = Tekken(folder)
    return tok, MistralTemplate(tok), ListedPrompts


def kinds(schema):
    if not isinstance(schema, dict):
        return set()
    kind = schema.get('type') or []
    found = {kind} if isinstance(kind, str) else {name for name in kind if isinstance(name, str)} if isinstance(kind, list) else set()
    for parts in (schema.get('anyOf'), schema.get('oneOf')):
        for part in parts if isinstance(parts, list) else ():
            found |= kinds(part)
    if not found:
        found = {'string' if isinstance(value, str) else 'other' for value in schema.get('enum') or ()}
    return found


def typed(text, schema):
    of = kinds(schema)
    if 'string' in of:
        return text
    try:
        value = json.loads(text)
    except ValueError:
        return {'true': True, 'false': False}.get(text.strip().lower(), text) if 'boolean' in of else text
    return text if isinstance(value, str) and not of else value


def fits(text, schema):
    value = typed(text, schema)
    kind = {bool: 'boolean', int: 'integer', float: 'number', list: 'array', dict: 'object'}.get(type(value))
    return bool({kind, 'number' if kind == 'integer' else kind} & kinds(schema))


def strictly(text):
    def refuse(name):
        raise ValueError(f'{name} is not JSON')
    try:
        json.loads(text, parse_constant=refuse)
    except (ValueError, RecursionError):
        return False
    return True


class Reply:
    MARKS, AGAIN = {}, ''

    @classmethod
    def marks(cls, tok):
        found = {tok.id(text): name for text, name in cls.MARKS.items()}
        return {**{i: 'end' for i in tok.ends}, **{i: name for i, name in found.items() if i is not None}}

    def __init__(self, tok, marks, tools=None, opening='', stops=(), several=True):
        self.tok, self.known, self.stops, self.several = tok, marks, stops, several
        self.tools = {}
        for tool in tools or ():
            about = tool.get('function', tool)
            self.tools[about.get('name')] = (about.get('parameters') or {}).get('properties') or {}
        self.ids, self.shown, self.held, self.body = [], 0, '', []
        self.place, self.deltas, self.calls, self.why, self.idle = 'content', [], 0, None, False
        self.whole, self.stopped, self.told, self.fault = False, False, set(), None

    def feed(self, ids):
        self._take(ids)
        return self._taken()

    def _take(self, ids):
        run = []
        for i in ids:
            name = self.known.get(i)
            if name is None:
                run.append(i)
                continue
            self._read(run, True)
            run = []
            if self.why:
                break
            if name == 'end':
                self.close(True)
                self.whole = not self.why
                self.idle = self.whole and self.unanswered()
                self.why = 'error' if self.fault else 'tool_calls' if self.calls else 'stop'
                break
            self.mark(name)
            if self.why:
                break
        if not self.why:
            self._read(run, False)

    def finish(self):
        if not self.why:
            self._read([], True)
            self.close(False)
        if self.held:
            self._show('content', self.held)
            self.held = ''
        return self._taken(), self.why or 'length'

    def _taken(self):
        deltas, self.deltas = self.deltas, []
        return deltas

    def _read(self, run, whole):
        self.ids += run
        if not self.ids:
            return
        text = self.tok.decode(self.ids)
        ready = text if whole else text.rstrip('\ufffd')
        fresh = ready[self.shown:]
        if len(ready) == len(text):
            self.ids, self.shown = [], 0
        else:
            self.shown = max(self.shown, len(ready))
        if fresh:
            self._say(fresh)

    def _say(self, text):
        if self.place == 'reasoning':
            self._show('reasoning_content', text)
        elif self.place != 'content':
            self.body.append(text)
        elif not self.stops:
            self._show('content', text)
        else:
            text = self.held + text
            at = min((i for i in map(text.find, self.stops) if i >= 0), default=-1)
            keep = at if at >= 0 else max(0, len(text) - max(map(len, self.stops)) + 1)
            self.why, self.stopped = 'stop' if at >= 0 else None, at >= 0
            self._show('content', text[:keep])
            self.held = '' if at >= 0 else text[keep:]

    def _show(self, kind, text):
        if text.strip():
            self.told.add(kind)
        if text and self.deltas and kind in self.deltas[-1]:
            self.deltas[-1][kind] += text
        elif text:
            self.deltas.append({kind: text})

    def resolve(self, name):
        if name in self.tools:
            return name
        for alike in (str, lambda text: re.sub('[-_]', '', text).lower()):
            for said in ([name], name.split('.')):
                said = {alike(part) for part in said}
                offered = [tool for tool in self.tools if isinstance(tool, str) and alike(tool) in said]
                if len(offered) == 1:
                    return offered[0]
        return name

    def call(self, name, given):
        if not self.tools:
            return
        if self.calls and not self.several:
            self.why = 'tool_calls'
            return
        name = self.resolve(name)
        schema = self.tools.get(name, {})
        given = {key: typed(text, schema.get(key)) if isinstance(text, str) else text for key, text in given.items()}
        self.deltas.append({'tool_calls': [{
            'index': self.calls, 'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(given, ensure_ascii=False)}}]})
        self.calls += 1

    def mark(self, name):
        pass

    def close(self, whole):
        pass

    def unanswered(self):
        return False

    def resume(self):
        self.why, self.idle, self.whole = None, False, False


class ThinkingReply(Reply):
    def unanswered(self):
        return self.place == 'reasoning' and not self.calls and not self.held.strip() and 'content' not in self.told

    def resume(self):
        super().resume()
        self.place, self.body = 'content', []


class GlimmerReply(Reply):
    MARKS = {'<|start|>': 'start', '<|message|>': 'message', '<|eom|>': 'close', '<|eot|>': 'end'}
    AGAIN = '<|eom|><|start|>assistant'
    TAG = re.compile(
        r'<atem:invoke\s+name\s*=\s*"(?P<call>[^"]*)"\s*>|<atem:parameter\s+name\s*=\s*"(?P<field>[^"]*)"\s*>'
        r'|(?P<shut></atem:parameter\s*>)|(?P<done></atem:invoke\s*>)|(?P<all></atem:function_calls\s*>)')
    NEXT = re.compile(r'\s*(?:<atem:(?:parameter|invoke)\s|</atem:(?:invoke|function_calls)\s*>|\Z)')
    WRAP = re.compile(r'</?atem:function_calls\s*>')
    OPENS = '<atem:function_calls', '<atem:invoke'
    OPEN = re.compile('|'.join(OPENS))
    TAIL = re.compile(r'(?:\s*(?<!\w)assistant)?\s*(?<!\w)to=([^\s<]+)\s*\Z')
    HOLD = re.compile(
        r'(?:\s*(?<!\w)assistant)?\s*(?:(?<!\w)(?:to=[^\s<]*\s*|to?|' + '|'.join('assistant'[:n] for n in range(9, 0, -1)) + r'))?\Z')
    REACH = 256

    def __init__(self, *given, **more):
        super().__init__(*given, **more)
        self.place, self.to, self.tail, self.kept = 'header', '', '', []
        self.spoke, self.gaps, self.answered = set(), set(), False

    def mark(self, name):
        if name == 'close':
            self.close(True)
        elif name == 'start':
            self.close(True)
            self.place = 'header'
        elif name == 'message' and self.place in ('header', 'between'):
            to = re.search(r'to=(\S+)', ''.join(self.body))
            self._open(to[1] if to else 'user')
        elif name == 'message' and (to := self._cut()):
            self.close(True)
            self._open(to)

    def _open(self, to):
        self.to, self.body = to, []
        self.place = {'self': 'reasoning', 'user': 'content', 'commentary': 'content'}.get(to, 'call')
        self.gaps |= self.spoke & {self.place}

    def _cut(self):
        text = ''.join(self.body if self.place == 'call' else self.kept or [self.tail])
        near = max(0, len(text) - self.REACH)
        found = self.TAIL.search(text[near:])
        if not found:
            return None
        text = text[:near + found.start()]
        if self.place == 'call':
            self.body = [text]
        elif self.kept:
            self.kept = [text]
        else:
            self.tail = text
        return found[1]

    def _say(self, text):
        if self.place not in ('content', 'reasoning'):
            self.body.append(text)
            return
        if self.kept:
            self.kept.append(text)
            return
        text, self.tail = self.tail + text, ''
        calls = self.place == 'content' and self.tools
        for hit in self.OPEN.finditer(text) if calls else ():
            if not self._quoted(text[:hit.start()]):
                self._tell(text[:hit.start()])
                self.kept = [text[hit.start():]]
                return
        at = text.rfind('<')
        if not calls or at < 0 or not any(tag.startswith(text[at:]) for tag in self.OPENS):
            near = max(0, len(text) - self.REACH)
            at = near + self.HOLD.search(text[near:]).start()
        self._tell(text[:at])
        self.tail = text[at:]

    def _quoted(self, before):
        said = ''.join(self.body) + before
        return said.endswith('`') or said.count('```') % 2 == 1

    def _tell(self, text):
        if not text or self.why:
            return
        self.body.append(text)
        self.spoke.add(self.place)
        self.answered = self.answered or self.to == 'user' and bool(text.strip())
        if self.place in self.gaps:
            self.gaps.discard(self.place)
            text = '\n\n' + text
        super()._say(text)

    def close(self, whole):
        if self.place == 'call' and whole:
            for name, given in self._asked(''.join(self.body)):
                self.call(name, given)
        elif self.place in ('content', 'reasoning'):
            text, calls = ''.join(self.kept) or self.tail, []
            if self.kept and whole:
                text, calls = self._lifted(text)
            self.kept, self.tail = [], ''
            self._tell(text)
            for name, given in () if self.why else calls:
                self.call(name, given)
        self.place, self.body = 'between', []

    def _asked(self, body):
        inner = self.WRAP.sub('', body).strip()
        given = self._object(body)
        given = self._object(inner) if given is None else given
        if given is not None or not inner:
            return [(self.to, given or {})]
        return [(name, given) for _, _, name, given, _ in self._calls(body)] or [(self.to, {'input': body})]

    def _lifted(self, text):
        rest, at, calls = [], 0, []
        for start, end, name, given, whole in self._calls(text):
            if whole and self.resolve(name) in self.tools:
                rest.append(text[at:start])
                calls.append((name, given))
                at = end
        return (self.WRAP.sub('', ''.join([*rest, text[at:]])).strip(), calls) if calls else (text, calls)

    @staticmethod
    def _object(text):
        try:
            value = json.loads(text) if text.lstrip().startswith('{') else None
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    def _calls(self, body):
        tags, found, i = [*self.TAG.finditer(body)], [], 0
        while i < len(tags):
            tag, i = tags[i], i + 1
            if tag['call'] is None:
                continue
            name, given, whole, end = html.unescape(tag['call']) or self.to, {}, True, tag.end()
            inner = body[end:tags[i].start() if i < len(tags) else len(body)]
            while i < len(tags) and (tags[i]['field'] is not None or tags[i]['shut']):
                field, i = tags[i], i + 1
                end = field.end()
                if field['field'] is not None:
                    key = html.unescape(field['field'])
                    end, i, closed = self._value(body, tags, i, name, {key, *given})
                    value = body[field.end():end]
                    given[key], whole = value if closed else value.removesuffix('\n'), whole and closed
            if i < len(tags) and tags[i]['done']:
                end, i = tags[i].end(), i + 1
            else:
                whole = False
            found.append((tag.start(), end, name, given or self._object(inner) or {}, whole))
        return found

    def _value(self, body, tags, i, name, given):
        depth = 1
        for j in range(i, len(tags)):
            if tags[j]['field'] is not None:
                depth += 1
            elif tags[j]['shut'] and depth > 1:
                depth -= 1
            elif tags[j]['shut'] and self.NEXT.match(body, tags[j].end()):
                return tags[j].start(), j + 1, True
        edge, schema = None, self.tools.get(self.resolve(name))
        for j in range(i, len(tags)):
            tag = tags[j]
            if tag['shut'] and self.NEXT.match(body, tag.end()):
                return tag.start(), j + 1, True
            if tag['field'] is not None:
                key = html.unescape(tag['field'])
                ends = key not in given and (not schema or key in schema)
            else:
                ends = tag['call'] is not None and self._offered(tag, tags[j + 1:j + 2])
            if edge is None and (ends or tag['done'] or tag['all']):
                edge = j
            if ends:
                break
        return (len(body), len(tags), False) if edge is None else (tags[edge].start(), edge, False)

    def _offered(self, tag, after):
        name = self.resolve(html.unescape(tag['call']))
        if name not in self.tools or any(next['shut'] for next in after):
            return False
        schema = self.tools[name]
        return not schema or all(next['field'] is None or html.unescape(next['field']) in schema for next in after)

    def unanswered(self):
        return not self.calls and not self.answered and self.to in ('self', 'commentary')

    def resume(self):
        super().resume()
        self.place, self.body = 'header', []


class TagReply(ThinkingReply):
    AGAIN = '</think>'
    MARKS = {'<think>': 'think', '</think>': 'thought', '<tool_call>': 'call', '</tool_call>': 'called', '<|im_end|>': 'end', '<|endoftext|>': 'end'}
    CALL = re.compile(r'<function=([^>\n]+)>(.*)', re.DOTALL)
    OPEN = re.compile(r'<parameter=([^>\n]+)>\n?')
    TAG = re.compile(r'(?<=\n)<parameter=[^>\n]+>(?=\n)|(</parameter>)')
    NEXT = re.compile(r'\s*(?:<parameter=|</function>|\Z)')
    OVER = re.compile(r'\s*(?:</function>|\Z)')
    INSIDE = re.compile(r'\n<parameter=([^>\n]+)>(?=\n)')

    def __init__(self, *given, opening='', **more):
        super().__init__(*given, opening=opening, **more)
        self.place = 'reasoning' if opening.rstrip().endswith('<think>') else 'content'

    def mark(self, name):
        if self.place == 'call':
            self.close(True)
        elif name == 'called':
            return
        self.place = {'think': 'reasoning', 'thought': 'content', 'call': 'call', 'called': 'content'}[name]
        self.body = []

    def close(self, whole):
        body = ''.join(self.body).strip()
        if self.place != 'call' or not whole or not body:
            return
        if xml := self.CALL.match(body):
            name, given = xml[1].strip(), self._fields(xml[1].strip(), xml[2])
            if given is None:
                self._show('content', body)
            else:
                self.call(name, given)
            return
        try:
            said = json.loads(body, strict=False)
            self.call(said['name'], arguments(said.get('arguments')))
        except (ValueError, KeyError, TypeError, AttributeError):
            self._show('content', body)

    def _fields(self, name, body):
        given, at = {}, 0
        while not self.OVER.match(body, at) and (begun := self.OPEN.search(body, at)):
            shut = self._shut(body, begun.end())
            end = shut.start() if shut else body.rfind('</function>', begun.end())
            key, value = begun[1].strip(), body[begun.end():end if end >= 0 else len(body)].removesuffix('\n')
            if given.setdefault(key, value) != value:
                return None
            at = shut.end() if shut else len(body)
        offered = self.tools.get(self.resolve(name), {})
        for key, value in [*given.items()]:
            given |= self._parted(key, value, {k: schema for k, schema in offered.items() if k == key or k not in given})
        return given

    def _shut(self, body, at):
        depth, first, loose = 1, None, None
        for tag in self.TAG.finditer(body, at):
            if not tag[1]:
                depth += 1
                continue
            last, lined = self.NEXT.match(body, tag.end()), body[tag.start() - 1] == '\n'
            if last and depth == 1:
                return tag
            first = first or last and tag
            loose = loose or lined and depth == 1 and tag
            depth -= lined and depth > 1
        return first or loose

    def _parted(self, key, value, offered):
        first, *rest = [value] if '</parameter>' in value else self.INSIDE.split(value)
        out = {key: first}
        for name, text in zip(rest[::2], rest[1::2]):
            said, told = text.removeprefix('\n'), name.strip()
            if told in offered and told not in out and (fits(said, offered[told]) or fits(out[key], offered.get(key))):
                key = told
                out[key] = said
            else:
                out[key] += f'\n<parameter={name}>{text}'
        return out


class JsonStream:
    ESCAPES, HEX = set('"\\/bfnrt'), set('0123456789abcdefABCDEF')

    def __init__(self):
        self.said, self.plain, self.shut, self.held, self.scalar = [], [], [], '', ''
        self.quoted = self.done = self.broken = False

    def feed(self, text):
        if self.done or self.broken:
            return ''
        if not self.said:
            self.plain.append(text)
            text = ''.join(self.plain).lstrip()
            if not text.startswith('{'):
                return ''
        out = []
        for ch in text:
            self._quote(ch, out) if self.quoted else self._outside(ch, out)
            if self.done or self.broken:
                break
        self.said += out
        self.broken = self.broken or self.done and not strictly(''.join(self.said))
        return ''.join(out)

    def _quote(self, ch, out):
        if self.held:
            held, self.held = self.held + ch, ''
            if held[1] in self.ESCAPES:
                out.append(held)
                return
            if held[1] == 'u' and (len(held) == 2 or ch in self.HEX):
                if len(held) == 6:
                    out.append(held)
                else:
                    self.held = held
                return
            out.append('\\' + held[:-1])
        if ch == '\\':
            self.held = ch
            return
        self.quoted = ch != '"'
        out.append(json.dumps(ch)[1:-1] if ch < ' ' else ch)

    def _settle(self, out):
        if self.scalar and strictly(self.scalar):
            out.append(self.held + self.scalar)
            self.held = self.scalar = ''
        self.broken = bool(self.scalar)

    def _outside(self, ch, out):
        if ch not in '{}[],:"' and not ch.isspace():
            self.scalar += ch
            return
        self._settle(out)
        if self.broken:
            return
        if ch in '}]':
            self.held = ''
            if ch not in self.shut:
                return
            while (last := self.shut.pop()) != ch:
                out.append(last)
            out.append(ch)
            self.done = not self.shut
        elif ch == ',' or self.held and ch.isspace():
            self.held += '' if ch == ',' and self.held else ch
        else:
            out.append(self.held + ch)
            self.held = ''
            self.quoted = ch == '"'
            if ch in '{[':
                self.shut.append('}' if ch == '{' else ']')

    def end(self):
        if self.done:
            return ''
        if not self.said:
            text = ''.join(self.plain)
            given = json.dumps(arguments(text), ensure_ascii=False)
            return given if strictly(given) else json.dumps({'input': text}, ensure_ascii=False)
        out = []
        self._settle(out)
        rest, shut = ''.join(out), ''.join(reversed(self.shut))
        said = ''.join(self.said) + rest
        for tail in () if self.broken else ('"' + shut, '":null' + shut) if self.quoted else (shut, ':null' + shut, 'null' + shut):
            if strictly(said + tail):
                return rest + tail
        self.broken = True
        return ''


class MistralReply(ThinkingReply):
    AGAIN = '[/THINK]'
    MARKS = {
        '[THINK]': 'think', '[/THINK]': 'thought', '[TOOL_CALLS]': 'call', '[CALL_ID]': 'id', '[ARGS]': 'given',
        **dict.fromkeys((
            '<s>', '</s>', '[INST]', '[/INST]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]', '[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]',
            '[AVAILABLE_TOOLS]', '[MODEL_SETTINGS]'), 'end')}

    def __init__(self, *given, opening='', **more):
        super().__init__(*given, opening=opening, **more)
        self.gaps, self.json = {}, None
        self._take(opening if isinstance(opening, tuple) else ())

    def mark(self, name):
        if name == 'given':
            if self.place in ('name', 'id'):
                self._open()
        elif name == 'id':
            self.place = 'id' if self.place == 'name' else self.place
        elif name == 'thought':
            if self.place == 'reasoning':
                self._thought()
                self.place = 'content'
        else:
            self.close(True)
            if self.why:
                return
            if name == 'think':
                self.place = 'reasoning'
            elif not self.tools or self.calls and not self.several:
                self.why = 'tool_calls' if self.calls else 'stop'
            else:
                self._thought()
                self.place, self.body = 'name', []
                self._show('content', self.held)
                self.held = ''
                self.gaps.pop('content', None)

    def _thought(self):
        if self.place == 'reasoning' and 'reasoning_content' in self.gaps:
            self.gaps['reasoning_content'] = '\n\n'

    def _say(self, text):
        if self.place == 'name':
            name, brace, given = text.partition('{')
            self.body.append(name)
            if brace:
                self._open()
                self._say(brace + given)
        elif self.place == 'given':
            self._give(self.json.feed(text))
        elif self.place != 'id' and not self.why:
            super()._say(text)

    def _show(self, kind, text):
        text = self.gaps[kind] + text if kind in self.gaps else text.lstrip()
        if said := text if self.stopped else text.rstrip():
            super()._show(kind, said)
        if text:
            self.gaps[kind] = text[len(said):]

    def _open(self):
        name = self.resolve(''.join(self.body).strip())
        if not name or name not in self.tools:
            self.place, self.why = 'content', 'tool_calls' if self.calls else 'stop'
            return
        self.deltas.append({'tool_calls': [{
            'index': self.calls, 'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function', 'function': {'name': name, 'arguments': ''}}]})
        self.place, self.json = 'given', JsonStream()
        self.calls += 1

    def _give(self, text):
        if self.json.broken:
            self.why, self.fault = 'error', 'the model wrote a tool call whose arguments are not JSON; try again'
        if not text:
            return
        last = self.deltas[-1].get('tool_calls') if self.deltas else None
        if last and last[0]['index'] == self.calls - 1:
            last[0]['function']['arguments'] += text
        else:
            self.deltas.append({'tool_calls': [{'index': self.calls - 1, 'function': {'arguments': text}}]})

    def close(self, whole):
        if self.place in ('name', 'id') and whole and ''.join(self.body).strip():
            self._open()
        if self.place == 'given':
            self._give(self.json.end() if whole else self.json.scalar and self.json.held + self.json.scalar)
        if self.place != 'reasoning':
            self.place = 'content'


def dialect(template):
    if '<|start|>assistant to=' in template:
        return GlimmerReply
    if '[TOOL_CALLS]' in template:
        return MistralReply
    return TagReply if '<think>' in template or '<tool_call>' in template else Reply


@dataclass(frozen=True)
class Job:
    prompt: Prompt
    max_new: int
    temperature: float
    top_p: float
    top_k: int
    seed: int
    branches: int = 1
    background: bool = False
    chat: str | None = None
    min_p: float = 0.0


def ending(line):
    text = line.decode('utf-8', 'replace')
    try:
        said = json.loads(text)
        if isinstance(said, dict):
            return said
    except ValueError:
        pass
    kind = re.search(r'"error"\s*:\s*"(\w+)', text)
    if not kind:
        return {}
    message = re.search(r'"message"\s*:\s*"(.*?)(?:"\s*\}?)?\s*\Z', text, re.DOTALL)
    return {'error': kind[1], 'message': message[1] if message else ''}


def stop_asked():
    path = os.environ.get('FORGE_STOP_FILE')
    return bool(path and os.path.exists(path))


class Engine:
    AGAIN, WINDOW_S, END_S, ROOM_S = 3, 600.0, 40.0, 60.0

    def __init__(self, command, stops=(), log=None):
        self.command, self.stops, self.log = command, sorted(stops), log
        self.lock, self.writing = threading.Lock(), threading.Lock()
        self.info, self.progress, self.open, self.starts = {}, {}, {}, []
        self.ids, self.restarts, self.closing, self.code = itertools.count(1), 0, False, None
        self.up, self.over = threading.Event(), threading.Event()
        self.rooms, self.asking, self.asks, self.given = queue.SimpleQueue(), threading.Lock(), itertools.count(1), {'V': False, 'H': False}
        self._start()
        threading.Thread(target=self._watch, daemon=True).start()

    def _start(self):
        self.state = 'loading' if not self.info else 'restarting'
        out = open(self.log, 'ab') if self.log else subprocess.DEVNULL
        try:
            self.child = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=out, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        finally:
            if self.log:
                out.close()
        threading.Thread(target=self._read, args=(self.child,), daemon=True).start()

    def _read(self, child):
        for raw in child.stdout:
            if not raw.endswith(b'\n'):
                break
            line = raw.rstrip(b'\r\n')
            if not line:
                continue
            kind, _, rest = line.partition(b' ')
            what, _, tag = kind.partition(b'@')
            try:
                if what in (b'T', b'E') and tag:
                    number, _, branch = tag.partition(b'.')
                    with self.lock:
                        lines, names = self.open.get(int(number), (None, None))
                    if lines and int(branch or 0) in names:
                        here = names[int(branch or 0)]
                        lines.put((here, [int(i) for i in rest.split()], None) if what == b'T' else (here, [], ending(rest)))
                elif kind == b'P':
                    self.progress = json.loads(rest)
                elif kind == b'V':
                    self.rooms.put(json.loads(rest))
                elif kind == b'R':
                    self.info = json.loads(rest)
                    if again := ''.join(f'{what} 1 0\n' for what, on in self.given.items() if on):
                        child.stdin.write(again.encode())
                        child.stdin.flush()
                    self.state = 'ready'
                    self.up.set()
            except (ValueError, KeyError, OSError):
                continue
        self._gone(child.wait())

    def _gone(self, code):
        with self.lock:
            self.up.clear()
            now, self.progress = time.monotonic(), {}
            self.starts = [t for t in self.starts if now - t < self.WINDOW_S]
            if code == 0 or self.closing or stop_asked():
                self.state, self.code = 'stopped', 0
            elif self.state != 'ready' or len(self.starts) >= self.AGAIN:
                self.state, self.code = 'dead', code if code in (2, 6) else 3
            else:
                self.starts.append(now)
                self.restarts += 1
                try:
                    self._start()
                except OSError:
                    self.state, self.code = 'dead', 3
            lost, self.open = self.open, {}
        for lines in {id(lines): lines for lines, _ in lost.values()}.values():
            lines.put(None)
        if self.code is not None:
            self.over.set()

    def _watch(self):
        while not self.over.wait(LOOK_S):
            if stop_asked():
                self.stop()

    def stop(self):
        with self.lock:
            self.closing, child = True, self.child
        def _close_stdin():
            try:
                child.stdin.write(b'Q\n')
                child.stdin.flush()
            except (OSError, ValueError):
                pass
            try:
                child.stdin.close()
            except (OSError, ValueError):
                pass
        threading.Thread(target=_close_stdin, daemon=True).start()
        try:
            child.wait(self.END_S)
        except subprocess.TimeoutExpired:
            child.kill()

    def room(self, what, on):
        with self.asking:
            number, until, answer = next(self.asks), time.monotonic() + self.ROOM_S, {}
            self.given[what] = on
            if self.say(f'{what} {int(on)} {number}\n'):
                while answer.get('n') != number and (left := until - time.monotonic()) > 0:
                    try:
                        answer = self.rooms.get(timeout=left)
                    except queue.Empty:
                        break
            if not on or answer.get('n') == number and (answer.get('held') if what == 'H' else not answer.get('stages')):
                return
            self.given[what] = False
            self.say(f'{what} 0 0\n')
        raise PictureError('the engine made no room for the picture reader; try again')

    def spare(self, what, on):
        if what == 'V':
            self.room(what, on)

    def say(self, lines, entries=None):
        with self.lock:
            if self.state != 'ready':
                return False
            self.open.update(entries or {})
            pipe = self.child.stdin
        with self.writing:
            try:
                pipe.write(lines.encode())
                pipe.flush()
            except (OSError, ValueError):
                if entries:
                    with self.lock:
                        for number in entries:
                            self.open.pop(number, None)
                return False
        return True


class Run:
    def __init__(self, engine, job):
        self.engine, self.job, self.lines = engine, job, queue.SimpleQueue()
        self.got = [[] for _ in range(job.branches)]
        self.left, self.due, self.names, self.numbers = set(range(job.branches)), set(range(job.branches)), {}, set()

    def __iter__(self):
        while self.left:
            if self.due and not self._send():
                yield None
                continue
            try:
                event = self.lines.get(timeout=LOOK_S)
            except queue.Empty:
                yield None
                continue
            if event is None:
                with self.engine.lock:
                    self.due = {k for k in self.left if self.names.get(k, (None, None))[0] not in self.engine.open}
                continue
            branch, ids, ended = event
            if branch not in self.left:
                continue
            self.got[branch] += ids
            if ended is not None:
                self.left.discard(branch)
            yield event

    def again(self, branch, ids):
        got = self.got[branch]
        if not got or got[-1] not in self.engine.stops or 0 < self.job.max_new <= len(got) + len(ids):
            return False
        got[-1:] = ids
        self.left.add(branch)
        self.due.add(branch)
        return True

    def _send(self):
        engine, job = self.engine, self.job
        if engine.state in ('dead', 'stopped'):
            stopped = engine.state == 'stopped'
            raise Refused('the engine was asked to stop' if stopped else 'the engine failed and did not come back', 503 if stopped else 500, 'server_error')
        if not engine.up.wait(LOOK_S):
            return False
        due = sorted(self.due & self.left)
        together = len(due) == job.branches > 1 and engine.info.get('options') and not any(self.got)
        lines, entries, names = [], {}, {}
        for group in [due] if together else [[k] for k in due]:
            got = self.got[group[0]]
            if got and (len(got) >= job.max_new > 0 or got[-1] in engine.stops):
                self.lines.put((group[0], [], {}))
                continue
            number = next(engine.ids)
            entries[number] = self.lines, dict(enumerate(group))
            names |= {k: (number, b if together else None) for b, k in enumerate(group)}
            part = replace(job, branches=len(group), max_new=job.max_new and job.max_new - len(got), seed=job.seed if together else lane_seed(job.seed, group[0]))
            lines += self._lines(number, part, got)
        if entries and not engine.say('\n'.join(lines) + '\n', entries):
            return False
        self.names |= names
        self.numbers |= set(entries)
        self.due.clear()
        return True

    def _lines(self, number, job, got):
        options = self.engine.info.get('options')
        if options:
            lead = {'opening': job.prompt.prefix} if job.prompt.prefix else {}
            more = {'min_p': job.min_p} if job.min_p else {}
            yield f'O@{number} ' + json.dumps({'branches': job.branches, 'stops': self.engine.stops, 'background': job.background, **lead, 'chat': job.chat, **more})
        source = job.prompt.source if options else [i for i in job.prompt.source if i >= 0]
        if source:
            yield f'S@{number} {len(source)} ' + ' '.join(map(str, source))
        for rows, path in job.prompt.pictures:
            yield f'M@{number} {rows} {path}'
        ids = ' '.join([job.prompt.line, *map(str, got)])
        yield f'G@{number} {job.max_new} {job.temperature:.6g} {job.top_p:.6g} {job.top_k} {job.seed} {job.prompt.count + len(got)} {ids}'

    def drop(self, branch):
        self.left.discard(branch)
        self.due.discard(branch)
        number, part = self.names.get(branch, (None, None))
        if number:
            self.engine.say(f'X@{number}\n' if part is None else f'X@{number}.{part}\n')

    def close(self):
        for branch in list(self.left):
            self.drop(branch)
        with self.engine.lock:
            for number in self.numbers:
                self.engine.open.pop(number, None)

    def where(self):
        mine = {number for number, _ in self.names.values()}
        for at in self.engine.progress.get('requests', ()):
            if at.get('id') in mine:
                return f"{at.get('phase')} {at.get('read')}/{at.get('prompt')}"
        return self.engine.state


@dataclass(frozen=True)
class Ask:
    job: Job
    answers: int
    tools: list | None
    stops: tuple
    stream: bool
    usage: bool
    model: str
    several: bool = True


class Front:
    AGAIN = 2
    DATES_CAP = 512

    def __init__(self, folder, command, name='forge', log=None, effort=None, sampling=None):
        self.name, self.effort, self.log = name, effort, Path(log) if log else None
        if self.log:
            self.log.mkdir(parents=True, exist_ok=True)
        self.engine = Engine(command, log=self.log and self.log / 'engine.log')
        try:
            self._open(folder, sampling)
        except BaseException:
            self.engine.stop()
            raise
        self.prompts, self.pictures = None, None
        self.dates = collections.OrderedDict()
        self.lock, self.running, self.totals, self.last = threading.Lock(), 0, collections.Counter(), {}

    @staticmethod
    def _opening_key(messages):
        first_user = next((m for m in messages if m.get('role') == 'user'), None)
        if not first_user:
            return ''
        lead = messages[0] if messages and messages[0].get('role') in ('system', 'developer') else None
        raw = json.dumps([lead and lead.get('role'), lead and lead.get('content'), first_user.get('content')], ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha1(raw.encode('utf-8', 'surrogatepass')).hexdigest()

    def _pin_date(self, messages, chat, options, today=None):
        today = today or datetime.date.today().isoformat()
        explicit = options.get('current_date')
        ckey = ('chat', str(chat)) if chat else None
        opening = self._opening_key(messages) if messages else ''
        okey = ('open', opening) if opening else None
        continuing = any(m.get('role') in ('assistant', 'tool') for m in messages)
        chosen = str(explicit) if explicit else None
        if chosen is None and ckey and ckey in self.dates:
            chosen = self.dates[ckey]
        if chosen is None and continuing and okey and okey in self.dates:
            chosen = self.dates[okey]
        if chosen is None:
            chosen = today
        for k in (ckey, okey):
            if k:
                self.dates[k] = chosen
                self.dates.move_to_end(k)
        while len(self.dates) > self.DATES_CAP:
            self.dates.popitem(last=False)
        options.setdefault('current_date', chosen)
        return chosen

    def _open(self, folder, sampling):
        self.tok, self.template, self.reads = opened(folder)
        self.sampling = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 64, 'min_p': 0.0, **{k: v for k, v in {**self.tok.sampling, **(sampling or {})}.items() if v is not None}}
        self.dialect = dialect(self.template.text)
        self.marks = self.dialect.marks(self.tok)
        again = self.tok.id(self.dialect.AGAIN)
        self.onward = self.tok.encode(self.dialect.AGAIN) if again is None else [again]
        self.engine.stops = sorted(i for i, name in self.marks.items() if name == 'end')

    def ask(self, body, headers, seen):
        info = self.engine.info
        if self.engine.state == 'loading':
            raise Refused('Loading model', 503, 'unavailable_error')
        messages = body.get('messages')
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and isinstance(m.get('role'), str) for m in messages):
            raise Refused('messages must be a list of messages, each with a role')
        parts = [part for m in messages if isinstance(m.get('content'), list) for part in m['content']]
        seen['pictures'] = sum(isinstance(part, dict) and part.get('type') in KINDS for part in parts)
        sees = self.pictures is not None and info.get('pictures')
        known = self.template.PARTS | (KINDS if sees else set())
        if any(not isinstance(part, dict) or part.get('type') not in known for part in parts):
            raise Refused('this model reads text and pictures only' if sees else 'this model reads text only')
        if body.get('logprobs'):
            raise Refused('this server does not return logprobs')
        answers = self._number(body, 'n', 1, 1, BRANCHES, int)
        temperature = self._number(body, 'temperature', self.sampling['temperature'], 0, 5)
        options = {k: v for k, v in (body.get('chat_template_kwargs') or {}).items() if k not in ('messages', 'tools', 'add_generation_prompt')}
        effort = 'off' if options.get('enable_thinking') is False else body.get('reasoning_effort') or options.get('reasoning_effort') or self.effort
        if effort:
            options['reasoning_effort'] = seen['effort'] = self.template.effort(effort)
            if 'enable_thinking' not in options and 'enable_thinking' in self.template.text and 'reasoning_effort' not in self.template.text:
                options['enable_thinking'] = effort not in ('off', 'none')
        if isinstance(body.get('response_format'), dict):
            options['response_format'] = body['response_format']
        options |= self.template.asked(body)
        tools = (body.get('tools') or None) if body.get('tool_choice') != 'none' else None
        for tool in tools or ():
            about = tool.get('function', tool)
            if not isinstance(about.get('name'), str) or not isinstance((about.get('parameters') or {}).get('properties') or {}, dict):
                raise Refused('each tool must be a function with a name and an object of fields')
        chat = body.get('prompt_cache_key') or headers.get('x-session-affinity') or headers.get('x-session-id')
        with self.lock:
            if self.prompts is None:
                self.prompts = self.reads(self.template, self.tok, info.get('forms') or ('plain',))
            self._pin_date(messages, chat, options)
        messages, pictures = self._look(messages, seen) if sees else (messages, ())
        prompt = self.prompts(messages, tools, options, pictures)
        room = info.get('ctx', 1 << 30) - prompt.count - info.get('rows', 48)
        if room < 1:
            raise Refused(f"request ({prompt.count} tokens) exceeds the available context size ({info['ctx']} tokens), try increasing it", code='context_length_exceeded')
        most = self._number(body, 'max_completion_tokens', None, -1, 1 << 40, int) or self._number(body, 'max_tokens', None, -1, 1 << 40, int)
        branches = answers if temperature else 1
        most = min(most, room) if most and most > 0 else min(LONGEST, room) if branches == 1 else 0
        stops = body.get('stop') or ()
        seed = self._number(body, 'seed', None, -MASK, MASK, int)
        job = Job(
            prompt, most, temperature, self._number(body, 'top_p', self.sampling['top_p'], 0, 1), self._number(body, 'top_k', self.sampling['top_k'], -1, 1 << 30, int),
            int.from_bytes(os.urandom(4)) >> 1 if seed is None else seed & MASK, branches, body.get('service_tier') == 'flex', chat and str(chat),
            self._number(body, 'min_p', self.sampling['min_p'], 0, 1) if temperature else 0.0)
        return Ask(
            job, answers, tools, tuple(s for s in ([stops] if isinstance(stops, str) else stops) if isinstance(s, str) and s), bool(body.get('stream')),
            bool((body.get('stream_options') or {}).get('include_usage')), str(body.get('model') or self.name),
            body.get('parallel_tool_calls') is not False)

    @staticmethod
    def _with_their_tools(messages):
        out = []
        for message in messages:
            content = message.get('content')
            after = out and out[-1].get('role') == 'tool' and message.get('role') == 'user' and isinstance(content, list)
            pictures = [part for part in content if part.get('type') in KINDS] if after else []
            said = ''.join(part.get('text') or '' for part in content if part.get('type') not in KINDS).strip() if pictures else ''
            if pictures and said in ('', 'Attached media from tool result:'):
                was = out[-1].get('content')
                out[-1] = {**out[-1], 'content': [*(was if isinstance(was, list) else [{'type': 'text', 'text': was or ''}]), *pictures]}
            else:
                out.append(message)
        return out

    def _look(self, messages, seen):
        shown, pictures = [], []
        see = getattr(self.pictures, 'see', None) or (lambda part: self.pictures(picture_bytes(part)))
        for message in self._with_their_tools(messages) if self.template.TOOL_PICTURES else messages:
            if isinstance(message.get('content'), list):
                content = []
                for part in message['content']:
                    if part.get('type') in KINDS:
                        content.append({'type': 'text', 'text': f'\u2063picture-{len(pictures)}\u2063'})
                        began = time.perf_counter()
                        try:
                            pictures.append(see(part))
                            seen['picture_rows'] += pictures[-1]['rows']
                        except PictureError as error:
                            raise Refused(f'picture: {error}') from error
                        except OSError as error:
                            raise Refused(f'the picture reader failed ({type(error).__name__}: {error})', 500, 'server_error') from error
                        finally:
                            seen['eyes_ms'] = round(seen['eyes_ms'] + (time.perf_counter() - began) * 1e3, 1)
                    else:
                        content.append({**part, 'text': PICTURE.sub('', part.get('text') or '')})
                message = {**message, 'content': content}
            elif isinstance(message.get('content'), str):
                message = {**message, 'content': PICTURE.sub('', message['content'])}
            shown.append(message)
        return shown, pictures

    @staticmethod
    def _number(body, name, other, low, high, kind=float):
        value = body.get(name)
        if value is None:
            return other
        try:
            value = kind(value)
        except (TypeError, ValueError, OverflowError):
            raise Refused(f'{name} must be a number') from None
        if not low <= value <= high:
            raise Refused(f'{name} must be between {low} and {high}')
        return value

    def chat(self, web, body):
        began, run = time.perf_counter(), None
        seen = {'effort': None, 'pictures': 0, 'picture_rows': 0, 'eyes_ms': 0.0, 'continued': 0}
        try:
            try:
                ask = self.ask(body, web.headers, seen)
            except (AttributeError, LookupError, TypeError, ValueError) as error:
                raise Refused(f'the request could not be read ({type(error).__name__}: {error})') from error
            seen['prompt_n'] = ask.job.prompt.count
            run = Run(self.engine, ask.job)
            with self.lock:
                self.running += 1
            try:
                self._answer(web, ask, run, began, seen)
            finally:
                run.close()
                with self.lock:
                    self.running -= 1
        except Exception as error:
            wrote = sum(map(len, run.got)) if run else 0
            error.seen = None if seen.pop('noted', False) else {**seen, 'predicted_n': wrote, 'ms': round((time.perf_counter() - began) * 1e3, 1)}
            raise

    def _answer(self, web, ask, run, began, seen):
        job, alone = ask.job, ask.job.branches < ask.answers
        replies = [self.dialect(self.tok, self.marks, ask.tools, opening=job.prompt.opening, stops=ask.stops, several=ask.several) for _ in range(job.branches)]
        about = {'id': 'chatcmpl-' + uuid.uuid4().hex[:24], 'created': int(time.time()), 'model': ask.model}
        told, reasons, stats, again = [[] for _ in replies], [None] * len(replies), {}, [0] * len(replies)
        first = last = None
        looked = spoke = time.perf_counter()
        opened = False

        def show(branch, deltas, reason=None, **more):
            nonlocal spoke
            told[branch] += deltas
            for index in (range(ask.answers) if alone else (branch,)) if ask.stream else ():
                for delta in deltas:
                    web.event({**about, 'object': 'chat.completion.chunk', 'choices': [{'index': index, 'delta': delta, 'finish_reason': None}]})
                if reason:
                    web.event({**about, 'object': 'chat.completion.chunk', 'choices': [{'index': index, 'delta': {}, 'finish_reason': reason}], **more})
            if deltas or reason:
                spoke = time.perf_counter()

        for event in run:
            now = time.perf_counter()
            if event and event[2] and event[2].get('error') and not opened:
                raise self._failed(event[2])
            if ask.stream and not opened:
                web.open_stream()
                for branch in range(len(replies)):
                    show(branch, [{'role': 'assistant', 'content': ''}])
            opened = True
            if now - looked >= LOOK_S:
                looked = now
                if web.left():
                    raise ConnectionAbortedError
            if ask.stream and now - spoke >= SILENCE_S:
                web.comment(run.where())
                spoke = now
            if event is None:
                continue
            branch, ids, ended = event
            reply = replies[branch]
            if ids:
                first, last = first or now, now
                show(branch, reply.feed(ids))
                if ended is None and reply.why and ids[-1] not in self.engine.stops:
                    run.drop(branch)
                    ended = {}
            if ended is None:
                continue
            if ended.get('error'):
                raise self._failed(ended)
            if again[branch]:
                wrote = (stats.get('predicted_ms') or 0) + (ended.get('predicted_ms') or 0)
                ended = {**ended, **{key: stats[key] for key in ('cached_n', 'prompt_ms', 'queued_ms') if key in stats}, 'predicted_ms': wrote}
            stats = self._sum(stats, ended)
            if reply.idle and again[branch] < self.AGAIN and run.again(branch, self.onward):
                again[branch] += 1
                seen['continued'] += 1
                reply.resume()
                continue
            deltas, reasons[branch] = reply.finish()
            if reply.fault:
                raise Refused(reply.fault, 500, 'server_error', 'invalid_tool_call')
            over = {'timings': self._timings(ask, run, stats, began, first, last)} if not run.left else {}
            show(branch, deltas, reasons[branch], **over)
            if reply.whole:
                self.prompts.remember(job.prompt, run.got[branch], self._message(told[branch]))
        run.close()
        timings = self._timings(ask, run, stats, began, first, last)
        self._note(timings, reasons, seen)
        total = sum(map(len, run.got)) * (ask.answers if alone else 1)
        usage = {
            'prompt_tokens': job.prompt.count, 'completion_tokens': total, 'total_tokens': job.prompt.count + total,
            'prompt_tokens_details': {'cached_tokens': timings['cache_n']}}
        if ask.stream:
            if ask.usage:
                web.event({**about, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage, 'timings': timings})
            web.close_stream()
            return
        choices = [{'index': index, 'message': self._message(told[0 if alone else index]), 'finish_reason': reasons[0 if alone else index]} for index in range(ask.answers)]
        web.answer(200, {**about, 'object': 'chat.completion', 'choices': choices, 'usage': usage, 'timings': timings})

    @staticmethod
    def _failed(ended):
        if ended['error'] == 'context' and 'no room' in (ended.get('message') or ''):
            return Refused(ended['message'], 503, 'unavailable_error')
        if ended['error'] == 'context':
            return Refused(ended.get('message') or 'the request exceeds the available context size', code='context_length_exceeded')
        return Refused(ended.get('message') or f"the engine failed ({ended['error']})", 500, 'server_error')

    @staticmethod
    def _sum(stats, ended):
        out = {**stats, **ended}
        for key in ('predicted_n', 'drafted', 'accepted', 'rollbacks', 'wrapped_rollbacks'):
            if key in stats or key in ended:
                out[key] = (stats.get(key) or 0) + (ended.get(key) or 0)
        return out

    @staticmethod
    def _message(deltas):
        text, thought = (''.join(d.get(kind) or '' for d in deltas) for kind in ('content', 'reasoning_content'))
        made = {}
        for call in (call for d in deltas for call in d.get('tool_calls', ())):
            if call['index'] in made:
                made[call['index']]['function']['arguments'] += call['function']['arguments']
            else:
                made[call['index']] = {**{k: v for k, v in call.items() if k != 'index'}, 'function': {**call['function']}}
        calls = [*made.values()]
        out = {'role': 'assistant', 'content': text or (None if calls else '')}
        if thought:
            out['reasoning_content'] = thought
        if calls:
            out['tool_calls'] = calls
        return out

    def _timings(self, ask, run, stats, began, first, last):
        now, count, tokens = time.perf_counter(), ask.job.prompt.count, sum(map(len, run.got))
        cached, wrote = stats.get('cached_n') or 0, (last - first if first else 0) * 1e3
        read = stats.get('prompt_ms') or ((first or now) - began) * 1e3
        rate = (tokens - len(run.got)) / wrote * 1e3 if wrote > 0 and tokens > len(run.got) else 0.0
        out = {
            'prompt_n': count, 'cache_n': cached, 'prompt_ms': round(read, 1), 'prompt_per_second': round((count - cached) / read * 1e3, 1) if read else 0.0,
            'predicted_n': tokens, 'predicted_ms': round(stats.get('predicted_ms') or wrote, 1), 'predicted_per_second': round(rate, 1),
            'ttft_ms': round(((first or now) - began) * 1e3, 1), 'tok_s': round(rate, 1), 'copy_source_tokens': len(ask.job.prompt.source),
            'per_card_util': stats.get('util') or self.engine.progress.get('util') or {}}
        return out | {key: stats[key] for key in ('queued_ms', 'parked_ms', 'turns', 'cycles', 'drafted', 'accepted', 'rollbacks', 'wrapped_rollbacks', 'kv_bytes') if key in stats}

    def _write(self, reasons, about):
        if self.log:
            with open(self.log / 'requests.jsonl', 'a', encoding='utf-8') as out:
                out.write(json.dumps({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'reasons': reasons, **about}) + '\n')

    def fault(self, error, reason, status=None):
        seen = getattr(error, 'seen', None)
        if seen is None:
            return
        with self.lock:
            self.totals['requests', reason] += 1
            try:
                self._write([reason], {**seen, 'status': status, 'error': (str(error) or type(error).__name__)[:300]})
            except OSError as failed:
                print(f'requests.jsonl: {failed}', file=sys.stderr, flush=True)

    def _note(self, timings, reasons, seen):
        seen['noted'] = True
        with self.lock:
            self.last = timings
            for reason in reasons:
                self.totals['requests', reason] += 1
            for name, key in (('prompt', 'prompt_n'), ('cached', 'cache_n'), ('written', 'predicted_n'), ('copy_source', 'copy_source_tokens')):
                self.totals['tokens', name] += timings[key]
            self._write(reasons, {**timings, **{key: value for key, value in seen.items() if key != 'noted'}, 'error': None})

    def models(self):
        caps = {k: self.engine.info[k] for k in ('ctx', 'rows', 'window', 'ring', 'paged_kv', 'spec_draft', 'backend', 'vocab', 'layers') if k in self.engine.info}
        return {'object': 'list', 'data': [{'id': self.name, 'object': 'model', 'created': 0, 'owned_by': 'forge', 'context_length': self.engine.info.get('ctx'), 'capabilities': caps}]}

    def metrics(self):
        with self.lock:
            totals, last, running = dict(self.totals), self.last, self.running
        phases = collections.Counter(at.get('phase') for at in self.engine.progress.get('requests', ()))
        util = self.engine.progress.get('util') or last.get('per_card_util') or {}
        rows = [
            ('requests_total', 'counter', [({'reason': key}, n) for (kind, key), n in totals.items() if kind == 'requests']),
            ('tokens_total', 'counter', [({'kind': key}, n) for (kind, key), n in totals.items() if kind == 'tokens']),
            ('engine_restarts_total', 'counter', [({}, self.engine.restarts)]),
            ('engine_ready', 'gauge', [({}, int(self.engine.state == 'ready'))]),
            ('requests_running', 'gauge', [({}, running)]),
            ('requests_phase', 'gauge', [({'phase': phase}, n) for phase, n in phases.items()]),
            *((name, 'gauge', [({}, last[name])]) for name in ('tok_s', 'ttft_ms', 'cache_n', 'copy_source_tokens', 'kv_bytes', 'rollbacks', 'wrapped_rollbacks') if name in last),
            ('card_util', 'gauge', [({'bus': bus}, share) for bus, share in util.items()])]
        out = []
        for name, kind, values in rows:
            if values:
                out.append(f'# TYPE forge_{name} {kind}')
                out += [f'forge_{name}' + ('{' + ','.join(f'{k}="{v}"' for k, v in labels.items()) + '}' if labels else '') + f' {value}' for labels, value in values]
        return '\n'.join(out) + '\n'


class Web(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    disable_nagle_algorithm = True
    streaming = False

    def log_message(self, *_):
        pass

    def answer(self, status, body, kind='application/json'):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def open_stream(self):
        self.streaming = True
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()

    def _chunk(self, text):
        data = text.encode('utf-8', 'replace')
        self.wfile.write(b'%x\r\n%b\r\n' % (len(data), data))

    def event(self, body):
        self._chunk(f'data: {json.dumps(body, ensure_ascii=False)}\n\n')

    def comment(self, text):
        self._chunk(f': {text}\n\n')

    def close_stream(self, done=True):
        if done:
            self._chunk('data: [DONE]\n\n')
        self.wfile.write(b'0\r\n\r\n')
        self.streaming = False

    def left(self):
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def do_GET(self):
        front, path = self.server.front, self.path.partition('?')[0].rstrip('/')
        if path == '/health':
            state = front.engine.state
            if state in ('ready', 'restarting'):
                return self.answer(200, {'status': 'ok' if state == 'ready' else state})
            return self.answer(503, Refused('Loading model' if state == 'loading' else f'the engine is {state}', 503, 'unavailable_error').body)
        if path == '/v1/models':
            return self.answer(200, front.models())
        if path == '/metrics':
            return self.answer(200, front.metrics(), 'text/plain; version=0.0.4')
        return self.answer(404, Refused('not found', 404).body)

    def do_POST(self):
        try:
            told = self.headers.get('Content-Length') or '0'
            if self.headers.get('Transfer-Encoding') or not re.fullmatch('[0-9]+', told):
                self.close_connection = True
                raise Refused('the request needs a Content-Length', 411)
            size = int(told)
            if size > BODY_BYTES:
                self.close_connection = True
                raise Refused('the request is too large', 413)
            data = self.rfile.read(size)
            if len(data) < size:
                raise ConnectionAbortedError('the request broke off')
            if self.path.partition('?')[0].rstrip('/') != '/v1/chat/completions':
                raise Refused('not found', 404)
            try:
                body = json.loads(data)
            except (ValueError, RecursionError) as error:
                raise Refused(f'the request is not JSON: {error}') from None
            if not isinstance(body, dict):
                raise Refused('the request must be a JSON object')
            self.server.front.chat(self, body)
        except (ConnectionError, TimeoutError) as error:
            self.close_connection = True
            self.server.front.fault(error, 'left')
        except Refused as error:
            self._refuse(error)
        except Exception as error:
            print(f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
            refused = Refused(f'{type(error).__name__}: {error}', 500, 'server_error')
            refused.seen = getattr(error, 'seen', {})
            self._refuse(refused)

    def _refuse(self, error):
        self.server.front.fault(error, 'refused' if error.status < 500 else 'error', error.status)
        try:
            if self.streaming:
                self.event(error.body)
                self.close_stream(False)
            else:
                self.answer(error.status, error.body)
        except OSError:
            self.close_connection = True


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != 'nt'
    request_queue_size = 64

    def __init__(self, address, front):
        super().__init__(address, Web)
        self.front = front


def parse_engine_command(raw, engine_bin=None, ctx=None, rows=None, window=None, ring=None, backend=None):
    if engine_bin:
        cmd = [str(engine_bin)]
        if ctx is not None:
            cmd += ['--ctx', str(ctx)]
        if rows is not None:
            cmd += ['--rows', str(rows)]
        if window is not None:
            cmd += ['--window', str(window)]
        if ring is not None:
            cmd += ['--ring', str(ring)]
        if backend is not None:
            cmd += ['--backend', str(backend)]
        return cmd
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw]
    return [part.strip('"') if part.startswith('"') and part.endswith('"') else part for part in shlex.split(str(raw), posix=(os.name != 'nt'))]


def chat_flags(command, slots=None, chats=None, marks=None, openings=None, openings_gb=None):
    if slots is None and (chats or openings) and '--slots' not in command:
        slots = 1
    given = {'--slots': slots, '--chats': chats, '--marks': marks, '--openings': openings, '--openings-gb': openings_gb}
    return [word for name, value in given.items() if value is not None for word in (name, str(value))]


def main():
    ask = argparse.ArgumentParser(description='OpenAI-compatible front of a forge engine')
    ask.add_argument('--model-dir', required=True, help='folder with the tokenizer and chat_template.jinja, or with tekken.json')
    ask.add_argument('--engine', help='command line of the engine')
    ask.add_argument('--engine-bin', help='path to compiled forge_engine binary')
    ask.add_argument('--ctx', type=int, help='context length override for --engine-bin')
    ask.add_argument('--rows', type=int, help='speculative batch rows override for --engine-bin')
    ask.add_argument('--window', type=int, help='sliding window override for --engine-bin')
    ask.add_argument('--ring', type=int, help='sliding ring size override for --engine-bin')
    ask.add_argument('--backend', help='engine backend (deterministic or hip)')
    ask.add_argument('--slots', type=int, help='requests the engine answers side by side; 1 when --chats or --openings is given and the engine command names none')
    ask.add_argument('--chats', type=int, help='chats the engine keeps')
    ask.add_argument('--marks', type=int, help='places the engine can go back to')
    ask.add_argument('--openings', help='folder where the engine keeps chats or openings on disk')
    ask.add_argument('--openings-gb', type=int, help='most GB of that folder; only an engine that keeps whole chats there knows it')
    ask.add_argument('--port', type=int, default=8180)
    ask.add_argument('--name', default='forge')
    ask.add_argument('--log', help='folder for engine.log and requests.jsonl')
    ask.add_argument('--effort', help='reasoning effort of a request that names none')
    ask.add_argument('--sampling', type=json.loads, help='JSON with temperature, top_p, top_k and min_p of a request that names none')
    ask.add_argument('--eyes', help='command line of the picture reader')
    ask.add_argument('--eyes-kind', choices=sorted(READERS), default='glimmer', help='whose picture reader it is')
    ask.add_argument('--eyes-apart', action='store_true', help='the picture reader sits on a card the engine can write without: the engine gives that card back and keeps writing')
    ask.add_argument('--eyes-lib', default='', help='folder with the libraries of the picture reader')
    ask.add_argument('--eyes-dev', default='', help='cards the picture reader may use: by bus, for Qwen4 by HIP number')
    ask.add_argument('--eyes-rows', type=int, default=3072, help='rows a picture at most')
    ask.add_argument('--eyes-idle', type=float, default=300, help='seconds without a picture before its memory goes back')
    ask.add_argument('--eyes-beside', action='store_true', help='the picture reader fits beside the prompt reader, which stays open')
    ask.add_argument('--eyes-folder', help='folder of the pictures already read')
    ask = ask.parse_args()
    if not ask.engine and not ask.engine_bin:
        ask.error('one of --engine or --engine-bin is required')
    cmd = parse_engine_command(ask.engine, ask.engine_bin, ask.ctx, ask.rows, ask.window, ask.ring, ask.backend)
    cmd += chat_flags(cmd, ask.slots, ask.chats, ask.marks, ask.openings, ask.openings_gb)
    front = Front(ask.model_dir, cmd, ask.name, ask.log, ask.effort, ask.sampling)
    if ask.eyes:
        env = dict(os.environ, GLIMEYES_MAXTOK=str(ask.eyes_rows), PATH=ask.eyes_lib + os.pathsep + os.environ.get('PATH', ''))
        if ask.eyes_dev:
            env[READERS[ask.eyes_kind].CARD] = ask.eyes_dev
        folder = ask.eyes_folder or Path(ask.log or '.', 'pictures')
        room = front.engine.spare if ask.eyes_apart else front.engine.room
        front.pictures = READERS[ask.eyes_kind](parse_engine_command(ask.eyes), folder, room, env, ask.eyes_idle, front.log and front.log / 'eyes.log', ask.eyes_beside)
        if ask.eyes_beside:
            threading.Thread(target=front.pictures.warm, daemon=True).start()
    server = Server(('127.0.0.1', ask.port), front)
    threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.1}, daemon=True).start()
    print(f'{ask.name} on http://127.0.0.1:{server.server_port}', flush=True)
    try:
        front.engine.over.wait()
    except KeyboardInterrupt:
        front.engine.stop()
    if front.pictures:
        front.pictures.stop()
    until = time.monotonic() + 2.0
    while front.running and time.monotonic() < until:
        time.sleep(0.02)
    sys.exit(front.engine.code or 0)


if __name__ == '__main__':
    main()
