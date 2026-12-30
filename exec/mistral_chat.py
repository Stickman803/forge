from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import NamedTuple

TEXTS = {'text': 'text', 'input_text': 'text', 'output_text': 'text', 'refusal': 'refusal'}
CONTROL = (
    '<s>', '</s>', '[INST]', '[/INST]', '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]', '[TOOL_CALLS]', '[ARGS]',
    '[THINK]', '[/THINK]', '[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]', '[MODEL_SETTINGS]', '[/MODEL_SETTINGS]')


class Tekken:
    def __init__(self, folder):
        import tiktoken
        about = json.loads(Path(folder, 'tekken.json').read_text(encoding='utf-8'))
        config = about['config']
        self.first = config['default_num_special_tokens']
        self.names = {token['token_str']: token['rank'] for token in about['special_tokens']}
        self.bytes = [base64.b64decode(token['token_bytes']) for token in about['vocab'][:config['default_vocab_size'] - self.first]]
        self.t = tiktoken.Encoding('tekken', pat_str=config['pattern'], mergeable_ranks={token: i for i, token in enumerate(self.bytes)}, special_tokens={})
        self.ends = {self.names['</s>']}
        self.sampling = {'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.005}

    def encode(self, text):
        return [i + self.first for i in self.t.encode_ordinary(text)]

    def decode(self, ids):
        return b''.join(self.bytes[i - self.first] for i in ids if self.first <= i < self.first + len(self.bytes)).decode('utf-8', 'replace')

    def id(self, text):
        return self.names.get(text)


class Said(NamedTuple):
    text: str
    calls: tuple
    thought: str
    pieces: list


class Picture(NamedTuple):
    place: int


class Turn(NamedTuple):
    role: str
    parts: list
    calls: list = []
    call: str | None = None


def written(value):
    return json.dumps(value, ensure_ascii=False)


def words(parts, of='text'):
    return ''.join(value for kind, value in parts if kind == of)


def settled(calls):
    out = []
    for call, name, given in calls:
        try:
            given = json.dumps(json.loads(given), sort_keys=True)
        except ValueError:
            pass
        out.append((call, name, given))
    return tuple(out)


class MistralTemplate:
    PARTS = {*TEXTS, 'thinking', 'reasoning'}
    TOOL_PICTURES = False
    NEAR = {'off': 'none', 'none': 'none', 'minimal': 'low', 'low': 'low', 'medium': 'high', 'high': 'high', 'xhigh': 'max', 'max': 'max'}
    text = ''.join(CONTROL)

    def __init__(self, tok):
        self.id = {name: tok.id(name) for name in CONTROL}
        if missing := [name for name, i in self.id.items() if i is None]:
            raise ValueError('tekken.json has no ' + ', '.join(missing))
        self.tok = tok

    def effort(self, asked):
        return self.NEAR.get(asked, asked)

    @staticmethod
    def asked(body):
        return {'tool_choice': body.get('tool_choice')}

    def pieces(self, messages, tools, options, cut=None):
        effort = self.effort(options.get('reasoning_effort') or 'high')
        if effort not in self.NEAR.values():
            raise ValueError(f'reasoning_effort must be one of {", ".join(self.NEAR)}')
        shape = options.get('response_format') or {}
        if shape.get('type') not in (None, 'text'):
            raise ValueError(f'response_format {shape["type"]} is not supported by this model')
        offered = self._offered(tools)
        begun = self._begun(options.get('tool_choice'), [tool['function']['name'] for tool in offered], effort)
        turns = self._turns(messages, cut)
        out, id = [self.id['<s>']], self.id
        first = next((i for i, turn in enumerate(turns) if turn.role != 'system'), len(turns))
        for turn in turns[:first]:
            out += [id['[SYSTEM_PROMPT]'], *self._spoken(turn.parts), id['[/SYSTEM_PROMPT]']]
        if offered:
            out += [id['[AVAILABLE_TOOLS]'], written(offered), id['[/AVAILABLE_TOOLS]']]
        out += [id['[MODEL_SETTINGS]'], written({'reasoning_effort': 'low' if effort == 'none' else effort}), id['[/MODEL_SETTINGS]']]
        for turn in turns[first:]:
            if turn.role == 'user':
                out += [id['[INST]'], *self._spoken(turn.parts), id['[/INST]']]
            elif turn.role == 'tool':
                out += [id['[TOOL_RESULTS]'], words(turn.parts), id['[/TOOL_RESULTS]']]
            else:
                pieces = self._spoken(turn.parts)
                for _, name, given in turn.calls:
                    pieces += [id['[TOOL_CALLS]'], name, id['[ARGS]'], given]
                if turn is turns[-1]:
                    return out + pieces, None
                out += [Said(words(turn.parts).strip(), settled(turn.calls), words(turn.parts, 'thinking').strip(), pieces), id['</s>']]
        return out, begun

    def said(self, message):
        calls = settled(map(self._call, message.get('tool_calls', ())))
        return (message['content'] or '').strip(), calls, message.get('reasoning_content', '').strip()

    def _begun(self, choice, names, effort):
        begun = [self.id['[THINK]'], self.id['[/THINK]']] if effort == 'none' else []
        name = None
        if isinstance(choice, dict):
            name = (choice.get('function') or choice).get('name')
            choice = 'named' if name else choice.get('type')
        if choice in (None, 'auto', 'none'):
            return begun
        if choice not in ('required', 'any', 'named'):
            raise ValueError(f'tool_choice {choice!r} is not known')
        if not names or name and name not in names:
            raise ValueError(f'tool_choice asks for {name or "a tool"}, which is not among the tools')
        begun.append(self.id['[TOOL_CALLS]'])
        return [*begun, *self.tok.encode(name), self.id['[ARGS]']] if name else begun

    @staticmethod
    def _offered(tools):
        out = {}
        for tool in tools or ():
            about = tool.get('function', tool) if isinstance(tool, dict) else None
            if not isinstance(about, dict) or not isinstance(about.get('name'), str) or not about['name'] or tool.get('type', 'function') != 'function':
                raise ValueError('each tool must be a function with a name')
            parameters = about.get('parameters')
            out.setdefault(about['name'], {'type': 'function', 'function': {
                'name': about['name'], 'description': about.get('description') or '', 'parameters': {} if parameters is None else parameters}})
        return [*out.values()]

    def _spoken(self, parts):
        out, text = [], ''
        for kind, value in (*parts, (None, None)):
            if kind == 'text':
                text += value
                continue
            out += [text] if text else []
            text = ''
            if kind == 'picture':
                out.append(Picture(value))
            elif kind == 'thinking':
                out += [self.id['[THINK]'], value, self.id['[/THINK]']]
        return out

    def _turns(self, messages, cut):
        turns = []
        for message in messages:
            role = {'developer': 'system', 'function': 'tool'}.get(message['role'], message['role'])
            if role == 'system' and any(turn.role != 'system' for turn in turns):
                role = 'user'
            if role not in ('system', 'user', 'assistant', 'tool'):
                raise ValueError(f'there is no role {role!r}')
            parts, calls = self._parts(message.get('content'), cut), []
            if role in ('user', 'tool') and any(kind == 'thinking' for kind, _ in parts):
                raise ValueError(f'a {role} message holds no thinking')
            if role in ('system', 'assistant') and any(kind == 'picture' for kind, _ in parts):
                raise ValueError(f'a {role} message holds no pictures')
            if role == 'assistant':
                thought = next((said for said in map(message.get, ('reasoning_content', 'reasoning')) if isinstance(said, str) and said), None)
                parts = [('thinking', thought), *parts] if thought else parts
                calls = [self._call(call) for call in message.get('tool_calls') or ()]
            turns.append(Turn(role, parts, calls, message.get('tool_call_id')))
        return self._joined(self._ordered(turns))

    @staticmethod
    def _parts(content, cut):
        if content is None:
            return []
        if not isinstance(content, (str, list)):
            return [('text', written(content))]
        out = []
        for part in [content] if isinstance(content, str) else content:
            kind = 'text' if isinstance(part, str) else part.get('type', 'text')
            if kind in ('thinking', 'reasoning'):
                said = part.get('thinking', part.get('text'))
                out.append(('thinking', ''.join(p.get('text') or '' for p in said) if isinstance(said, list) else said or ''))
                continue
            text = part if isinstance(part, str) else part.get(TEXTS.get(kind, 'text')) or ''
            for i, piece in enumerate(cut.split(text) if cut else [text]):
                out.append(('picture', int(piece)) if i % 2 else ('text', piece))
        return out

    @staticmethod
    def _call(call):
        about = call.get('function', call) if isinstance(call, dict) else None
        if not isinstance(about, dict) or not isinstance(about.get('name'), str) or not about['name']:
            raise ValueError('each tool call needs a function with a name')
        given = about.get('arguments')
        if isinstance(given, str) and given:
            try:
                given = json.loads(given)
            except ValueError:
                return call.get('id'), about['name'], given
        return call.get('id'), about['name'], '{}' if given in (None, '') else written(given)

    @staticmethod
    def _ordered(turns):
        out, at = [], 0
        while at < len(turns):
            end = at + 1
            while turns[at].role == 'tool' and end < len(turns) and turns[end].role == 'tool':
                end += 1
            run = turns[at:end]
            place = {call: i for i, (call, _, _) in enumerate(turns[at - 1].calls)} if at else {}
            if len(run) > 1 and None not in place and len(place) == len(run) and {turn.call for turn in run} == set(place):
                run.sort(key=lambda turn: place[turn.call])
            out += run
            at = end
        return out

    @staticmethod
    def _joined(turns):
        out, seen = [], []
        for turn in (*turns, None):
            if seen and (turn is None or turn.role != 'tool'):
                out.append(Turn('user', seen))
                seen = []
            if turn is None:
                break
            if turn.role == 'tool':
                seen += [part for part in turn.parts if part[0] == 'picture']
            if turn.role == 'user' and out and out[-1].role == 'user':
                out[-1] = Turn('user', [*out[-1].parts, ('text', '\n\n'), *turn.parts])
            else:
                out.append(turn)
        return out
