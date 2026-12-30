import json
import math
import re
import struct
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
import model_ir
from bitplane import FORMATS, Part

SAFE_BITS = {"F64": 64, "I64": 64, "U64": 64, "F32": 32, "I32": 32, "U32": 32, "BF16": 16, "F16": 16, "I16": 16, "U16": 16, "I8": 8, "U8": 8, "BOOL": 8, "F8_E4M3": 8, "F8_E5M2": 8}
SHARD = re.compile(r"-(\d{5})-of-(\d{5})(\.gguf|\.safetensors)$")
GGUF_EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
SAFE_EXPERT = re.compile(r"(?:model\.|language_model\.)*layers\.(\d+)\.(?:[a-z_]+\.)*experts\.(\d+)\.(\w+)\.weight(_scale)?$")
ORDER = {"gate": 0, "gate_proj": 0, "w1": 0, "up": 1, "up_proj": 1, "w3": 1, "down": 2, "down_proj": 2, "w2": 2}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    type: str
    file: Path
    at: int
    bytes: int


def shards(path):
    m = SHARD.search(path.name)
    if not m:
        return [path]
    files = [path.with_name(path.name[:m.start()] + f"-{i:05d}-of-{m[2]}{m[3]}") for i in range(1, int(m[2]) + 1)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{path.name} is one of {len(files)} pieces, missing {', '.join(missing)}")
    return files


def gguf_tensors(path, table):
    end = path.stat().st_size
    starts = sorted(at for _, _, at in table.values())
    for name, (shape, kind, at) in table.items():
        i = bisect_right(starts, at)
        room = (starts[i] if i < len(starts) else end) - at
        known = model_ir.GGML_TYPES.get(kind)
        size = int(model_ir.FORMATS[known].bytes(math.prod(shape))) if known else room
        if size > room:
            raise ValueError(f"{path.name}: {name} needs {size} bytes and has {room}, so the file is cut short or its table is wrong")
        yield Tensor(name, tuple(reversed(shape)), known or f"T{kind}", path, at, size)


def safe_header(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 1 << 28 or size + 8 > path.stat().st_size:
            raise ValueError(f"{path.name} is not a safetensors file")
        return size + 8, json.loads(f.read(size))


def safe_tensors(path):
    start, header = safe_header(path)
    end = path.stat().st_size
    for name, t in header.items():
        if name == "__metadata__":
            continue
        low, high = t["data_offsets"]
        if t["dtype"] in SAFE_BITS and high - low != math.prod(t["shape"]) * SAFE_BITS[t["dtype"]] // 8 or start + high > end:
            raise ValueError(f"{path.name}: {name} does not fit its shape or the file is cut short")
        yield Tensor(name, tuple(t["shape"]), t["dtype"], path, start + low, high - low)


@dataclass(frozen=True)
class Experts:
    layers: tuple
    per_layer: int
    parts: tuple
    spans: list

    @property
    def count(self):
        return len(self.spans)

    @property
    def bytes(self):
        return sum(size for part in self.spans[0] for _, _, size in part)

    def read(self, expert):
        out = []
        for part in self.spans[expert]:
            data = []
            for file, at, size in part:
                with open(file, "rb") as f:
                    f.seek(at)
                    data.append(np.frombuffer(f.read(size), np.uint8))
            out.append(tuple(data) + (None,) * (2 - len(data)))
        return out


@dataclass(frozen=True)
class Header:
    path: Path
    files: tuple
    facts: dict
    tensors: dict
    table: dict

    @property
    def bytes(self):
        return sum(t.bytes for t in self.tensors.values())

    @property
    def types(self):
        n = Counter()
        for t in self.tensors.values():
            n[t.type] += t.bytes
        return dict(n.most_common())

    @cached_property
    def ir(self):
        if self.table and f"{self.facts.get('general.architecture')}.block_count" in self.facts:
            ir = model_ir.from_tables(self.facts, self.table, str(self.path))
        elif self.facts and not self.table:
            ir = model_ir.load({"config": self.facts, "source": str(self.path), "name": self.facts.get("name") or self.path.name})
        else:
            raise ValueError(f"{self.path.name} holds tensors and no description of the model")
        if self.experts:
            told, layers = ir.experts, {len(self.experts.layers), sum(len(s.layers) for s in self.expert_sets)}
            if not told or ir.expert_layers not in layers or told.count != self.experts.per_layer or Counter((m.rows, m.cols) for m in (*told.up, told.down)) != Counter((p.rows, p.cols) for p in self.experts.parts):
                raise ValueError(f"{self.path.name}: the config and the tensors describe different experts")
        return ir

    @cached_property
    def expert_sets(self):
        found = defaultdict(dict)
        for name, t in self.tensors.items():
            if m := GGUF_EXPERT.match(name):
                found[int(m[1])][m[2]] = t
        make = self._stacked
        if not found:
            make = self._separate
            for name, t in self.tensors.items():
                if m := SAFE_EXPERT.match(name):
                    found[int(m[1])].setdefault(int(m[2]), {}).setdefault(m[3], {})[bool(m[4])] = t
        kinds = defaultdict(list)
        for layer in sorted(found):
            parts, spans = make(layer, found[layer])
            kinds[parts, len(spans)].append((layer, spans))
        sets = [Experts(tuple(l for l, _ in same), per, parts, [s for _, spans in same for s in spans]) for (parts, per), same in kinds.items()]
        return sorted(sets, key=lambda s: -s.count)

    @property
    def experts(self):
        return self.expert_sets[0] if self.expert_sets else None

    def _stacked(self, layer, tensors):
        names = sorted(tensors, key=ORDER.get)
        per = tensors[names[0]].shape[0]
        if any(t.shape[0] != per or t.bytes % per for t in tensors.values()):
            raise ValueError(f"{self.path.name}: the expert tensors of layer {layer} hold different numbers of experts")
        spans = [[[(t.file, t.at + e * (t.bytes // per), t.bytes // per)] for t in map(tensors.get, names)] for e in range(per)]
        return tuple(Part(n, *tensors[n].shape[1:], tensors[n].type) for n in names), spans

    def _separate(self, layer, experts):
        names = sorted(experts[min(experts)], key=lambda n: ORDER.get(n, 3))
        parts, spans = set(), []
        for e in range(max(experts) + 1):
            have = experts.get(e, {})
            if set(have) != set(names) or any(False not in t for t in have.values()):
                raise ValueError(f"{self.path.name}: expert {e} of layer {layer} is not whole")
            parts.add(tuple(self._part(n, have[n]) for n in names))
            spans.append([[(t.file, t.at, t.bytes) for _, t in sorted(have[n].items())] for n in names])
        if len(parts) > 1:
            raise ValueError(f"{self.path.name}: the experts of layer {layer} are shaped differently")
        return parts.pop(), spans

    def _part(self, name, tensors):
        rows, cols = tensors[False].shape
        if True not in tensors:
            return Part(name, rows, cols, tensors[False].type)
        if tensors[False].type != "U8" or tensors[True].type != "U8" or tensors[True].shape != (rows, cols // 16):
            raise ValueError(f"{self.path.name}: {tensors[False].name} is not 4 bits a weight with one scale byte for 32")
        return Part(name, rows, 2 * cols, "MXFP4")

    def describe(self):
        gb = lambda n: f"{n / 1e9:.2f} GB"
        lines = [f"{self.path.name}: {len(self.tensors)} tensors in {len(self.files)} file(s), {gb(self.bytes)}: " + ", ".join(f"{k} {gb(v)}" for k, v in self.types.items())]
        for x in self.expert_sets:
            lines.append(f"  {x.count} experts ({len(x.layers)} layers of {x.per_layer}), {x.bytes / 1e6:.2f} MB each, {gb(x.count * x.bytes)}: " + ", ".join(f"{p.name} {p.rows}x{p.cols} {p.fmt}" for p in x.parts))
            if all(p.fmt in FORMATS for p in x.parts):
                a = sum(p.rows * p.cols // 4 + FORMATS[p.fmt].bytes(p.rows * p.cols)[1] for p in x.parts)
                lines.append(f"  as 2+2 bit-planes: plane A {a / 1e6:.2f} MB ({a / x.bytes:.0%}), plane B {(x.bytes - a) / 1e6:.2f} MB")
        return "\n".join(lines)


def inspect(path):
    path = Path(path)
    if path.suffix == ".gguf":
        files = shards(path)
        facts, table, tensors = {}, {}, {}
        for f in files:
            more, part = model_ir.read_gguf(f)
            facts = {**more, **facts}
            for t in gguf_tensors(f, part):
                if t.name in tensors:
                    raise ValueError(f"{t.name} is in two pieces of {path.name}")
                tensors[t.name] = t
            table.update(part)
        said = facts.get("split.tensors.count")
        if said and said != len(tensors):
            raise ValueError(f"{path.name}: the header promises {said} tensors and the pieces hold {len(tensors)}")
        return Header(path, tuple(files), facts, tensors, table)
    folder = path if path.is_dir() else path.parent
    index = next(iter(sorted(folder.glob("*.safetensors.index.json"))), None) if path.is_dir() else None
    where = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index else None
    files = sorted({folder / f for f in where.values()}) if where else sorted(folder.glob("*.safetensors")) if path.is_dir() else shards(path)
    if not files:
        raise FileNotFoundError(f"no GGUF or safetensors in {path}")
    tensors = {}
    for f in files:
        for t in safe_tensors(f):
            if t.name in tensors:
                raise ValueError(f"{t.name} is in two files of {folder.name}")
            tensors[t.name] = t
    if where and set(where) != set(tensors):
        raise ValueError(f"{folder.name}: the index and the files disagree on {len(set(where) ^ set(tensors))} tensors")
    config = next((folder / n for n in ("config.json", "params.json") if (folder / n).exists()), None)
    return Header(path, tuple(files), json.loads(config.read_text(encoding="utf-8")) if config else {}, tensors, {})


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        found = inspect(arg)
        print(found.describe())
        try:
            print("  " + model_ir.describe(found.ir).replace("\n", "\n  "))
        except (ValueError, KeyError, TypeError) as e:
            print(f"  no model IR: {e}")
