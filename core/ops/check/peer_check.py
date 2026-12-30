import os
import pathlib
import re
import sys

OUT = pathlib.Path(os.environ.get("OUT", pathlib.Path(__file__).resolve().parents[3] / "build/ops"))
PEER = re.compile(r"^%(tx|tx_stop|tap)(\.coerce|\.addr)?$")
VALUE = re.compile(r"%[\w.$-]+|%\"[^\"]+\"")
READS = re.compile(r"\b(load|atomicrmw|cmpxchg)\b|@llvm\.(memcpy|memmove)|@llvm\.\w+.*\.(load|atomic)")


def kernels(text):
    for head, body in re.findall(r"^define [^\n]*amdgpu_kernel void (@[^\n]*)\{\n(.*?)^\}", text, re.M | re.S):
        yield re.match(r"@\"?([\w$.]+)", head)[1], head, body


def peers_of(head):
    return {v for v in VALUE.findall(head) if PEER.match(v)}


def slice_of(value, defs):
    seen, todo = set(), [value]
    while todo:
        v = todo.pop()
        if v in seen:
            continue
        seen.add(v)
        line = defs.get(v, "")
        if re.match(r"\s*(tail |musttail |notail )?(call|load|atomicrmw|cmpxchg|asm)\b", line) and "llvm.ptrmask" not in line:
            continue
        todo += VALUE.findall(line)
    return seen


def reads(body):
    defs = {m[1]: m[2] for m in re.finditer(r"^\s+(%[\w.$-]+) = (.*)$", body, re.M)}
    for line in body.splitlines():
        text = line.split(", !")[0]
        if " asm " in text:
            code, rest = re.search(r'asm (?:\w+ )*"((?:[^"\\]|\\.)*)", "(?:[^"\\]|\\.)*"(.*)$', text).groups()
            if re.search(r"_(load|atomic|cmpswap)", code):
                yield line, VALUE.findall(rest), defs
        elif READS.search(text.split(" = ", 1)[-1][:60]) or re.search(r"@llvm\.(memcpy|memmove)", text):
            yield line, VALUE.findall(text.split(" = ", 1)[-1]), defs


def check(name, chip):
    text = (OUT / f"{name}.{chip}.ll").read_text()
    faults, seen, count, carriers = [], 0, 0, 0
    for kernel, head, body in kernels(text):
        count += 1
        peers = peers_of(head)
        carriers += bool(peers)
        for line, values, defs in reads(body):
            seen += 1
            if any(slice_of(v, defs) & peers for v in values):
                faults.append((kernel, line.strip()))
    return count, carriers, seen, faults


if __name__ == "__main__":
    bad = 0
    for chip in ("gfx1031", "gfx1032"):
        count, carriers, seen, faults = check("tp", chip)
        print(f"{chip} tp {count} kernels, {carriers} hold a peer address, {seen} reads and atomics traced to their arguments, {len(faults)} reach the other card")
        for f in faults:
            print("  ", *f)
        bad += len(faults) + (not count) + (not carriers) + (not seen)
        caught = {k for k, _ in check("tp_control", chip)[3]}
        missed = [k for k in ("reads_peer_asm", "reads_peer_plain", "reads_peer_either", "adds_peer") if not any(k in c for c in caught)]
        print(f"{chip} control: 4 kernels that read the other card, {4 - len(missed)} caught, writer {'refused' if any('writes_peer' in c for c in caught) else 'let through'}")
        bad += len(missed) + any("writes_peer" in c for c in caught)
    sys.exit(bool(bad))
