import argparse
import ctypes
import json
import os
import pathlib
import re
import struct
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from forge_paths import ROCM

SDK = ROCM or pathlib.Path("rocm")
BIN = SDK / "lib" / "llvm" / "bin"
MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def bundles(blob):
    at = 0
    while True:
        at = blob.find(MAGIC, at)
        if at < 0:
            return
        n = struct.unpack_from("<Q", blob, at + len(MAGIC))[0]
        p = at + len(MAGIC) + 8
        if n > 64:
            at += 1
            continue
        got = []
        for _ in range(n):
            off, size, tl = struct.unpack_from("<QQQ", blob, p)
            p += 24
            triple = blob[p:p + tl].decode("latin1")
            p += tl
            got.append((triple, blob[at + off:at + off + size]))
        yield got
        at = p


def run(*a):
    r = subprocess.run([str(x) for x in a], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise SystemExit(f"{a[0]} failed: {r.stderr[:400]}")
    return r.stdout


def kernels(notes):
    out = {}
    for blk in re.split(r"(?m)^\s*- \.args:|^\s*- \.agpr_count:", notes)[1:]:
        name = re.search(r"\.name:\s*(\S+)", blk)
        if not name:
            continue
        f = lambda k: int(m.group(1)) if (m := re.search(rf"\.{k}:\s*(\d+)", blk)) else -1
        out[name.group(1)] = {k: f(k) for k in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count", "group_segment_fixed_size", "private_segment_fixed_size", "wavefront_size")}
    return out


def resolve_dlls(exe):
    imports = {}
    cur = None
    for line in run(BIN / "llvm-readobj.exe", "--coff-imports", exe).splitlines():
        if m := re.search(r"Name:\s*(\S+)", line):
            cur = m.group(1)
            imports.setdefault(cur, [])
        elif cur and (m := re.search(r"Symbol:\s*(\S+)", line)):
            imports[cur].append(m.group(1))
    os.add_dll_directory(str(SDK / "bin"))
    rep = {}
    for dll, syms in imports.items():
        try:
            h = ctypes.WinDLL(dll)
            miss = [s for s in syms if s and not s.startswith("#") and not hasattr(h, s)]
            rep[dll] = {"path": h._name, "symbols": len(syms), "missing": miss}
        except OSError as e:
            rep[dll] = {"error": str(e)}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exe")
    ap.add_argument("--budget", action="append", default=[], help="KERNEL_REGEX=VGPRS")
    ap.add_argument("--dump", help="write the code objects and their disassembly here")
    a = ap.parse_args()
    exe = pathlib.Path(a.exe)
    bad = []
    rep = {"exe": str(exe), "arch": {}}
    blob = exe.read_bytes()
    for got in bundles(blob):
        for triple, obj in got:
            if not obj or "amdgcn" not in triple:
                continue
            arch = triple.split("-")[-1]
            tmp = pathlib.Path(a.dump or os.environ.get("TEMP", ".")) / f"{exe.stem}.{arch}.o"
            tmp.write_bytes(obj)
            ks = kernels(run(BIN / "llvm-readobj.exe", "--notes", tmp))
            rep["arch"].setdefault(arch, {}).update(ks)
            if a.dump:
                (tmp.with_suffix(".s")).write_text(run(BIN / "llvm-objdump.exe", "-d", "--no-show-raw-insn", tmp), encoding="utf-8")
            for k, v in ks.items():
                if v["vgpr_spill_count"] > 0 or v["sgpr_spill_count"] > 0:
                    bad.append(f"{arch} {k} spills")
                for b in a.budget:
                    rx, lim = b.rsplit("=", 1)
                    if re.search(rx, k) and v["vgpr_count"] > int(lim):
                        bad.append(f"{arch} {k} uses {v['vgpr_count']} VGPRs, budget {lim}")
    rep["dlls"] = resolve_dlls(exe)
    for d, v in rep["dlls"].items():
        if "error" in v or v.get("missing"):
            bad.append(f"{d}: {v}")
    rep["bad"] = bad
    print(json.dumps(rep, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
