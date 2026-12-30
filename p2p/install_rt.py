"""Package a private write-only HIP runtime for opt-in clients on Windows."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_paths import HOME, ROCM

SOURCE = (ROCM or Path("rocm")) / "bin"
PACKAGE = HOME / "rocm-p2p"
HIP = "amdhip64_7.dll"
SIBLINGS = ("amd_comgr.dll", "rocm_kpack.dll", "msvcp140.dll", "msvcp140_atomic_wait.dll",
            "vcruntime140.dll", "vcruntime140_1.dll")
STOCK = "344386dd39b2bba7060d62720054b9375401f23f2bcd29d730dd8d43019683cd"
VERSION = "7.17.26391"
COMPAT = re.compile(rb"\xff\x50\x68\x8b\x85..\x00\x00\xa8\x08(\x0f\x84..\x00\x00)"
                    rb"\xa8\x04(\x0f\x84..\x00\x00)", re.DOTALL)
NOP = bytes.fromhex("66 0f 1f 44 00 00")


def sibling(source, name):
    near = source / name
    return near if near.exists() else Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / name


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locate(data):
    pe, = struct.unpack_from("<I", data, 0x3C)
    sig, machine, count, _, _, _, size, _ = struct.unpack_from("<4sHHIIIHH", data, pe)
    optional = pe + 24
    if (data[:2] != b"MZ" or sig != b"PE\0\0" or machine != 0x8664 or size < 68
            or struct.unpack_from("<H", data, optional)[0] != 0x20B):
        raise ValueError("Expected a Windows x64 PE32+ image")
    hits = []
    for i in range(count):
        section = optional + size + i * 40
        name, length, _, raw_size, start = struct.unpack_from("<8sIIII", data, section)
        flags, = struct.unpack_from("<I", data, section + 36)
        if name.rstrip(b"\0") == b".text" and flags & 0x20000000:
            hits.extend(COMPAT.finditer(data, start, start + min(length, raw_size)))
    if len(hits) != 1:
        raise ValueError(f"Expected one peer compatibility site in .text, found {len(hits)}")
    match, = hits
    targets = [match.end(i) + struct.unpack_from("<i", data, match.start(i) + 2)[0] for i in (1, 2)]
    if targets[0] != targets[1] or not match.end() < targets[0] < len(data):
        raise ValueError("Unexpected peer compatibility branches")
    return match.start(1), optional + 64


def checksum(data):
    fn = ctypes.WinDLL("imagehlp").CheckSumMappedFile
    fn.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                   ctypes.POINTER(ctypes.c_uint32))
    fn.restype = ctypes.c_void_p
    old, new = ctypes.c_uint32(), ctypes.c_uint32()
    view = (ctypes.c_ubyte * len(data)).from_buffer(data)
    if not fn(view, len(data), ctypes.byref(old), ctypes.byref(new)):
        raise ValueError("CheckSumMappedFile rejected the image")
    return old.value, new.value


def patched(stock):
    offset, field = locate(stock)
    source_hash = hashlib.sha256(stock).hexdigest()
    if source_hash != STOCK:
        raise ValueError(f"Unrecognized HIP build {source_hash}")
    data = bytearray(stock)
    data[offset:offset + 6] = NOP
    value = checksum(data)[1]
    struct.pack_into("<I", data, field, value)
    if checksum(data) != (value, value):
        raise ValueError("PE checksum failed verification")
    return data, dict(source_sha256=source_hash, patched_sha256=hashlib.sha256(data).hexdigest(),
                      rocm_version=VERSION, read_branch_offset=offset, pe_checksum=value)


def install(source=SOURCE, package=PACKAGE):
    data, manifest = patched((source / HIP).read_bytes())
    files = {name: digest(sibling(source, name)) for name in SIBLINGS}
    files[HIP] = manifest["patched_sha256"]
    manifest["files"] = files

    def verify(root):
        actual = {p.name: digest(p) for p in (root / "bin").iterdir()}
        if actual != files or json.loads((root / "manifest.json").read_bytes()) != manifest:
            raise ValueError(f"Unexpected runtime contents in {root}. Left unchanged.")

    if package.exists():
        verify(package)
        return manifest
    with tempfile.TemporaryDirectory(dir=package.parent, prefix=".rocm-p2p-") as tmp:
        stage = Path(tmp) / "rocm-p2p"
        (stage / "bin").mkdir(parents=True)
        for name in SIBLINGS:
            shutil.copy2(sibling(source, name), stage / "bin" / name)
        (stage / "bin" / HIP).write_bytes(data)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify(stage)
        stage.rename(package)
    verify(package)
    return manifest


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(install(), indent=2))
