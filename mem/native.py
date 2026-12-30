import ctypes
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from forge_paths import HOME, cxx

FLAGS = ["-shared", "-O3", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-mavx2", "-mfma", "-mf16c", "-mpopcnt", "-mavxvnni", "-ffp-contract=off", "-D_CRT_SECURE_NO_WARNINGS"]
SOURCES = ("native.cpp", "store.hpp", "expert_pool.hpp", "bitplane.hpp")


def build(flags=FLAGS):
    key = hashlib.sha256(b"".join((HERE / s).read_bytes() for s in SOURCES) + " ".join(flags).encode()).hexdigest()[:16]
    dll = HOME / "mem" / f"native-{key}.dll"
    if not dll.exists():
        clang = cxx()
        if clang is None:
            raise RuntimeError("no clang++: set FORGE_ROCM or FORGE_CXX")
        dll.parent.mkdir(parents=True, exist_ok=True)
        part = dll.with_suffix(".part")
        done = subprocess.run([str(clang), *flags, str(HERE / "native.cpp"), "-o", str(part)], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError("\n".join(l for l in done.stderr.splitlines() if "error" in l) or done.stderr[-4000:])
        part.replace(dll)
        for old in dll.parent.glob("native-*"):
            if old.stem != dll.stem:
                try:
                    old.unlink()
                except OSError:
                    pass
    return ctypes.CDLL(str(dll))


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = build()
        _lib.pool_new.restype = ctypes.c_void_p
        _lib.free_ram.restype = ctypes.c_int64
    return _lib


def ptr(array):
    return None if array is None else array.ctypes.data_as(ctypes.c_void_p)


size = ctypes.c_size_t
