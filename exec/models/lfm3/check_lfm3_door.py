import argparse, ctypes as C, json, os, sys, tempfile, time
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from forge_paths import HIP_BIN, MODELS

ap = argparse.ArgumentParser()
ap.add_argument("dll")
ap.add_argument("--pack", default=str(MODELS / "forge/lfm3-1.7b-qad"))
ap.add_argument("--standin")
ap.add_argument("--bus", type=int, default=3)
ask = ap.parse_args()
ROCM = str(HIP_BIN)
standin = bool(ask.standin)
I, P = C.c_int32, C.c_void_p
if standin:
    fake = C.WinDLL(str(Path(ask.standin).resolve()))
else:
    os.add_dll_directory(ROCM)
    os.environ["PATH"] = ROCM + os.pathsep + os.environ["PATH"]
d = C.WinDLL(str(Path(ask.dll).resolve()), winmode=0)


class Config(C.Structure):
    _fields_ = [("hub_pack", C.c_char_p), ("twin_pack", C.c_char_p), ("model_dir", C.c_char_p)] + [(k, I) for k in "ctx window ring layers pool_pages use_fp16_wire bus_hub bus_twin".split()]


class Read(C.Structure):
    _fields_ = [("tokens", P), ("count", I), ("start_pos", I), ("layers", I), ("pages", I), ("tables", P), ("want", I), ("most", I), ("cancel", P)]


class Batch(C.Structure):
    _fields_ = [("committed", I), ("rows", I), ("need", I), ("direct", I), ("tokens", P), ("pos", P), ("anc", P), ("local", P), ("globals", P), ("layers", I), ("pages", I), ("tables", P)]


class Top(C.Structure):
    _fields_ = [("count", I), ("overflow", I), ("ids", I * 256), ("logits", C.c_float * 256)]


err = C.create_string_buffer(1024)
h = P()


def call(name, *a, fine=(0,)):
    got = getattr(d, name)(h, *a, err, C.c_size_t(1024))
    if got not in fine:
        raise RuntimeError(f"{name}: {got} {err.value.decode(errors='replace')}")
    return got


def read(ids, at):
    x, logits, stats = np.array(ids, np.int32), np.zeros(128000, np.float32), (C.c_uint8 * 256)()
    call("forge_hip_prefill", C.byref(Read(x.ctypes.data, len(x), at, 0, 0, None, 1, 0, None)), logits.ctypes.data_as(P), stats, fine=(0,))
    return int(logits.argmax()), logits


def write(first, at, n):
    out, t = [first], Top()
    for i in range(n - 1):
        x = np.array([out[-1]], np.int32)
        call("forge_hip_forward_topk", C.byref(Batch(at + i, 1, 1, 1, x.ctypes.data, None, None, None, None, 0, 0, None)), C.byref(t), 8, None)
        out.append(t.ids[0])
    return out


began = time.perf_counter()
if d.forge_hip_create(C.byref(Config(b"lfm3", None, ask.pack.encode(), 4096, 0, 0, 0, 0, 0, ask.bus, 6)), C.byref(h), err, C.c_size_t(1024)):
    sys.exit(f"create: {err.value.decode(errors='replace')}")
print(f"loaded in {time.perf_counter() - began:.2f} s", flush=True)
ref = json.loads((HERE / "ref_answers.json").read_text(encoding="utf-8"))["prompts"]
bad = []


def same(what, got, want):
    fine = standin or got == want
    print(("ok   " if fine else "WRONG"), what, "" if got == want else f"{got} against {want}", flush=True)
    if not fine:
        bad.append(what)


call("forge_hip_chats", 2)
alone = []
for p in ref:
    call("forge_hip_sit", 0)
    call("forge_hip_drop", 0)
    first, _ = read(p["prompt_ids"], 0)
    alone.append(write(first, len(p["prompt_ids"]), 16))
    same(f"prompt {p['index']}, the reference's 16 words", alone[-1], p["gen_ids"][:16])
a, b = (ref[i]["prompt_ids"] for i in (0, 1))
call("forge_hip_drop", 0)
fa, _ = read(a, 0)
wa = write(fa, len(a), 6)
call("forge_hip_sit", 1)
fb, _ = read(b, 0)
wb = write(fb, len(b), 5)
call("forge_hip_sit", 0)
wa += write(wa[-1], len(a) + 5, 11)[1:]
call("forge_hip_sit", 1)
wb += write(wb[-1], len(b) + 4, 12)[1:]
same("two chats in turn, the first", wa, alone[0])
same("two chats in turn, the second", wb, alone[1])
same("a step back into the answer", write(alone[1][3], len(b) + 3, 13), alone[1][3:])
same("a step back into the prompt", write(read(b[9:], 9)[0], len(b), 16), alone[1])
with tempfile.TemporaryDirectory() as folder:
    path = str(Path(folder) / "chat").encode()
    call("forge_hip_drop", 1)
    read(b[:-1], 0)
    call("forge_hip_mark", 0)
    call("forge_hip_shelve", 1, 0, path, 0, None, len(b) - 1)
    call("forge_hip_drop", 1)
    call("forge_hip_shelve", 0, 1, path, 0, None, len(b) - 1)
    same("a chat back from the disk", write(read(b[-1:], len(b) - 1)[0], len(b), 16), alone[1])
long = (ref[4]["prompt_ids"] * 40)[:1024]
call("forge_hip_drop", 1)
t = time.perf_counter()
first, _ = read(long, 0)
t1 = time.perf_counter()
write(first, len(long), 65)
print(f"reads {len(long) / (t1 - t):.0f} tok/s, writes {64 / (time.perf_counter() - t1):.1f} tok/s")
d.forge_hip_destroy(h)
if standin:
    fake.mock_wrong.restype = C.c_longlong
    print("wrong addresses", fake.mock_wrong())
print("DOOR TEST", "FAILED " + ", ".join(bad) if bad else "OK")
sys.exit(bool(bad))
