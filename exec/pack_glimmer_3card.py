import argparse
import json
import pathlib
import struct
import sys
import time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from forge_paths import MODELS

import numpy as np

B, H, HH, F, V, LAYERS, HEADS = 16, 6656, 3328, 19968, 202048, 52, 2048
F_HUB, F_TWIN, F_THIRD = 8192, 7680, 4096
HEAD_HUB, HEAD_TWIN, HEAD_THIRD = 92288, 69440, 40320
OPT_F_SPLIT = (7168, 7168, 5632)
OPT_HEAD_SPLIT = (78080, 71680, 52288)
ROOT = "model.language_model."
NORMS = ("input", "post_attention", "pre_feedforward", "post_feedforward")
CHUNK = 32 << 20
DTYPE_ITEMSIZE = {"U8": 1, "F16": 2, "BF16": 2, "F32": 4}
DTYPE_NP = {"U8": np.uint8, "F16": "<f2", "BF16": "<u2", "F32": "<f4"}


class BufferedWriter:
    def __init__(self, path, chunk=CHUNK):
        self.path = pathlib.Path(path)
        self.part = self.path.with_suffix(self.path.suffix + ".part")
        self.chunk = chunk
        self.buf = bytearray()
        self.written = 0
        self.f = self.part.open("wb", buffering=0)

    def write(self, data):
        view = memoryview(data).cast("B")
        if len(view) >= self.chunk:
            self.flush()
            self.f.write(view)
            self.written += len(view)
            return
        self.buf.extend(view)
        if len(self.buf) >= self.chunk:
            self.flush()

    def write_array(self, arr):
        contiguous = np.ascontiguousarray(arr)
        self.write(contiguous.data)

    def flush(self):
        if self.buf:
            self.f.write(self.buf)
            self.written += len(self.buf)
            self.buf.clear()

    def finish(self):
        self.flush()
        self.f.close()
        self.part.replace(self.path)


class ShardReader:
    def __init__(self, model_dir):
        self.model_dir = pathlib.Path(model_dir)
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))["text_config"]
        want = {
            "num_hidden_layers": LAYERS,
            "hidden_size": H,
            "intermediate_size": F,
            "vocab_size": V,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "sliding_window": 2048,
        }
        wrong = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
        if wrong:
            raise ValueError(f"unexpected model config: {wrong}")
        self.index = json.loads((self.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.headers = {}
        self.handles = {}

    def close(self):
        for f in self.handles.values():
            f.close()
        self.handles.clear()

    def _shard(self, shard_name):
        if shard_name not in self.handles:
            path = self.model_dir / shard_name
            f = path.open("rb", buffering=0)
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            self.headers[shard_name] = (8 + hdr_len, hdr)
            self.handles[shard_name] = f
        return self.handles[shard_name], self.headers[shard_name]

    def _read_exact(self, f, nbytes):
        out = bytearray(nbytes)
        mv = memoryview(out)
        pos = 0
        while pos < nbytes:
            take = min(CHUNK, nbytes - pos)
            got = f.readinto(mv[pos:pos + take])
            if not got:
                raise RuntimeError(f"short read: expected {nbytes}, got {pos}")
            pos += got
        return out

    def slice_tensor(self, name, dtype, shape, rows=None, cols=None):
        shard_name = self.index[name]
        f, (base, hdr) = self._shard(shard_name)
        meta = hdr[name]
        if meta["dtype"] != dtype or tuple(meta["shape"]) != tuple(shape):
            raise ValueError(f"unexpected tensor {name}: {meta['dtype']} {meta['shape']}")
        start, end = meta["data_offsets"]
        item = DTYPE_ITEMSIZE[dtype]
        if len(shape) == 1:
            r0, r1 = (0, shape[0]) if rows is None else (rows.start, rows.stop)
            f.seek(base + start + r0 * item)
            raw = self._read_exact(f, (r1 - r0) * item)
            arr = np.frombuffer(raw, dtype=DTYPE_NP[dtype]).copy()
        else:
            total_r, total_c = shape
            r0, r1 = (0, total_r) if rows is None else (rows.start, rows.stop)
            c0, c1 = (0, total_c) if cols is None else (cols.start, cols.stop)
            row_bytes = total_c * item
            nr = r1 - r0
            nc = c1 - c0
            if c0 == 0 and c1 == total_c:
                f.seek(base + start + r0 * row_bytes)
                raw = self._read_exact(f, nr * row_bytes)
                arr = np.frombuffer(raw, dtype=DTYPE_NP[dtype]).reshape(nr, nc).copy()
            else:
                out = np.empty((nr, nc), dtype=DTYPE_NP[dtype])
                rows_per_chunk = max(1, CHUNK // row_bytes)
                f.seek(base + start + r0 * row_bytes)
                done = 0
                while done < nr:
                    take_r = min(rows_per_chunk, nr - done)
                    raw = self._read_exact(f, take_r * row_bytes)
                    block = np.frombuffer(raw, dtype=DTYPE_NP[dtype]).reshape(take_r, total_c)
                    out[done:done + take_r] = block[:, c0:c1]
                    done += take_r
                arr = out
        if dtype == "BF16":
            return (arr.astype("<u4") << 16).view("<f4")
        return arr

    def pieces(self, name, shape, rows=None, cols=None):
        c0 = 0 if cols is None else cols.start
        c1 = shape[1] if cols is None else cols.stop
        out = []
        for tail, dtype, per in (("packed", "U8", 2), ("scale", "F16", 256), ("offset", "F16", 256)):
            cs = slice(c0 // per, c1 // per)
            out.append(self.slice_tensor(f"{name}.weight_{tail}", dtype, (shape[0], shape[1] // per), rows=rows, cols=cs))
        return tuple(out)


def pack_matrix(parts):
    rows = sum(len(p) for p, _, _ in parts)
    cols = parts[0][0].shape[1] * 2
    if rows % 32 or cols % 256:
        raise ValueError(f"misaligned matrix {rows}x{cols}")
    for p, s, o in parts:
        if len(p) % 32 or p.shape[1] * 2 != cols or s.shape != (len(p), cols // 256) or o.shape != s.shape:
            raise ValueError("misaligned matrix part")
    codes = np.empty((cols // 32, rows, 16), dtype=np.uint8)
    scales = np.empty((rows // 32, cols // 256, 32, 2), dtype="<f2")
    at = 0
    for p, s, o in parts:
        end = at + len(p)
        codes[:, at:end] = p.reshape(len(p), -1, 16).transpose(1, 0, 2)
        scales[at // 32:end // 32, :, :, 0] = s.reshape(-1, 32, cols // 256).transpose(0, 2, 1)
        scales[at // 32:end // 32, :, :, 1] = o.reshape(-1, 32, cols // 256).transpose(0, 2, 1)
        at = end
    return codes, scales


def write_packed(w, parts):
    codes, scales = pack_matrix(parts)
    w.write_array(codes)
    w.write_array(scales)


def parse_triple(text, name, total, align):
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"{name} requires exactly 3 comma-separated integers, got {text!r}")
    if any(x <= 0 for x in parts):
        raise ValueError(f"{name} values must be positive, got {parts}")
    if any(x % align != 0 for x in parts):
        raise ValueError(f"{name} values must be multiples of {align}, got {parts}")
    if sum(parts) != total:
        raise ValueError(f"{name} must sum to {total}, got {sum(parts)} ({parts})")
    return tuple(parts)


def resolve_splits(split_opt=False, f_split_arg=None, head_split_arg=None):
    if split_opt:
        f_split = OPT_F_SPLIT
        head_split = OPT_HEAD_SPLIT
    else:
        f_split = (F_HUB, F_TWIN, F_THIRD)
        head_split = (HEAD_HUB, HEAD_TWIN, HEAD_THIRD)
    if f_split_arg is not None:
        f_split = parse_triple(f_split_arg, "--f-split", F, 256)
    if head_split_arg is not None:
        head_split = parse_triple(head_split_arg, "--head-split", V, 64)
    return f_split, head_split


def role_slices(role, f_split=(F_HUB, F_TWIN, F_THIRD), head_split=(HEAD_HUB, HEAD_TWIN, HEAD_THIRD)):
    f_hub, f_twin, _ = f_split
    head_hub, head_twin, _ = head_split
    if role == "hub":
        return slice(0, f_hub), slice(0, head_hub), slice(0, HH), slice(0, HEADS), slice(0, 128)
    if role == "twin":
        return slice(f_hub, f_hub + f_twin), slice(head_hub, head_hub + head_twin), slice(HH, H), slice(HEADS, 2 * HEADS), slice(128, 256)
    if role == "third":
        return slice(f_hub + f_twin, F), slice(head_hub + head_twin, V), None, None, None
    raise ValueError(f"unknown role {role}")


def pack_role(reader, out_path, role, layers, f_split=(F_HUB, F_TWIN, F_THIRD), head_split=(HEAD_HUB, HEAD_TWIN, HEAD_THIRD)):
    t0 = time.time()
    w = BufferedWriter(out_path)
    f_sl, h_sl, r_sl, q_sl, kv_sl = role_slices(role, f_split, head_split)

    for l in range(layers):
        at = f"{ROOT}layers.{l}."
        if role in ("hub", "twin"):
            write_packed(w, [
                reader.pieces(at + "self_attn.q_proj", (4096, H), rows=q_sl),
                reader.pieces(at + "self_attn.k_proj", (256, H), rows=kv_sl),
                reader.pieces(at + "self_attn.v_proj", (256, H), rows=kv_sl),
                reader.pieces(at + "self_attn.gate_proj", (4096, H), rows=q_sl),
            ])
            write_packed(w, [reader.pieces(at + "self_attn.o_proj", (H, 4096), rows=r_sl)])
        write_packed(w, [
            reader.pieces(at + "mlp.gate_proj", (F, H), rows=f_sl),
            reader.pieces(at + "mlp.up_proj", (F, H), rows=f_sl),
        ])
        write_packed(w, [reader.pieces(at + "mlp.down_proj", (H, F), rows=slice(0, HH), cols=f_sl)])
        write_packed(w, [reader.pieces(at + "mlp.down_proj", (H, F), rows=slice(HH, H), cols=f_sl)])
        if role in ("hub", "twin"):
            for name in NORMS:
                v = (1.0 + reader.slice_tensor(f"{at}{name}_layernorm.weight", "BF16", (H,), rows=r_sl)).astype("<f4")
                w.write_array(v)

    if layers == LAYERS:
        if role in ("hub", "twin"):
            v = reader.slice_tensor(ROOT + "norm.weight", "BF16", (H,), rows=r_sl).astype("<f4")
            w.write_array(v)
        write_packed(w, [reader.pieces("lm_head", (V, H), rows=h_sl)])

    w.finish()
    dt = time.time() - t0
    print(f"{out_path} {w.written / 1e9:.3f} GB in {dt:.1f} s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=str(MODELS / "muse-glimmer-1.5/int4"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--layers", type=int, default=LAYERS)
    p.add_argument("--roles", default="hub,twin,third")
    p.add_argument("--prefix", default=None)
    p.add_argument("--split-opt", action="store_true")
    p.add_argument("--f-split", default=None)
    p.add_argument("--head-split", default=None)
    p.add_argument("--print-plan", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    f_split, head_split = resolve_splits(args.split_opt, args.f_split, args.head_split)
    prefix = args.prefix if args.prefix is not None else ("split3-opt" if args.split_opt else "split3")
    if args.print_plan:
        roles = [r.strip() for r in args.roles.split(",") if r.strip()]
        plan = {
            "prefix": prefix,
            "layers": args.layers,
            "f_split": list(f_split),
            "f_total": sum(f_split),
            "head_split": list(head_split),
            "head_total": sum(head_split),
            "files": [str(pathlib.Path(args.out_dir) / f"{prefix}-{r}-{args.layers}.pack") for r in roles],
        }
        print(json.dumps(plan), flush=True)
        return
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = ShardReader(args.model_dir)
    try:
        for role in args.roles.split(","):
            role = role.strip()
            out_path = out_dir / f"{prefix}-{role}-{args.layers}.pack"
            if out_path.exists() and not args.force:
                print(f"exists: {out_path}", flush=True)
                continue
            pack_role(reader, out_path, role, args.layers, f_split=f_split, head_split=head_split)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
