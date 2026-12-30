import struct
import sys

import numpy as np

DIMS = 512
BLEND = .1


def root(c):
    e, u = np.linalg.eigh(c)
    e = np.maximum(e, 1e-12)
    return (u * np.sqrt(e)) @ u.T, (u / np.sqrt(e)) @ u.T


def main(head, samples, out):
    rows = np.asarray(np.load(head, mmap_mode="r"), np.float32)
    seen = np.load(samples)
    known, scores = rows[seen["pick"]].astype(np.float64), seen["y"].astype(np.float64)
    x = np.linalg.solve(known.T @ known, known.T @ scores.T).T.astype(np.float32)
    words, wide = rows.shape
    centred = rows - rows.mean(0)
    rw, iw = root(centred.T.astype(np.float64) @ centred / words)
    spread = x.astype(np.float64).T @ x / len(x)
    spread += np.eye(wide) * np.trace(spread) / wide * BLEND
    rx, ix = root(spread)
    u, s, vt = np.linalg.svd(rw @ rx)
    q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((DIMS, DIMS)))
    a = centred @ (((iw @ u) * np.sqrt(s))[:, :DIMS] @ q).astype(np.float32)
    sd = a.std(0)
    a /= sd
    edge = .9957 * np.sqrt((a ** 2).mean(1, keepdims=True))
    code = np.where(a < -edge, 0, np.where(a < 0, 1, np.where(a < edge, 2, 3))).astype(np.uint32)
    length = ((a ** 2).sum(1) / (a * (2 * code.astype(np.float32) - 3)).sum(1)).astype(np.float32)
    turn = ((((ix @ vt.T) * np.sqrt(s))[:, :DIMS] @ q) * sd).T
    turn = (turn / np.abs(turn).max()).astype(np.float16)
    pad = (words + 127) // 128 * 128
    plane = np.zeros((pad, 32), np.uint32)
    for lane in range(32):
        for k in range(4):
            for j in range(4):
                plane[:words, lane] |= code[:, lane * 16 + 4 * k + j] << (8 * j + 2 * k)
    with open(out, "wb") as f:
        f.write(b"QWENSCAN" + struct.pack("<IIII", words, pad, DIMS, 0))
        f.write(np.ascontiguousarray(turn).tobytes())
        f.write(np.ascontiguousarray(plane.reshape(pad // 4, 4, 32).transpose(0, 2, 1)).tobytes())
        f.write(np.concatenate([length, np.zeros(pad - words, np.float32)]).tobytes())


if __name__ == "__main__":
    main(*sys.argv[1:4])
