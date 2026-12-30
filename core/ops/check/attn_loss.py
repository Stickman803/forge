import sys, numpy as np
def one(rng, B, QH, KVH, HD, P, NORM, GATHER, sharp, keys):
    score = sharp / np.sqrt(HD)
    gq, gk = 1 + .3 * rng.normal(size=HD), 1 + .3 * rng.normal(size=HD)
    n = 260
    def shape(x, g):
        return x * g / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) if NORM else x
    xs = rng.normal(size=(n, 1, 1))
    k = shape(rng.normal(size=(n, KVH, HD)) * np.sqrt(P) * xs, gk)
    v = rng.normal(size=(n, KVH, HD)) * np.sqrt(P) * xs
    q = shape(rng.normal(size=(B, QH, HD)) * np.sqrt(P) * rng.normal(size=(B, 1, 1)), gq)
    kt, qt = {'I8': (127, 127), 'I4': (7, 119), 'I4Fast': (7, 7)}[keys]
    ks = np.abs(k).max(-1, keepdims=True) / kt; ki = np.rint(k / ks)
    qs = np.abs(q).max(-1, keepdims=True) / qt; qi = np.rint(q / qs)
    vs = np.abs(v).max(-1, keepdims=True) / 127; vi = np.rint(v / vs)
    off = full = 0.
    for b in range(B):
        if GATHER:
            groups = [rng.choice(n, 56 if i else 35, False) for i in range(rng.integers(1, 4))]
        else:
            cut = np.arange(17 + 3 * b, 229)
            groups = [cut[cut < 64], cut[(cut >= 64) & (cut < 128)], cut[(cut >= 128) & (cut < 192)], cut[cut >= 192], np.arange(229, 230 + b)]
        for h in range(QH):
            kv = h * KVH // QH
            x = [(ki[g, kv] @ qi[b, h]) * ks[g, kv, 0] * qs[b, h, 0] * score + np.log(vs[g, kv, 0]) for g in groups]
            best = max(a.max() for a in x)
            y = z = 0.
            for g, a in zip(groups, x):
                w = np.rint(127 * np.exp(a - a.max())) * np.exp(a.max() - best)
                y = y + w @ vi[g, kv]; z += (w / vs[g, kv, 0]).sum()
            al = np.concatenate(groups)
            e = k[al, kv] @ q[b, h] * score; e = np.exp(e - e.max()); e /= e.sum()
            want = e @ v[al, kv]
            off += ((y / z - want) ** 2).sum(); full += (want ** 2).sum()
    return np.sqrt(off / full)
cases = [('16 heads scalar', 4, 32, 2, 128, 2, 1, 0, 3.87, 'I8'), ('16 heads lanes', 4, 32, 2, 128, 1, 1, 0, 3.87, 'I8'), ('flat', 4, 32, 2, 128, 1, 1, 0, .05, 'I8'),
 ('blocks', 4, 16, 2, 256, 2, 1, 1, 2., 'I8'), ('pages', 4, 16, 2, 256, 1, 0, 0, 1., 'I8'), ('one key', 2, 16, 1, 256, 2, 1, 0, 2., 'I8'),
 ('512', 2, 64, 1, 512, 1, 1, 0, 2., 'I8'), ('I4', 2, 32, 2, 128, 1, 1, 0, 2., 'I4'), ('I4Fast', 2, 32, 2, 128, 1, 1, 0, 2., 'I4Fast')]
N = int(sys.argv[1])
for c in cases:
    r = np.array([one(np.random.default_rng([i, 7]), *c[1:]) for i in range(N)])
    print('%-16s median %.4f  p5 %.4f  p95 %.4f  p99 %.4f  max %.4f' % (c[0], np.median(r), *np.percentile(r, [5, 95, 99]), r.max()), flush=True)
