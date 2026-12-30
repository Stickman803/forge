import argparse
import json
import pathlib
import re
import sys

VGPR_POOL = 1024
VGPR_GRANULE = 16
MAX_WAVES_PER_SIMD = 16
CARDS = {3: {"name": "hub", "cus": 40, "slots": 1280}, 6: {"name": "twin", "cus": 40, "slots": 1280}, 12: {"name": "rx6600", "cus": 28, "slots": 896}}

SPECS = {
    "glimmer_hub": {
        "kind": "dense", "bus": 3, "tokens": 16, "vgpr_budget": 80, "waves": 960, "layers": 64,
        "matrices": {"A": [4352, 6656], "O": [6656, 4096], "F": [21504, 6656], "D": [6656, 10752]},
        "parts": {"A": 4, "O": 4, "F": 2, "D": 6},
    },
    "glimmer_twin": {
        "kind": "dense", "bus": 6, "tokens": 16, "vgpr_budget": 80, "waves": 960, "layers": 64,
        "matrices": {"A": [4352, 6656], "O": [6656, 4096], "F": [18432, 6656], "D": [6656, 9216]},
        "parts": {"A": 4, "O": 4, "F": 2, "D": 4},
    },
    "qwen4_hub": {
        "kind": "moe", "bus": 3, "tokens": 4, "groups": 40, "vgpr_budget": 256,
        "hidden": 2048, "qkv": 8192, "gate": 4096, "inner": 4096, "heads": 32, "expert": 512,
        "formats": {"mixer": "Q5_K", "out": "Q5_K", "shared": "Q5_K", "shared_down": "Q5_K", "expert_gate_up": "IQ4_XS", "expert_down": "Q4_K"},
    },
}
MOE_SLOTS = {"qz": 3, "rec": 4, "out": 12, "gu": 18, "dn": 20}
MOE_STRIDE, MOE_STOP = 32, 26
MOE_PROGRAMS = {"mixer": ["qz", "rec", "out"], "experts": ["gu", "dn"], "layer": ["qz", "rec", "out", "gu", "dn"]}
DENSE_ORDER = ("A", "O", "F", "D")
DENSE_BUFFERS = "head ph tab amax0 amax oA oO oF oD yA yO yF yD xA xO xF xD".split()
QWEN_BUFFERS = "args seg err qkv z bo acc yq hqs hq lg lgc hs hl".split()
QUANT_CODES = {
    "INT4_G256": 1,
    "Q4": 4,
    "Q8_0": 8,
    "Q8": 8,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "IQ4_XS": 23,
    "F32": 100,
    "F16": 101,
    "BF16": 102,
    "T2_199": 200,
    "MXFP4": 201,
}
QUANT_BLOCK_BYTES = {
    4: 144,
    8: 272,
    12: 144,
    13: 176,
    14: 210,
    23: 136,
    100: 1024,
    101: 512,
    102: 512,
    200: 66,
    201: 136,
}
TAGGED_LIMIT_BYTES = 32 * 1024
CELL_PAYLOAD_BYTES = 12
CELL_BYTES = 16
TAGS_PER_VISIT = 16


def pointer_args(fields, obj):
    return ", ".join(f"{obj}.{field}" for field in fields)


def c_ident(text):
    clean = re.sub(r"[^0-9A-Za-z]+", "_", str(text)).strip("_").lower()
    if not clean:
        return "plan"
    return f"p_{clean}" if clean[0].isdigit() else clean


def quant_code(name):
    if name not in QUANT_CODES:
        raise ValueError(f"unsupported quant format {name!r}: have {', '.join(sorted(QUANT_CODES))}")
    return QUANT_CODES[name]


def waves_per_simd(vgprs):
    a = VGPR_GRANULE if vgprs <= 0 else (vgprs + VGPR_GRANULE - 1) // VGPR_GRANULE * VGPR_GRANULE
    return min(MAX_WAVES_PER_SIMD, VGPR_POOL // a)


def wave_slots(cus, vgprs):
    return cus * 2 * waves_per_simd(vgprs)


def cells_for(nbytes):
    return (int(nbytes) + CELL_PAYLOAD_BYTES - 1) // CELL_PAYLOAD_BYTES


def slot_bytes_for(nbytes):
    return ((cells_for(nbytes) * CELL_BYTES) + 4095) & ~4095


def channel_slot_bytes(nbytes):
    b = max(1, int(nbytes))
    tagged = slot_bytes_for(b)
    bulk = ((b + 128 + 4095) & ~4095)
    return max(tagged, bulk)


def filled(spec):
    spec = {"vgpr_budget": 80} | spec
    spec = {"waves": wave_slots(CARDS[spec["bus"]]["cus"], spec["vgpr_budget"]) // 8 * 8} | spec
    mats = spec["matrices"]
    auto_parts = {
        k: 1 if k == "H" else max(1, min(spec["waves"] // (r // 32), c // 1024)) if r // 32 <= spec["waves"] else 1
        for k, (r, c) in mats.items()
    }
    given = spec.get("parts") or {}
    return spec | {"parts": auto_parts | given}


def dense_plans(spec):
    spec = filled(spec)
    out = {}
    for k, (rows, cols) in spec["matrices"].items():
        parts = spec["parts"][k]
        if k == "H" and rows // 32 > spec["waves"]:
            out[k] = {"parts": 1, "per": 1, "sums": 1, "jobs": rows // 32}
            continue
        fits = [(rows // 32 * (parts // per), per) for per in range(1, parts + 1) if parts % per == 0 and rows // 32 * (parts // per) <= spec["waves"]]
        if not fits:
            if spec.get("allow_tiled"):
                out[k] = {"parts": 1, "per": 1, "sums": 1, "jobs": rows // 32}
                continue
            raise SystemExit(f"no plan for {rows}x{cols} in {spec['waves']} waves")
        jobs, per = max(fits)
        out[k] = {"parts": parts, "per": per, "sums": 1 if per == parts else parts, "jobs": jobs}
    return out


def check_dense(spec):
    if spec["bus"] not in CARDS:
        raise SystemExit(f"unknown card bus {spec['bus']}")
    spec = filled(spec)
    card = CARDS[spec["bus"]]
    waves, fit = spec["waves"], wave_slots(card["cus"], spec["vgpr_budget"])
    if waves > min(fit, card["slots"]):
        raise SystemExit(f"{waves} waves exceed the {min(fit, card['slots'])} slots of {card['name']} at {spec['vgpr_budget']} VGPRs")
    if waves % 8:
        raise SystemExit("waves run in groups of 8")
    b = spec["tokens"]
    if b % 4:
        raise SystemExit("tokens must be a multiple of 4")
    m = spec["matrices"]
    if not m:
        raise SystemExit("dense spec has no matrices")
    unknown = set(m) - set(DENSE_ORDER) - {"H"}
    if unknown:
        raise SystemExit(f"unknown dense matrices: {', '.join(sorted(unknown))}")
    for k, (r, c) in m.items():
        if r <= 0 or c <= 0 or r % 32 or c % 256:
            raise SystemExit(f"{k}: rows must be a positive multiple of 32 and columns of 256")
    order = [k for k in DENSE_ORDER if k in m]
    if order:
        if "A" in m and "O" in m and m["A"][0] < m["O"][1]:
            raise SystemExit("the dense chain A -> O does not close")
        if "O" in m and "F" in m and m["O"][0] != m["F"][1]:
            raise SystemExit("the dense chain O -> F does not close")
        if "F" in m and "D" in m and m["F"][0] != 2 * m["D"][1]:
            raise SystemExit("the dense chain F -> D does not close")
        if "D" in m and "A" in m and m["D"][0] != m["A"][1]:
            raise SystemExit("the dense chain D -> A does not close")
        if "A" not in m and "O" not in m and "F" in m and "D" in m and m["D"][0] != m["F"][1]:
            raise SystemExit("the dense chain F -> D -> F does not close")
        if "F" not in m and "D" not in m and "A" in m and "O" in m and m["O"][0] != m["A"][1]:
            raise SystemExit("the dense chain A -> O -> A does not close")
    if "H" in m:
        hidden = m["A"][1] if "A" in m else m["F"][1] if "F" in m else m["O"][0] if "O" in m else m["D"][0] if "D" in m else m["H"][1]
        if m["H"][1] != hidden:
            raise SystemExit("head columns do not match hidden size")
    return card, waves


def _dense_buffers(order, has_head):
    fields = ["head", "ph", "tab", "amax0", "amax"]
    for k in order:
        fields.append(f"o{k}")
    if has_head:
        fields.append("oH")
    for k in order:
        fields.append(f"y{k}")
    for k in order:
        fields.append(f"x{k}")
    return fields


def _dense_args_fields(order, has_head):
    if tuple(order) == DENSE_ORDER and not has_head:
        return list(DENSE_BUFFERS)
    return _dense_buffers(order, has_head)


def emit_dense(name, spec):
    spec = filled(spec)
    card, waves = check_dense(spec)
    b, layers, budget = spec["tokens"], spec["layers"], spec["vgpr_budget"]
    m = spec["matrices"]
    plan = dense_plans(spec)
    order = [k for k in DENSE_ORDER if k in m]
    has_head = "H" in m
    full_aofd = tuple(order) == DENSE_ORDER and not has_head
    phases = []
    for i, k in enumerate(order):
        rows, cols = m[k]
        p, n = plan[k], order[(i + 1) % len(order)]
        after = m[n][1]
        glu = k == "F" and rows == 2 * after
        scale = "a.amax0" if i == 0 else f"a.amax + (l * {len(order)} + {i - 1}) * B"
        phases.append({"name": f"gemv {k}", "fn": f"gemv{k}", "jobs": p["jobs"], "step": 8, "nap": 24, "tiled": False, "body": [
            "const Layer FORGE_AS4& L = ((const Layer FORGE_AS4*) a.tab)[l];",
            f"parts_job<{rows}, {cols}, {p['parts']}, {p['per']}, 1, B, {'true' if p['sums'] < p['parts'] else 'false'}>(L.w{k}, L.s{k}, a.x{k}, gs_of(a.x{k}, {cols}), a.o{k}, job);"]})
        phases.append({"name": f"sumq {k}", "fn": f"sumq{k}", "jobs": b, "step": 1, "nap": 2, "tiled": False, "body": [
            f"row_job<{rows}, {after}, {p['sums']}, B, {'true' if glu else 'false'}, {max(w for w in (1, 2, 3, 4) if p['sums'] % w == 0)}>(a.o{k}, {scale}, a.y{n}, a.amax + (l * {len(order)} + {i}) * B, a.x{n}, gs_of(a.x{n}, {after}), sd + 4, job);"]})
    if has_head:
        hrows, hcols = m["H"]
        hp = plan["H"]
        src_k = order[0] if order else "H"
        src_x = f"a.x{src_k}"
    buf_fields = _dense_args_fields(order, has_head)
    out = []
    w = out.append
    w("#pragma once")
    w("#include \"program.cuh\"")
    w(f"namespace forge::gen::{name} {{")
    w(f"constexpr int BUS = {spec['bus']}, CUS = {card['cus']}, B = {b}, VGPR_BUDGET = {budget}, WAVES = {waves}, NPH = {len(phases)}, MAXL = {layers};")
    w(f"static_assert(WAVES % 8 == 0 && WAVES <= wave_slots(CUS, VGPR_BUDGET) && WAVES <= {card['slots']});")
    for k, (r, _) in m.items():
        p = plan[k]
        w(f"constexpr int SUMS_{k} = {p['sums']};")
        if k == "H" or spec.get("allow_tiled"):
            w(f"static_assert({r} / 32 * ({p['parts']} / {p['per']}) == {p['jobs']});")
        else:
            w(f"static_assert({r} / 32 * ({p['parts']} / {p['per']}) == {p['jobs']} && {p['jobs']} <= WAVES);")
    w(f"constexpr u32 JOBS[NPH] = {{{', '.join(str(p['jobs']) for p in phases)}}};")
    w(f"constexpr const char* NAMES[NPH] = {{{', '.join(json.dumps(p['name']) for p in phases)}}};")
    mat_keys = order + (["H"] if has_head else [])
    w("struct Layer {")
    w(f"    const uint4 {', '.join('*w' + k for k in mat_keys)};")
    w(f"    const SO {', '.join('*s' + k for k in mat_keys)};")
    w("};")
    w("struct Args {")
    w("    ProgHead* head;")
    w("    PhaseWord* ph;")
    w("    const Layer* tab;")
    w("    const u32* amax0;")
    w("    u32* amax;")
    float_fields = [f"o{k}" for k in mat_keys] + [f"y{k}" for k in order]
    w(f"    float {', '.join('*' + f for f in float_fields)};")
    x_keys = order if order else ["H"]
    w(f"    u32 {', '.join('*x' + k for k in x_keys)};")
    w("    int layers;")
    w("};")
    w("FORGE_FI float* gs_of(u32* x, int cols) { return (float*) (x + (size_t) (cols / 4) * B); }")
    w("constexpr size_t x_bytes(int cols) { return (size_t) (cols / 4 + cols / 256) * B * 4; }")
    n_amax = max(1, len(order))
    w(f"constexpr size_t ctl_words(int layers) {{ return (sizeof(ProgHead) + (size_t) layers * NPH * sizeof(PhaseWord)) / 4 + (size_t) layers * {n_amax} * B; }}")
    w("inline void bind_ctl(Args& a, u32* ctl) {")
    w("    a.head = (ProgHead*) ctl;")
    w("    a.ph = (PhaseWord*) (ctl + sizeof(ProgHead) / 4);")
    w("    a.amax = ctl + (sizeof(ProgHead) + (size_t) a.layers * NPH * sizeof(PhaseWord)) / 4;")
    w("}")
    w("typedef const FORGE_AS4 Args KArgs;")
    for p in phases:
        w(f"static __device__ __attribute__((noinline, not_tail_called)) void {p['fn']}(KArgs* ka_, int l_, int job_{', LI* sd' if p['step'] == 1 else ''}) {{")
        w("    KArgs& a = *uni(ka_);")
        w("    const int l = rfl(l_), job = rfl(job_);")
        for line in p["body"]:
            w(f"    {line}")
        w("}")
    if full_aofd:
        ptr_fields = list(DENSE_BUFFERS)
    else:
        ptr_fields = ["head", "ph", "tab", "amax0", "amax"] + float_fields + [f"x{k}" for k in x_keys]
    pointers = ", ".join(f"decltype(Args::{field})" for field in ptr_fields)
    w(f"template <bool PROF> __global__ void __launch_bounds__(256) prog(Args, {pointers}) {{")
    w("    KArgs* const ka = (KArgs*) __builtin_amdgcn_kernarg_segment_ptr();")
    w("    __shared__ int lds[12];")
    w("    LI* const sd = (LI*) lds;")
    w("    const Seat seat = team_open(ka, sd);")
    w("    const int end = ka->layers;")
    w("#pragma nounroll")
    w("    for (int l = 0;; ++l) {")
    run = lambda p, l: f"[&](int job) {{ {p['fn']}(ka, {l}, job{', sd' if p['step'] == 1 else ''}); }}"
    for i, p in enumerate(phases):
        before = phases[i - 1]
        prev, back, first = (f"l * NPH + {i - 1}", "l", "") if i else ("l * NPH - 1", "l - 1", "l < end && ")
        w(f"        const u32 c{i} = {first}seat.takes<{-(-p['jobs'] // p['step'])}, CUS / 2>() ? team_claim<{p['step']}>(ka, l * NPH + {i}, sd) : ~0u;")
        w(f"        if ({'' if i else 'l > 0 && '}!team_pass<PROF, {before['jobs']}, {before['step']}, {before['nap']}>(ka, {prev}, sd, {run(before, back)})) return;")
        if i == 0:
            w("        if (l == end) return;")
        w(f"        team_work<PROF, {p['jobs']}, {p['step']}>(ka, l * NPH + {i}, sd, c{i}, {run(p, 'l')});")
    w("    }")
    w("}")
    if has_head:
        w("__global__ void __launch_bounds__(256) head_gemv(const uint4* wH, const SO* sH, const u32* xH, const float* gsH, float* oH, u32 job_off) {")
        w("    const int job = (int) (job_off + blockIdx.x * 8u + (threadIdx.x >> 5));")
        w(f"    if (job < {hp['jobs']}) parts_job<{hrows}, {hcols}, {hp['parts']}, {hp['per']}, 1, B, {'true' if hp['sums'] < hp['parts'] else 'false'}>(wH, sH, xH, gsH, oH, job);")
        w("}")
    w("inline void launch(const Args& a, hipStream_t st, bool prof = false) {")
    w("    walk_reset<256><<<16, 256, 0, st>>>((u32*) a.head, ctl_words(a.layers));")
    args = pointer_args(ptr_fields, "a")
    w(f"    if (prof) prog<true><<<WAVES / 8, 256, 0, st>>>(a, {args});")
    w(f"    else prog<false><<<WAVES / 8, 256, 0, st>>>(a, {args});")
    if has_head:
        w(f"    head_gemv<<<{(hp['jobs'] + 7) // 8}, 256, 0, st>>>(a.tab[0].wH, a.tab[0].sH, {src_x}, (float*) ({src_x} + (size_t) ({hcols} / 4) * B), a.oH, 0u);")
    w("}")
    w("}")
    if not full_aofd and not buf_fields:
        raise AssertionError("unreachable")
    return "\n".join(out) + "\n"


def check_moe(spec):
    card = CARDS[spec["bus"]]
    waves = spec["groups"] * 8
    if waves > min(card["slots"], wave_slots(card["cus"], spec["vgpr_budget"])):
        raise SystemExit(f"{waves} waves at {spec['vgpr_budget']} VGPRs do not fit {card['name']}")
    if spec["groups"] != card["cus"]:
        raise SystemExit("one group of 8 waves a compute unit")
    if not 1 <= spec["tokens"] <= 8:
        raise SystemExit("tokens must be 1 .. 8")
    f = spec["formats"]
    if f["expert_gate_up"] != "IQ4_XS" or f["expert_down"] != "Q4_K":
        raise SystemExit("routed experts are IQ4_XS and Q4_K")
    if spec.get("layer_visit") is not None:
        lv = spec["layer_visit"]
        if not lv or any(type(i) is not int or i < 0 for i in lv):
            raise SystemExit("layer_visit must be a nonempty list of non-negative integers")
    return card, waves


def emit_moe(name, spec):
    card, waves = check_moe(spec)
    ng, hid, f = spec["groups"], spec["hidden"], spec["formats"]
    layer_visit = spec.get("layer_visit")
    has_shared = bool(spec.get("shared", True))
    j_shared_expr = "EXPERT / 64" if has_shared else "0"
    jobs = {"qz": ng, "rec": spec["heads"], "out": ng, "gu": 0, "dn": hid // 64}
    out = []
    w = out.append
    w("#pragma once")
    w("#include \"rdna2_rows.cuh\"")
    w(f"namespace forge::gen::{name} {{")
    w("using namespace forge::rows;")
    w(f"constexpr int BUS = {spec['bus']}, CUS = {card['cus']}, T = {spec['tokens']}, NG = {ng}, WAVES = {waves}, VGPR_BUDGET = {spec['vgpr_budget']}, STRIDE = {MOE_STRIDE}, STOP = {MOE_STOP};")
    w("static_assert(WAVES == NG * 8 && WAVES <= wave_slots(CUS, VGPR_BUDGET));")
    w(f"constexpr int HIDDEN = {hid}, QKV = {spec['qkv']}, GATE = {spec['gate']}, INNER = {spec['inner']}, EXPERT = {spec['expert']}, J_SHARED = {j_shared_expr};")
    if layer_visit is not None:
        n_phys = spec.get("layers", max(layer_visit) + 1)
        if any(i >= n_phys for i in layer_visit):
            raise SystemExit("layer_visit index out of physical layer range")
        n_visits = len(layer_visit)
        kv_slots = list(range(n_visits))
        w(f"constexpr int N_PHYS_LAYERS = {n_phys}, N_VISITS = {n_visits}, N_KV_SLOTS = {len(kv_slots)};")
        w(f"constexpr int LAYER_VISIT[N_VISITS] = {{{', '.join(str(i) for i in layer_visit)}}};")
        w(f"constexpr int KV_SLOT[N_VISITS] = {{{', '.join(str(i) for i in kv_slots)}}};")
        w("constexpr int phys_of(int visit) { return LAYER_VISIT[visit]; }")
        w("constexpr int kv_slot_of(int visit) { return KV_SLOT[visit]; }")
    w("enum : int { " + ", ".join(f"S_{k.upper()} = {v}" for k, v in MOE_SLOTS.items()) + " };")
    w("constexpr u32 " + ", ".join(f"J_{k.upper()} = {v}" for k, v in jobs.items()) + ";")
    w(f"typedef Slabs<{f['mixer']}, T, QKV, GATE, HIDDEN, J_QZ> SlabsQZ;")
    w(f"typedef Slabs<{f['out']}, T, HIDDEN, 0, INNER, J_OUT> SlabsOut;")
    w("constexpr int ROW_WORDS = kGroupHead + (SlabsQZ::LDS_WORDS > 1024 ? SlabsQZ::LDS_WORDS : 1024);")
    w("static_assert(SlabsOut::LDS_WORDS <= SlabsQZ::LDS_WORDS && 8 * 32 * T <= 1024);")
    w(f"constexpr size_t EXPERT_UP = matrix_bytes({f['expert_gate_up']}, EXPERT, HIDDEN), EXPERT_DOWN = 2 * EXPERT_UP, EXPERT_BYTES = EXPERT_DOWN + matrix_bytes({f['expert_down']}, HIDDEN, EXPERT);")
    w("struct Layer {")
    w("    const uint8_t *wqkv, *wz, *wout, *shg, *shu, *shd;")
    w("    const Q81 *x0, *x1, *yq;")
    w("    Q81 *hqs, *hq;")
    w("    float *qkv, *z, *bo, *acc;")
    w("    const uint4* plan;")
    w("    const float *w, *sg;")
    w("};")
    w("struct Args {")
    w("    PhaseWord* ph;")
    w("    const Layer* tab;")
    w("    const void* rec;")
    w("    int l0, l1;")
    w("};")
    w("typedef const FORGE_AS4 Args KArgs;")
    w("#define FORGE_PHASE_FN static __device__ __attribute__((noinline, minsize, not_tail_called))")
    w("#define FORGE_PHASE_ARGS KArgs *ka_, int l_, int job_, int prev_, u32 want_, LF *l3")
    if layer_visit is not None:
        w("#define FORGE_PHASE_IN KArgs* const ka = uni(ka_); const int l = rfl(l_), phys = phys_of(l), job0 = rfl(job_), prev = rfl(prev_); const u32 want = (u32) rfl((int) want_); const Layer FORGE_AS4& L = ((const Layer FORGE_AS4*) ka->tab)[phys]; LI* const sd = (LI*) l3; float* const lds = (float*) l3 + kGroupHead; const auto gate = [&]() __attribute__((always_inline)) { return group_gate<STOP>(ka, prev, want, sd); }")
    else:
        w("#define FORGE_PHASE_IN KArgs* const ka = uni(ka_); const int l = rfl(l_), job0 = rfl(job_), prev = rfl(prev_); const u32 want = (u32) rfl((int) want_); const Layer FORGE_AS4& L = ((const Layer FORGE_AS4*) ka->tab)[l]; LI* const sd = (LI*) l3; float* const lds = (float*) l3 + kGroupHead; const auto gate = [&]() __attribute__((always_inline)) { return group_gate<STOP>(ka, prev, want, sd); }")
    w("template <class Rec, bool PROF> FORGE_PHASE_FN int p_qz(FORGE_PHASE_ARGS) {")
    w("    FORGE_PHASE_IN;")
    w(f"    return slab_rows_job<{f['mixer']}, T, QKV, GATE, HIDDEN, J_QZ>(L.wqkv, L.wz, L.x0, L.qkv, L.z, job0, lds, gate);")
    w("}")
    w("template <class Rec, bool PROF> FORGE_PHASE_FN int p_out(FORGE_PHASE_ARGS) {")
    w("    FORGE_PHASE_IN;")
    w(f"    return slab_rows_job<{f['out']}, T, HIDDEN, 0, INNER, J_OUT>(L.wout, nullptr, L.yq, L.bo, nullptr, job0, lds, gate);")
    w("}")
    w("template <class Rec, bool PROF> FORGE_PHASE_FN int p_gu(FORGE_PHASE_ARGS) {")
    w("    FORGE_PHASE_IN;")
    w("    const int step = l * STRIDE + S_GU;")
    w("    int job = job0;")
    w("    bool shut = true;")
    w("#pragma nounroll")
    w("    for (;;) {")
    w("        int nj = 0;")
    if has_shared:
        w("        if (job < J_SHARED) {")
        w("            const auto once = [&]() __attribute__((always_inline)) {")
        w("                int c = G_PASS;")
        w("                if (shut) c = gate();")
        w("                shut = false;")
        w("                if (c == G_PASS) nj = group_ask(ka, step);")
        w("                return c;")
        w("            };")
        w(f"            if (const int c = shared_gate_up_job<{f['shared']}, T, EXPERT, HIDDEN>(L.shg, L.shu, L.x1, L.hqs, job, lds, once); c != G_PASS) return c;")
        w("        } else {")
        w("            if (shut)")
        w("                if (const int c = gate(); c != G_PASS) return c;")
        w("            shut = false;")
        w("            if (job >= (int) sld4(ka->ph + step).z) return G_PASS;")
        w("            nj = group_ask(ka, step);")
        w("            expert_gate_up_job<EXPERT, HIDDEN>(L.plan, (u32) EXPERT_UP, L.x1, L.hq, job - J_SHARED, lds);")
        w("        }")
    else:
        w("        if (shut)")
        w("            if (const int c = gate(); c != G_PASS) return c;")
        w("        shut = false;")
        w("        if (job >= (int) sld4(ka->ph + step).z) return G_PASS;")
        w("        nj = group_ask(ka, step);")
        w("        expert_gate_up_job<EXPERT, HIDDEN>(L.plan, (u32) EXPERT_UP, L.x1, L.hq, job, lds);")
    w("        group_done<PROF>(ka, step);")
    w("        job = group_cast(nj, sd);")
    w("    }")
    w("}")
    w("template <class Rec, bool PROF> FORGE_PHASE_FN int p_dn(FORGE_PHASE_ARGS) {")
    w("    FORGE_PHASE_IN;")
    w(f"    return down_job<{f['shared_down']}, T, HIDDEN, EXPERT>(L.shd, L.plan, L.w, L.sg, L.hqs, L.hq, L.acc, (u32) EXPERT_DOWN, job0, lds, gate);")
    w("}")
    if layer_visit is not None:
        w("template <class Rec, bool PROF> FORGE_FI int p_rec(FORGE_PHASE_ARGS) { (void) want_; return Rec::template run<T>(ka_->rec, kv_slot_of(l_) * STRIDE + S_REC, job_, prev_ < 0, l3); }")
    else:
        w("template <class Rec, bool PROF> FORGE_FI int p_rec(FORGE_PHASE_ARGS) { (void) want_; return Rec::template run<T>(ka_->rec, l_ * STRIDE + S_REC, job_, prev_ < 0, l3); }")
    pointers = ", ".join("void*" for _ in QWEN_BUFFERS)
    args = pointer_args(QWEN_BUFFERS, "q")
    for prog, seq in MOE_PROGRAMS.items():
        n = len(seq)
        w(f"template <class Rec, bool PROF> __global__ void __launch_bounds__(256) __attribute__((minsize)) prog_{prog}(Args, PhaseWord*, const Layer*, const void*, {pointers}) {{")
        w(f"    alignas(16) __shared__ float lds[{'Rec::LDS_WORDS > ROW_WORDS ? Rec::LDS_WORDS : ROW_WORDS' if 'rec' in seq else 'ROW_WORDS'}];")
        w("    KArgs* const ka = (KArgs*) __builtin_amdgcn_kernarg_segment_ptr();")
        w("    LF* const l3 = (LF*) lds;")
        w("    LI* const sd = (LI*) lds;")
        w("    const int l0 = ka->l0, l1 = ka->l1;")
        if "rec" in seq:
            w("    Rec::open(l3);")
        w(f"    int j = group_cast(group_ask(ka, l0 * STRIDE + S_{seq[0].upper()}), sd);")
        w("#pragma nounroll")
        w("    for (int l = l0; l < l1; ++l) {")
        for i, k in enumerate(seq):
            pv = seq[i - 1]
            K, V = k.upper(), pv.upper()
            w("        {")
            w(f"            const int step = l * STRIDE + S_{K};")
            if i == 0:
                w(f"            const int prev = l == l0 ? -1 : (l - 1) * STRIDE + S_{V}, pl = l - 1;")
            else:
                w(f"            const int prev = l * STRIDE + S_{V}, pl = l;")
            if i == n - 1:
                w("            const bool last = l + 1 == l1;")
                w(f"            const int held = last ? 0 : group_ask(ka, (l + 1) * STRIDE + S_{seq[0].upper()});")
            else:
                w("            constexpr bool last = false;")
                w(f"            const int held = group_ask(ka, l * STRIDE + S_{seq[i + 1].upper()});")
            w("#pragma nounroll")
            w("            for (;;) {")
            if k != "gu":
                w(f"                if (j >= (int) J_{K}) break;")
            w(f"                const int c = rfl(p_{k}<Rec, PROF>(ka, l, j, prev, J_{V}, l3));")
            w("                if (c == G_PASS) {")
            if k != "gu":
                w("                    group_done<PROF>(ka, step);")
            w("                    if (!last) break;")
            w("                    j = group_cast(group_ask(ka, step), sd);")
            w("                    continue;")
            w("                }")
            w("                if (c == G_DEAD) return;")
            w("                const int o = group_cast(group_ask(ka, prev), sd);")
            if pv == "gu":
                w(f"                if (rfl(p_{pv}<Rec, PROF>(ka, pl, o, -1, 0u, l3)) != G_PASS) return;")
            else:
                w(f"                if (o < (int) J_{V}) {{")
                w(f"                    if (rfl(p_{pv}<Rec, PROF>(ka, pl, o, -1, 0u, l3)) != G_PASS) return;")
                w("                    group_done<PROF>(ka, prev);")
                w("                }")
            w("            }")
            w("            if (last) return;")
            w("            j = group_cast(held, sd);")
            w("        }")
        w("    }")
        w("}")
        w(f"template <class Rec, class Q> inline void launch_{prog}(const Args& a, const Q& q, hipStream_t st, bool prof = false) {{")
        w(f"    if (prof) prog_{prog}<Rec, true><<<NG, 256, 0, st>>>(a, a.ph, a.tab, a.rec, {args});")
        w(f"    else prog_{prog}<Rec, false><<<NG, 256, 0, st>>>(a, a.ph, a.tab, a.rec, {args});")
        w("}")
    w("#undef FORGE_PHASE_IN")
    w("#undef FORGE_PHASE_ARGS")
    w("}")
    return "\n".join(out) + "\n"


def _load_ir_dict(ir):
    if ir is None:
        return None
    if isinstance(ir, dict):
        if "kinds" in ir:
            return ir
        return _ir_from_spec_dict(ir)
    if hasattr(ir, "layers") and hasattr(ir, "layer_visit"):
        root = pathlib.Path(__file__).resolve().parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import model_ir as M
        return M.dump(ir)
    path = pathlib.Path(ir)
    data = json.loads(path.read_text(encoding="utf-8"))
    if "kinds" in data:
        return data
    return _ir_from_spec_dict(data)


def _ir_from_spec_dict(spec):
    root = pathlib.Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import model_ir as M
    return M.dump(M.load(spec))


def _first_op(ops, op_name):
    return next((o for o in ops if isinstance(o, dict) and o.get("op") == op_name), None)


def _extract_ir_meta(ir_dict, plan):
    model = plan["model"]
    hidden = int(model["hidden"])
    vocab = int(model["vocab"])
    n_phys = int(model["layers"])
    layer_visit = [int(i) for i in (model.get("layer_visit") or list(range(n_phys)))]
    meta = {
        "hidden": hidden,
        "vocab": vocab,
        "context": int(model.get("context", 0)),
        "n_phys": n_phys,
        "layer_visit": layer_visit,
        "k": int(model.get("k", 1)),
        "mixer_kinds": [0] * n_phys,
        "attn_q_rows": hidden,
        "attn_proj_rows": hidden,
        "attn_out_cols": hidden,
        "attn_heads": 1,
        "kv_heads": 1,
        "head_dim": hidden,
        "ffn_rows": 0,
        "ffn_gated": True,
        "has_experts": "pool" in plan,
        "experts_per_layer": 0,
        "top_k": 0,
        "expert_hid": 0,
        "expert_gated": True,
        "has_shared": False,
        "shared_rows": 0,
        "has_recurrence": False,
        "rec_in_rows": 0,
        "rec_gate_rows": 0,
        "rec_out_cols": 0,
        "formats": {
            "attn": "Q4_K" if "pool" in plan else "INT4_G256",
            "out": "Q4_K" if "pool" in plan else "INT4_G256",
            "ffn": "Q4_K" if "pool" in plan else "INT4_G256",
            "router": "Q8_0",
            "expert_up": "IQ4_XS",
            "expert_down": "Q4_K",
            "shared": "Q4_K",
            "head": "Q6_K" if "pool" in plan else "INT4_G256",
        },
    }
    if ir_dict is not None:
        kinds = ir_dict["kinds"]
        order = ir_dict["order"]
        for idx, lname in enumerate(order):
            ops = kinds[lname]
            if _first_op(ops, "Recurrence") is not None:
                meta["mixer_kinds"][idx] = 1
                meta["has_recurrence"] = True
        for lname, ops in kinds.items():
            att = _first_op(ops, "Attention")
            if att is not None:
                meta["attn_heads"] = int(att["q_heads"])
                meta["kv_heads"] = int(att["kv_heads"])
                meta["head_dim"] = int(att["key_dim"])
                meta["attn_proj_rows"] = sum(int(m["rows"]) for m in att["proj"])
                meta["attn_q_rows"] = int(att["out"]["cols"])
                meta["attn_out_cols"] = int(att["out"]["cols"])
                meta["formats"]["attn"] = att["proj"][0]["quant"]
                meta["formats"]["out"] = att["out"]["quant"]
            rec = _first_op(ops, "Recurrence")
            if rec is not None:
                meta["has_recurrence"] = True
                meta["rec_in_rows"] = int(rec["proj"][0]["rows"])
                meta["rec_gate_rows"] = int(rec["proj"][1]["rows"]) if len(rec["proj"]) > 1 else 0
                meta["rec_out_cols"] = int(rec["out"]["cols"])
                meta["formats"]["attn"] = rec["proj"][0]["quant"]
                meta["formats"]["out"] = rec["out"]["quant"]
            ffn = _first_op(ops, "FeedForward")
            if ffn is not None:
                meta["ffn_rows"] = int(ffn["down"]["cols"])
                meta["ffn_gated"] = len(ffn["up"]) == 2
                meta["formats"]["ffn"] = ffn["up"][0]["quant"]
            rtr = _first_op(ops, "Router")
            if rtr is not None:
                meta["experts_per_layer"] = int(rtr["experts"])
                meta["top_k"] = int(rtr["top_k"])
                meta["formats"]["router"] = rtr["proj"]["quant"]
            exp = _first_op(ops, "Experts")
            if exp is not None:
                meta["has_experts"] = True
                meta["experts_per_layer"] = int(exp["count"])
                meta["top_k"] = int(exp["top_k"])
                meta["expert_hid"] = int(exp["down"]["cols"])
                meta["expert_gated"] = len(exp["up"]) == 2
                meta["formats"]["expert_up"] = exp["up"][0]["quant"]
                meta["formats"]["expert_down"] = exp["down"]["quant"]
                sh = exp.get("shared")
                if sh is not None:
                    meta["has_shared"] = True
                    meta["shared_rows"] = int(sh["down"]["cols"])
                    meta["formats"]["shared"] = sh["up"][0]["quant"]
        head_op = ir_dict.get("head")
        if head_op and head_op.get("proj"):
            meta["formats"]["head"] = head_op["proj"]["quant"]
    else:
        dec = plan["decode"]
        place = dec["placement"]
        ffn_map = place.get("ffn", {})
        if "ffn" in ffn_map:
            meta["ffn_rows"] = sum(int(v) for v in ffn_map["ffn"].values())
        if "shared" in ffn_map:
            meta["has_shared"] = True
            meta["shared_rows"] = sum(int(v) for v in ffn_map["shared"].values())
        launch_list = []
        for entries in dec.get("launches", {}).values():
            launch_list.extend(entries)
        for s in dec.get("slices", {}).values():
            mats = s.get("matrices", {})
            if "A" in mats:
                meta["attn_proj_rows"] = max(meta["attn_proj_rows"], int(mats["A"][0]))
            if "O" in mats:
                meta["attn_out_cols"] = max(meta["attn_out_cols"], int(mats["O"][1]))
        for e in launch_list:
            mname = e.get("matrix", "")
            if mname == "rec.in":
                meta["has_recurrence"] = True
                meta["rec_in_rows"] = int(e["rows"])
            elif mname == "rec.gate":
                meta["has_recurrence"] = True
                meta["rec_gate_rows"] = int(e["rows"])
            elif mname == "rec.out":
                meta["has_recurrence"] = True
                meta["rec_out_cols"] = int(e["cols"])
            elif mname == "router":
                meta["experts_per_layer"] = int(e["rows"])
            elif mname == "shared.down":
                meta["has_shared"] = True
                meta["shared_rows"] = int(e["cols"])
            elif mname == "attn.out":
                meta["attn_out_cols"] = max(meta["attn_out_cols"], int(e["cols"]))
            elif mname.startswith("attn.q"):
                meta["attn_proj_rows"] = max(meta["attn_proj_rows"], int(e["rows"]))
        if meta["has_experts"] and not meta["experts_per_layer"]:
            pool = plan["pool"]
            ev_phys = {layer_visit[v] for v in pool["expert_visits"]}
            if ev_phys:
                meta["experts_per_layer"] = int(pool["experts"]) // len(ev_phys)
        if meta["has_experts"] and not meta["expert_hid"]:
            meta["expert_hid"] = max(32, (hidden // 2 + 31) // 32 * 32)
        if meta["has_experts"] and not meta["top_k"]:
            meta["top_k"] = 8
        if meta["has_recurrence"]:
            meta["mixer_kinds"] = [1] * n_phys
    return meta


def slices_from_plan(plan, ir=None):
    ir_dict = _load_ir_dict(ir)
    meta = _extract_ir_meta(ir_dict, plan)
    dec = plan["decode"]
    hub = int(dec["hub"])
    cards = [int(b) for b in dec["cards"]]
    tokens = max(4, (int(dec.get("rows", 16)) + 3) // 4 * 4)
    n_visits = len(meta["layer_visit"])
    place = dec["placement"]
    heads_map = place.get("heads") or {}
    split_out = set(place.get("split_out") or ())
    ffn_split = (place.get("ffn") or {}).get("ffn") or {}
    head_split = place.get("head") or {}
    existing = dec.get("slices") or {}
    out = {}
    for bus in cards:
        key = f"bus{bus}"
        mats = {}
        if key in existing:
            mats.update({k: [int(v[0]), int(v[1])] for k, v in existing[key]["matrices"].items()})
        else:
            if heads_map:
                mix_name, hdict = next(iter(heads_map.items()))
                bh = int(hdict.get(str(bus), hdict.get(bus, 0)))
                tot_h = sum(int(v) for v in hdict.values())
                if bh > 0 and tot_h > 0:
                    kv_share = max(1, (bh * meta["kv_heads"] + tot_h - 1) // tot_h)
                    q_extra = max(0, meta["attn_proj_rows"] - 2 * meta["kv_heads"] * meta["head_dim"])
                    a_rows = q_extra * bh // tot_h + 2 * kv_share * meta["head_dim"]
                    mats["A"] = [a_rows, meta["hidden"]]
                    if mix_name in split_out:
                        mats["O"] = [meta["hidden"], meta["attn_out_cols"] * bh // tot_h]
                    elif bus == hub:
                        mats["O"] = [meta["hidden"], meta["attn_out_cols"]]
            elif bus == hub and meta["attn_proj_rows"] and meta["attn_out_cols"] and not meta["has_experts"]:
                mats["A"] = [meta["attn_proj_rows"], meta["hidden"]]
                mats["O"] = [meta["hidden"], meta["attn_out_cols"]]
            f_rows = int(ffn_split.get(str(bus), ffn_split.get(bus, 0)))
            if f_rows > 0:
                mult = 2 if meta["ffn_gated"] else 1
                mats["F"] = [f_rows * mult, meta["hidden"]]
                mats["D"] = [meta["hidden"], f_rows]
        h_rows = int(head_split.get(str(bus), head_split.get(bus, 0)))
        if h_rows > 0:
            mats["H"] = [h_rows, meta["hidden"]]
        if not mats:
            continue
        card_info = CARDS[bus]
        waves = wave_slots(card_info["cus"], 80) // 8 * 8
        out[key] = {
            "kind": "dense",
            "bus": bus,
            "tokens": tokens,
            "vgpr_budget": 80,
            "waves": waves,
            "layers": n_visits,
            "matrices": mats,
        }
    return out


def _norm_edge(e):
    nbytes = int(e["bytes"])
    is_p2p = e.get("path") == "p2p"
    mode = "kModeBulkPeer" if (is_p2p and nbytes > TAGGED_LIMIT_BYTES) else "kModeTagged"
    wire_words = (nbytes + 3) // 4
    cells = cells_for(nbytes)
    slot_bytes = channel_slot_bytes(nbytes)
    return {
        "src_bus": int(e["from"]),
        "dst_bus": int(e["to"]),
        "bytes": nbytes,
        "wire_words": wire_words,
        "cells": cells,
        "slot_bytes": slot_bytes,
        "path": "kP2p" if is_p2p else "kRam",
        "mode": mode,
        "duplex": bool(e.get("duplex", False)),
        "ddr4_immune": bool(e.get("ddr4_immune", False)),
    }


def _emit_edge_rows(edges):
    lines = []
    for e in edges:
        lines.append(
            f"    {{{e['src_bus']}, {e['dst_bus']}, {e['bytes']}u, {e['wire_words']}u, {e['cells']}u, "
            f"(size_t){e['slot_bytes']}ull, Path::{e['path']}, tp::{e['mode']}, "
            f"{'true' if e['duplex'] else 'false'}, {'true' if e['ddr4_immune'] else 'false'}}},"
        )
    return lines


def _emit_quant_helpers(w):
    w("template <int FMT> constexpr size_t q_row_bytes(int cols) {")
    w("    return FMT == 100 ? (size_t) cols * 4u : FMT == 101 || FMT == 102 ? (size_t) cols * 2u : FMT == 4 ? (size_t) (cols / 32) * 18u : FMT == 8 ? (size_t) (cols / 32) * 34u : FMT == 201 ? (size_t) (cols / 32) * 17u : FMT == 200 ? (size_t) ((cols + 255) / 256) * 66u : (size_t) ((cols + 255) / 256) * (FMT == 13 ? 176u : FMT == 14 ? 210u : FMT == 23 ? 136u : 144u);")
    w("}")
    w("FORGE_FI float q_half(u32 bits) { return (float) __builtin_bit_cast(_Float16, (uint16_t) bits); }")
    w("FORGE_FI u32 q_u16(Gptr<const uint8_t> p, size_t off) { return (u32) p[off] | ((u32) p[off + 1] << 8); }")
    w("FORGE_FI int q_iq4_val(u32 nib) {")
    w("    const u32 c = nib & 15u;")
    w("    const u32 v = __builtin_amdgcn_perm(0x091522cfu, 0x40529881u, c) ^ __builtin_amdgcn_perm(0x8ea6ba35u, 0x26190dfeu, c ^ 8u);")
    w("    return (int) (int8_t) (v & 255u);")
    w("}")
    w("template <int FMT> FORGE_FI float q_dot_row(Gptr<const uint8_t> row, Gptr<const float> x, int cols, int lane) {")
    w("    float acc = 0.f;")
    w("    const int nsub = cols / 32;")
    w("    if constexpr (FMT == 100) {")
    w("        const Gptr<const float> wf = (Gptr<const float>) row;")
    w("#pragma nounroll")
    w("        for (int c = lane; c < cols; c += 32) acc = fmaf(wf[c], x[c], acc);")
    w("    } else if constexpr (FMT == 101) {")
    w("        const Gptr<const _Float16> wh = (Gptr<const _Float16>) row;")
    w("#pragma nounroll")
    w("        for (int c = lane; c < cols; c += 32) acc = fmaf((float) wh[c], x[c], acc);")
    w("    } else if constexpr (FMT == 102) {")
    w("#pragma nounroll")
    w("        for (int c = lane; c < cols; c += 32) {")
    w("            const u32 bits = q_u16(row, (size_t) c * 2u) << 16;")
    w("            acc = fmaf(__builtin_bit_cast(float, bits), x[c], acc);")
    w("        }")
    w("    } else if constexpr (FMT == 4) {")
    w("#pragma nounroll")
    w("        for (int s = 0; s < nsub; ++s) {")
    w("            const Gptr<const uint8_t> blk = row + (size_t) s * 18u;")
    w("            const float d = q_half(q_u16(blk, 0));")
    w("            const u32 byte = (u32) blk[2 + (lane & 15)];")
    w("            const int qv = (int) ((byte >> (4 * (lane >> 4))) & 15u) - 8;")
    w("            acc = fmaf(d * (float) qv, x[s * 32 + lane], acc);")
    w("        }")
    w("    } else if constexpr (FMT == 8) {")
    w("#pragma nounroll")
    w("        for (int s = 0; s < nsub; ++s) {")
    w("            const Gptr<const uint8_t> blk = row + (size_t) s * 34u;")
    w("            const float d = q_half(q_u16(blk, 0));")
    w("            const int8_t qv = (int8_t) blk[2 + lane];")
    w("            acc = fmaf(d * (float) qv, x[s * 32 + lane], acc);")
    w("        }")
    w("    } else if constexpr (FMT == 12 || FMT == 13) {")
    w("        constexpr size_t bb = FMT == 13 ? 176u : 144u;")
    w("#pragma nounroll")
    w("        for (int s = 0; s < nsub; ++s) {")
    w("            const int sb = s >> 3, j = s & 7;")
    w("            const Gptr<const uint8_t> blk = row + (size_t) sb * bb;")
    w("            const float d = q_half(q_u16(blk, 0));")
    w("            const float dmin = q_half(q_u16(blk, 2));")
    w("            const Gptr<const uint8_t> scb = blk + 4;")
    w("            const int sc = j < 4 ? (int) (scb[j] & 63u) : (int) ((scb[j + 4] & 15u) | ((scb[j - 4] >> 6) << 4));")
    w("            const int mn = j < 4 ? (int) (scb[j + 4] & 63u) : (int) ((scb[j + 4] >> 4) | ((scb[j] >> 6) << 4));")
    w("            const Gptr<const uint8_t> qs = blk + (FMT == 13 ? 48u : 16u) + (size_t) (j >> 1) * 32u;")
    w("            u32 qv = (qs[lane] >> (4 * (j & 1))) & 15u;")
    w("            if constexpr (FMT == 13) qv |= ((blk[16 + lane] >> j) & 1u) << 4;")
    w("            const float val = d * (float) sc * (float) qv - dmin * (float) mn;")
    w("            acc = fmaf(val, x[s * 32 + lane], acc);")
    w("        }")
    w("    } else if constexpr (FMT == 23) {")
    w("#pragma nounroll")
    w("        for (int s = 0; s < nsub; ++s) {")
    w("            const int sb = s >> 3, j = s & 7;")
    w("            const Gptr<const uint8_t> blk = row + (size_t) sb * 136u;")
    w("            const float d = q_half(q_u16(blk, 0));")
    w("            const u32 sh = q_u16(blk, 2);")
    w("            const u32 sl = (u32) blk[4 + (j >> 1)];")
    w("            const int ls = (int) (((sl >> (4 * (j & 1))) & 15u) | (((sh >> (2 * j)) & 3u) << 4)) - 32;")
    w("            const u32 qbyte = blk[8 + (size_t) j * 16u + (lane & 15)];")
    w("            const int qv = q_iq4_val((qbyte >> (4 * (lane >> 4))) & 15u);")
    w("            acc = fmaf(d * (float) ls * (float) qv, x[s * 32 + lane], acc);")
    w("        }")
    w("    } else if constexpr (FMT == 14) {")
    w("#pragma nounroll")
    w("        for (int s = 0; s < nsub; ++s) {")
    w("            const int sb = s >> 3, j = s & 7;")
    w("            const Gptr<const uint8_t> blk = row + (size_t) sb * 210u;")
    w("            const int half_id = j >> 2, sub4 = j & 3;")
    w("            const Gptr<const uint8_t> ql = blk + (size_t) half_id * 64u + (size_t) (sub4 & 1) * 32u;")
    w("            const Gptr<const uint8_t> qh = blk + 128u + (size_t) half_id * 32u;")
    w("            const int sc_idx = half_id * 8 + sub4 * 2 + (lane >> 4);")
    w("            const int8_t sc = (int8_t) blk[192 + sc_idx];")
    w("            const float d = q_half(q_u16(blk, 208));")
    w("            const u32 lo = (sub4 >> 1) ? ((u32) ql[lane] >> 4) : ((u32) ql[lane] & 15u);")
    w("            const u32 hi = ((u32) qh[lane] >> (2 * sub4)) & 3u;")
    w("            const int qv = (int) (lo | (hi << 4)) - 32;")
    w("            acc = fmaf(d * (float) sc * (float) qv, x[s * 32 + lane], acc);")
    w("        }")
    w("    } else if constexpr (FMT == 200) {")
    w("#pragma nounroll")
    w("        for (int s = 0; s < nsub; ++s) {")
    w("            const int sb = s >> 3, j = s & 7;")
    w("            const Gptr<const uint8_t> blk = row + (size_t) sb * 66u;")
    w("            const float d = q_half(q_u16(blk, 64));")
    w("            const u32 byte = (u32) blk[(size_t) j * 8u + (lane >> 2)];")
    w("            const u32 code = (byte >> (2 * (lane & 3))) & 3u;")
    w("            const float tv = code == 1u ? 1.f : (code == 2u ? -1.f : 0.f);")
    w("            acc = fmaf(d * tv, x[s * 32 + lane], acc);")
    w("        }")
    w("    } else if constexpr (FMT == 201) {")
    w("#pragma nounroll")
    w("        for (int s = 0; s < nsub; ++s) {")
    w("            const Gptr<const uint8_t> blk = row + (size_t) s * 17u;")
    w("            const float d = __builtin_bit_cast(float, ((u32) blk[0]) << 23);")
    w("            const u32 byte = (u32) blk[1 + (lane >> 1)];")
    w("            const u32 nib = (byte >> (4 * (lane & 1))) & 15u;")
    w("            const u32 mag = nib & 7u;")
    w("            const float mv = mag == 0u ? 0.f : mag == 1u ? 0.5f : mag == 2u ? 1.f : mag == 3u ? 1.5f : mag == 4u ? 2.f : mag == 5u ? 3.f : mag == 6u ? 4.f : 6.f;")
    w("            const float sv = (nib & 8u) ? -mv : mv;")
    w("            acc = fmaf(d * sv, x[s * 32 + lane], acc);")
    w("        }")
    w("    }")
    w("    return wsum32(acc);")
    w("}")


def _emit_transport_kernels(w):
    w("FORGE_FI u32 wait_word_eq(tp::V* p, tp::V* rx_stop, tp::V* tx_stop, u32 tag) {")
    w("    const u64 t0 = tp::rtc();")
    w("    for (u32 i = 0; i < tp::kWait.polls; ++i) {")
    w("        if (tp::ldv(p) == tag) return 0u;")
    w("        if ((i & 63u) == 63u) {")
    w("            if (tp::ldv(rx_stop) != 0u) return 1u;")
    w("            if (tp::rtc() - t0 > tp::kWait.ticks) { tp::stv(tx_stop, 1u); FENCE; return 2u; }")
    w("        }")
    w("        __builtin_amdgcn_s_sleep(1);")
    w("    }")
    w("    tp::stv(tx_stop, 1u); FENCE;")
    w("    return 2u;")
    w("}")
    w("FORGE_FI u32 wait_cell_eq(tp::V* cell, tp::V* rx_stop, tp::V* tx_stop, u32 tag, tp::v4& got) {")
    w("    const u64 t0 = tp::rtc();")
    w("    for (u32 i = 0; i < tp::kWait.polls; ++i) {")
    w("        got = tp::ld4(cell);")
    w("        if (got.w == tag) return 0u;")
    w("        if ((i & 63u) == 63u) {")
    w("            if (tp::ldv(rx_stop) != 0u) return 1u;")
    w("            if (tp::rtc() - t0 > tp::kWait.ticks) { tp::stv(tx_stop, 1u); FENCE; return 2u; }")
    w("        }")
    w("        __builtin_amdgcn_s_sleep(1);")
    w("    }")
    w("    tp::stv(tx_stop, 1u); FENCE;")
    w("    return 2u;")
    w("}")
    w("FORGE_FI void peer_send_tagged_impl(Gptr<const u32> src, tp::Tx tx, tp::Tx tap_word, u32 bytes, u32 tag, u64 handoff) {")
    w("    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;")
    w("    const u32 words = (bytes + 3u) >> 2, cells = (bytes + 11u) / 12u;")
    w("    if (tid == 0 && handoff != 0ull) tp::tap_before(tap_word, handoff, tag);")
    w("#pragma nounroll")
    w("    for (u32 c = tid; c < cells; c += stride) {")
    w("        const u32 w0 = c * 3u;")
    w("        const tp::v4 pack = {w0 < words ? src[w0] : 0u, w0 + 1u < words ? src[w0 + 1u] : 0u, w0 + 2u < words ? src[w0 + 2u] : 0u, tag};")
    w("        (tx + (size_t) c * 4u).store(pack);")
    w("    }")
    w("    FENCE;")
    w("}")
    w("FORGE_FI u32 peer_recv_tagged_impl(tp::V* rx, tp::V* rx_stop, tp::V* tx_stop, Gptr<u32> dst, u32 bytes, u32 tag) {")
    w("    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;")
    w("    const u32 words = (bytes + 3u) >> 2, cells = (bytes + 11u) / 12u;")
    w("    u32 rc = 0u;")
    w("#pragma nounroll")
    w("    for (u32 c = tid; c < cells; c += stride) {")
    w("        tp::v4 got{};")
    w("        const u32 err = wait_cell_eq(rx + (size_t) c * 4u, rx_stop, tx_stop, tag, got);")
    w("        if (err != 0u) { rc = err; break; }")
    w("        const u32 w0 = c * 3u;")
    w("        if (w0 < words) dst[w0] = got.x;")
    w("        if (w0 + 1u < words) dst[w0 + 1u] = got.y;")
    w("        if (w0 + 2u < words) dst[w0 + 2u] = got.z;")
    w("    }")
    w("    return rc;")
    w("}")
    w("FORGE_FI void peer_send_bulk_impl(Gptr<const u32> src, tp::Tx tx, tp::Tx tap_word, u32 bytes, u32 flag_off, u32 tag, u64 handoff) {")
    w("    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;")
    w("    const u32 words = (bytes + 3u) >> 2, n4 = words >> 2;")
    w("    if (tid == 0 && handoff != 0ull) tp::tap_before(tap_word, handoff, tag);")
    w("#pragma nounroll")
    w("    for (u32 i = tid; i < n4; i += stride) {")
    w("        const u32 o = i * 4u;")
    w("        (tx + (size_t) o).store(tp::v4{src[o], src[o + 1u], src[o + 2u], src[o + 3u]});")
    w("    }")
    w("#pragma nounroll")
    w("    for (u32 o = n4 * 4u + tid; o < words; o += stride) (tx + (size_t) o).store(src[o]);")
    w("    FENCE;")
    w("    __builtin_amdgcn_s_barrier();")
    w("    if (threadIdx.x == 0 && blockIdx.x == 0) { (tx + (size_t) flag_off).store(tag); FENCE; }")
    w("}")
    w("FORGE_FI u32 peer_recv_bulk_impl(tp::V* rx, tp::V* rx_stop, tp::V* tx_stop, Gptr<u32> dst, u32 bytes, u32 flag_off, u32 tag, FORGE_AS3 u32* flag_lds) {")
    w("    if (threadIdx.x == 0) flag_lds[0] = wait_word_eq(rx + (size_t) flag_off, rx_stop, tx_stop, tag);")
    w("    asm volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");")
    w("    __builtin_amdgcn_s_barrier();")
    w("    const u32 rc = flag_lds[0];")
    w("    if (rc != 0u) return rc;")
    w("    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;")
    w("    const u32 words = (bytes + 3u) >> 2, n4 = words >> 2;")
    w("#pragma nounroll")
    w("    for (u32 i = tid; i < n4; i += stride) {")
    w("        const u32 o = i * 4u;")
    w("        const tp::v4 v = tp::ld4(rx + (size_t) o);")
    w("        dst[o] = v.x; dst[o + 1u] = v.y; dst[o + 2u] = v.z; dst[o + 3u] = v.w;")
    w("    }")
    w("#pragma nounroll")
    w("    for (u32 o = n4 * 4u + tid; o < words; o += stride) dst[o] = tp::ldv(rx + (size_t) o);")
    w("    return 0u;")
    w("}")
    w("__global__ void __launch_bounds__(256) peer_send_tagged(const u32* src, tp::V* tx, tp::V* tx_stop, tp::V* tap_word, u32 bytes, u32 tag, u32 handoff_lo, u32 handoff_hi) {")
    w("    (void) tx_stop;")
    w("    peer_send_tagged_impl((Gptr<const u32>) src, tp::Tx(tx), tp::Tx(tap_word), bytes, tag, ((u64) handoff_hi << 32) | handoff_lo);")
    w("}")
    w("__global__ void __launch_bounds__(256) peer_recv_tagged(tp::V* rx, tp::V* rx_stop, tp::V* tx_stop, u32* dst, u32 bytes, u32 tag, u32* status) {")
    w("    const u32 rc = peer_recv_tagged_impl(rx, rx_stop, tx_stop, (Gptr<u32>) dst, bytes, tag);")
    w("    if (rc != 0u) ((Gptr<u32>) status)[0] = rc;")
    w("    else if (blockIdx.x == 0 && threadIdx.x == 0) ((Gptr<u32>) status)[0] = 0u;")
    w("}")
    w("__global__ void __launch_bounds__(256) peer_send_bulk(const u32* src, tp::V* tx, tp::V* tx_stop, tp::V* tap_word, u32 bytes, u32 flag_off, u32 tag, u32 handoff_lo, u32 handoff_hi) {")
    w("    (void) tx_stop;")
    w("    peer_send_bulk_impl((Gptr<const u32>) src, tp::Tx(tx), tp::Tx(tap_word), bytes, flag_off, tag, ((u64) handoff_hi << 32) | handoff_lo);")
    w("}")
    w("__global__ void __launch_bounds__(256) peer_recv_bulk(tp::V* rx, tp::V* rx_stop, tp::V* tx_stop, u32* dst, u32 bytes, u32 flag_off, u32 tag, u32* status) {")
    w("    __shared__ u32 flag_lds[1];")
    w("    const u32 rc = peer_recv_bulk_impl(rx, rx_stop, tx_stop, (Gptr<u32>) dst, bytes, flag_off, tag, (FORGE_AS3 u32*) flag_lds);")
    w("    if (blockIdx.x == 0 && threadIdx.x == 0) ((Gptr<u32>) status)[0] = rc;")
    w("}")
    w("template <tp::Mode MODE> __global__ void __launch_bounds__(256) peer_relay_swap(const u32* src, u32* dst, tp::V* rx, tp::V* tx, tp::V* rx_stop, tp::V* tx_stop, tp::V* tap_word, u32 send_bytes, u32 recv_bytes, u32 flag_off, u32 tag, u32 handoff_lo, u32 handoff_hi, u32* status) {")
    w("    __shared__ u32 flag_lds[1];")
    w("    const u64 handoff = ((u64) handoff_hi << 32) | handoff_lo;")
    w("    u32 rc = 0u;")
    w("    if constexpr (MODE == tp::kModeBulkPeer) {")
    w("        peer_send_bulk_impl((Gptr<const u32>) src, tp::Tx(tx), tp::Tx(tap_word), send_bytes, flag_off, tag, handoff);")
    w("        rc = peer_recv_bulk_impl(rx, rx_stop, tx_stop, (Gptr<u32>) dst, recv_bytes, flag_off, tag, (FORGE_AS3 u32*) flag_lds);")
    w("    } else {")
    w("        peer_send_tagged_impl((Gptr<const u32>) src, tp::Tx(tx), tp::Tx(tap_word), send_bytes, tag, handoff);")
    w("        rc = peer_recv_tagged_impl(rx, rx_stop, tx_stop, (Gptr<u32>) dst, recv_bytes, tag);")
    w("    }")
    w("    if (rc != 0u) ((Gptr<u32>) status)[0] = rc;")
    w("    else if (blockIdx.x == 0 && threadIdx.x == 0) ((Gptr<u32>) status)[0] = 0u;")
    w("}")
    w("inline void launch_edge_send(const EdgeDesc& e, const u32* src, const tp::Endpoint& ep, u32 tag, u64 handoff, hipStream_t st) {")
    w("    const u32 lo = (u32) handoff, hi = (u32) (handoff >> 32);")
    w("    if (e.mode == tp::kModeBulkPeer) {")
    w("        const u32 end = (u32) (((e.slot_bytes + 4095) & ~(size_t) 4095) / 4);")
    w("        peer_send_bulk<<<1, 256, 0, st>>>(src, ep.tx.argument(), ep.tx_stop.argument(), ep.tap_word.argument(), e.bytes, end - 32u, tag, lo, hi);")
    w("    } else {")
    w("        peer_send_tagged<<<1, 256, 0, st>>>(src, ep.tx.argument(), ep.tx_stop.argument(), ep.tap_word.argument(), e.bytes, tag, lo, hi);")
    w("    }")
    w("}")
    w("inline void launch_edge_recv(const EdgeDesc& e, const tp::Endpoint& ep, u32* dst, u32 tag, u32* status, hipStream_t st) {")
    w("    if (e.mode == tp::kModeBulkPeer) {")
    w("        const u32 end = (u32) (((e.slot_bytes + 4095) & ~(size_t) 4095) / 4);")
    w("        peer_recv_bulk<<<1, 256, 0, st>>>(ep.rx, ep.rx_stop, ep.tx_stop.argument(), dst, e.bytes, end - 32u, tag, status);")
    w("    } else {")
    w("        peer_recv_tagged<<<1, 256, 0, st>>>(ep.rx, ep.rx_stop, ep.tx_stop.argument(), dst, e.bytes, tag, status);")
    w("    }")
    w("}")
    w("inline void launch_edge_swap(const EdgeDesc& e, const u32* src, u32* dst, const tp::Endpoint& ep, u32 recv_bytes, u32 tag, u64 handoff, u32* status, hipStream_t st) {")
    w("    const u32 lo = (u32) handoff, hi = (u32) (handoff >> 32);")
    w("    const u32 end = (u32) (((e.slot_bytes + 4095) & ~(size_t) 4095) / 4);")
    w("    if (e.mode == tp::kModeBulkPeer) {")
    w("        peer_relay_swap<tp::kModeBulkPeer><<<1, 256, 0, st>>>(src, dst, ep.rx, ep.tx.argument(), ep.rx_stop, ep.tx_stop.argument(), ep.tap_word.argument(), e.bytes, recv_bytes, end - 32u, tag, lo, hi, status);")
    w("    } else {")
    w("        peer_relay_swap<tp::kModeTagged><<<1, 256, 0, st>>>(src, dst, ep.rx, ep.tx.argument(), ep.rx_stop, ep.tx_stop.argument(), ep.tap_word.argument(), e.bytes, recv_bytes, end - 32u, tag, lo, hi, status);")
    w("    }")
    w("}")


def emit_plan(plan, ir=None, name=None):
    ir_dict = _load_ir_dict(ir)
    meta = _extract_ir_meta(ir_dict, plan)
    dec = plan["decode"]
    cards = [int(b) for b in dec["cards"]]
    for b in cards:
        if b not in CARDS:
            raise ValueError(f"unknown card bus {b}")
    hub = int(dec["hub"])
    hub_idx = cards.index(hub)
    rows = int(dec.get("rows", 1))
    b_dense = max(4, (rows + 3) // 4 * 4)
    n_phys = meta["n_phys"]
    layer_visit = meta["layer_visit"]
    n_visits = len(layer_visit)
    if not layer_visit or any(v < 0 or v >= n_phys for v in layer_visit):
        raise ValueError("layer_visit references an invalid physical layer index")
    kv_slots = list(range(n_visits))
    visit_counts = [0] * n_phys
    for v in layer_visit:
        visit_counts[v] += 1
    is_looped = len(set(layer_visit)) < len(layer_visit)
    place = dec["placement"]
    ffn_split_raw = (place.get("ffn") or {}).get("ffn") or {}
    shared_split_raw = (place.get("ffn") or {}).get("shared") or {}
    head_split_raw = place.get("head") or {}
    heads_map = place.get("heads") or {}
    split_out = list(place.get("split_out") or [])
    aside_map = dict(place.get("aside") or {})
    ffn_rows_by_card = [int(ffn_split_raw.get(str(b), ffn_split_raw.get(b, 0))) for b in cards]
    shared_rows_by_card = [
        int(shared_split_raw.get(str(b), shared_split_raw.get(b, 0)))
        if shared_split_raw
        else (meta["shared_rows"] if (meta["has_shared"] and b == hub) else 0)
        for b in cards
    ]
    head_rows_by_card = [int(head_split_raw.get(str(b), head_split_raw.get(b, 0))) for b in cards]
    has_ffn = any(r > 0 for r in ffn_rows_by_card)
    has_head = any(r > 0 for r in head_rows_by_card)
    has_experts = meta["has_experts"]
    pool = plan.get("pool") or {}
    expert_slots_map = {int(c["bus"]): int(c["slots"]) for c in pool.get("cards", [])}
    expert_slots_by_card = [expert_slots_map.get(b, 0) for b in cards]
    expert_visits = [int(v) for v in pool.get("expert_visits", [])]
    expert_visit_phys = [layer_visit[v] for v in expert_visits]
    decode_edges = [_norm_edge(e) for e in dec.get("edges", [])]
    prefill_edges = [_norm_edge(e) for e in (plan.get("prefill") or {}).get("edges", [])]
    all_pairs = {}
    for e in decode_edges + prefill_edges:
        pair = (min(e["src_bus"], e["dst_bus"]), max(e["src_bus"], e["dst_bus"]))
        all_pairs[pair] = max(all_pairs.get(pair, 0), e["slot_bytes"])
    pair_list = sorted(all_pairs.items())
    ns = c_ident(name or plan["model"]["name"])
    fmts = meta["formats"]
    out = []
    w = out.append
    w("#pragma once")
    w("#ifndef FORGE_LANES")
    w("#include \"program.cuh\"")
    w("#include \"transport.cuh\"")
    w("#ifndef FORGE_AS3")
    w("#define FORGE_AS3 __attribute__((address_space(3)))")
    w("#endif")
    w("#else")
    w("#include <hip/hip_runtime.h>")
    w("#include <cstddef>")
    w("#include <cstdint>")
    w("#include <cmath>")
    w("#endif")
    w(f"namespace forge::gen::plan_{ns} {{")
    w("#ifdef FORGE_LANES")
    w("using u32 = uint32_t;")
    w("using u64 = uint64_t;")
    w("#ifndef FORGE_FI")
    w("#define FORGE_FI inline")
    w("#endif")
    w("template <class T> using Gptr = T*;")
    w("inline float silu(float g) { return g / (1.0f + std::exp(-g)); }")
    w("inline float xlanef_xor(float v, int m) {")
    w("    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 + m, 0xf, 0xf, false));")
    w("}")
    w("inline float wsum32(float v) {")
    w("    v += xlanef_xor(v, 1);")
    w("    v += xlanef_xor(v, 2);")
    w("    v += xlanef_xor(v, 4);")
    w("    v += xlanef_xor(v, 8);")
    w("    return v + __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));")
    w("}")
    w("namespace tp {")
    w("enum Mode { kModeTagged, kModeBulkPeer };")
    w("constexpr size_t kTaggedLimit = 32 * 1024;")
    w("constexpr u32 cells_for(size_t bytes) { return (u32) ((bytes + 11u) / 12u); }")
    w("constexpr size_t slot_bytes_for(size_t bytes) { return ((size_t) cells_for(bytes) * 16u + 4095u) & ~(size_t) 4095u; }")
    w("constexpr Mode mode_for(size_t bytes, bool direct) { return direct && bytes > kTaggedLimit ? kModeBulkPeer : kModeTagged; }")
    w("}")
    w("#endif")
    w(f"constexpr int N_CARDS = {len(cards)}, HUB_BUS = {hub}, HUB_IDX = {hub_idx}, B_ROWS = {rows}, B_DENSE = {b_dense};")
    w(f"constexpr int HIDDEN = {meta['hidden']}, VOCAB = {meta['vocab']}, CONTEXT = {meta['context']};")
    w(f"constexpr int CARDS[N_CARDS] = {{{', '.join(str(b) for b in cards)}}};")
    w(f"constexpr int CUS[N_CARDS] = {{{', '.join(str(CARDS[b]['cus']) for b in cards)}}};")
    w(f"constexpr int WAVES_80[N_CARDS] = {{{', '.join(str(wave_slots(CARDS[b]['cus'], 80) // 8 * 8) for b in cards)}}};")
    w(f"constexpr int N_PHYS_LAYERS = {n_phys}, N_VISITS = {n_visits}, N_KV_SLOTS = {len(kv_slots)}, LOOP_K = {meta['k']};")
    w(f"constexpr bool IS_LOOPED = {'true' if is_looped else 'false'};")
    w(f"constexpr bool HAS_FFN = {'true' if has_ffn else 'false'}, HAS_HEAD = {'true' if has_head else 'false'}, HAS_EXPERTS = {'true' if has_experts else 'false'}, HAS_SHARED = {'true' if meta['has_shared'] else 'false'}, HAS_RECURRENCE = {'true' if meta['has_recurrence'] else 'false'};")
    tier_info = plan.get("tier")
    if tier_info:
        w(f"constexpr int TIER = {int(tier_info['number'])}, VRAM_LAYERS = {int(tier_info['vram_layers'])}, RAM_LAYERS = {int(tier_info['ram_layers'])}, NVME_LAYERS = {int(tier_info['nvme_layers'])};")
        w(f"constexpr bool KEEP_L0 = {'true' if tier_info['keep_l0']['enabled'] else 'false'}, WIRE_12B = {'true' if tier_info['wire12b']['enabled'] else 'false'}, KV_OFFLOADED = {'true' if tier_info['kv_offloaded'] else 'false'};")
    w(f"constexpr u32 TAGS_PER_VISIT = {TAGS_PER_VISIT}u;")
    w(f"constexpr int LAYER_VISIT[N_VISITS] = {{{', '.join(str(v) for v in layer_visit)}}};")
    w(f"constexpr int KV_SLOT[N_VISITS] = {{{', '.join(str(v) for v in kv_slots)}}};")
    w(f"constexpr int VISIT_COUNT[N_PHYS_LAYERS] = {{{', '.join(str(v) for v in visit_counts)}}};")
    w(f"constexpr int MIXER_KIND[N_PHYS_LAYERS] = {{{', '.join(str(v) for v in meta['mixer_kinds'])}}};")
    w("constexpr int phys_of(int visit) { return LAYER_VISIT[visit]; }")
    w("constexpr int kv_slot_of(int visit) { return KV_SLOT[visit]; }")
    w("constexpr bool check_visit_map() {")
    w("    for (int v = 0; v < N_VISITS; ++v) {")
    w("        if (LAYER_VISIT[v] < 0 || LAYER_VISIT[v] >= N_PHYS_LAYERS) return false;")
    w("        if (KV_SLOT[v] < 0 || KV_SLOT[v] >= N_KV_SLOTS) return false;")
    w("        for (int u = v + 1; u < N_VISITS; ++u) if (KV_SLOT[u] == KV_SLOT[v]) return false;")
    w("    }")
    w("    return true;")
    w("}")
    w("static_assert(check_visit_map());")
    w("static_assert(N_KV_SLOTS >= N_VISITS);")
    w("static_assert(TAGS_PER_VISIT >= 8u);")
    if has_ffn:
        w(f"constexpr int FFN_TOTAL_ROWS = {sum(ffn_rows_by_card)};")
        w(f"constexpr int FFN_ROWS[N_CARDS] = {{{', '.join(str(r) for r in ffn_rows_by_card)}}};")
        w(f"constexpr bool FFN_GATED = {'true' if meta['ffn_gated'] else 'false'};")
        w("static_assert(" + " + ".join(f"FFN_ROWS[{i}]" for i in range(len(cards))) + " == FFN_TOTAL_ROWS);")
    if has_head:
        w(f"constexpr int HEAD_ROWS[N_CARDS] = {{{', '.join(str(r) for r in head_rows_by_card)}}};")
        w("static_assert(" + " + ".join(f"HEAD_ROWS[{i}]" for i in range(len(cards))) + " == VOCAB);")
    if heads_map:
        first_hmap = next(iter(heads_map.values()))
        heads_by_card = [int(first_hmap.get(str(b), first_hmap.get(b, 0))) for b in cards]
        w(f"constexpr int HEADS_BY_CARD[N_CARDS] = {{{', '.join(str(h) for h in heads_by_card)}}};")
        w(f"constexpr int SPLIT_OUT_COUNT = {len(split_out)};")
    if aside_map:
        aside_items = sorted(aside_map.items())
        w(f"constexpr int N_ASIDE = {len(aside_items)};")
        w(f"constexpr int ASIDE_BUS[N_ASIDE] = {{{', '.join(str(int(b)) for _, b in aside_items)}}};")
        w(f"constexpr const char* ASIDE_NAME[N_ASIDE] = {{{', '.join(json.dumps(k) for k, _ in aside_items)}}};")
    if has_experts:
        n_ev = len(expert_visits)
        exp_total = int(pool.get("experts", 0))
        ram_slots = int((pool.get("ram_slots") or [0])[0])
        ssd_slots = int(pool.get("ssd", 0))
        w(f"constexpr int EXPERTS_PER_LAYER = {meta['experts_per_layer']}, TOP_K = {meta['top_k']}, EXPERT_HID = {meta['expert_hid']}, EXPERT_TOTAL_SLOTS = {exp_total};")
        w(f"constexpr int EXPERT_SLOTS[N_CARDS] = {{{', '.join(str(s) for s in expert_slots_by_card)}}};")
        w(f"constexpr int SHARED_ROWS[N_CARDS] = {{{', '.join(str(r) for r in shared_rows_by_card)}}};")
        w(f"constexpr int N_EXPERT_VISITS = {max(1, n_ev)};")
        ev_vals = expert_visits if expert_visits else [0]
        evp_vals = expert_visit_phys if expert_visit_phys else [0]
        w(f"constexpr int EXPERT_VISITS[N_EXPERT_VISITS] = {{{', '.join(str(v) for v in ev_vals)}}};")
        w(f"constexpr int EXPERT_VISIT_PHYS[N_EXPERT_VISITS] = {{{', '.join(str(v) for v in evp_vals)}}};")
        w(f"constexpr bool EXPERT_GATED = {'true' if meta['expert_gated'] else 'false'};")
        w(f"constexpr size_t EXPERT_BYTES = (size_t) {int(pool.get('expert_bytes', 0))}ull;")
        if ram_slots == 0 and ssd_slots == 0 and exp_total > 0:
            w("static_assert(" + " + ".join(f"EXPERT_SLOTS[{i}]" for i in range(len(cards))) + " == EXPERT_TOTAL_SLOTS);")
        w(f"constexpr int FMT_ROUTER = {quant_code(fmts['router'])}, FMT_EXPERT_UP = {quant_code(fmts['expert_up'])}, FMT_EXPERT_DOWN = {quant_code(fmts['expert_down'])};")
        if meta["has_shared"]:
            w(f"constexpr int FMT_SHARED = {quant_code(fmts['shared'])};")
    w(f"constexpr int FMT_HEAD = {quant_code(fmts['head'])};")
    w("enum class Path : int { kRam = 0, kP2p = 1 };")
    w("struct EdgeDesc {")
    w("    int src_bus, dst_bus;")
    w("    u32 bytes, wire_words, cells;")
    w("    size_t slot_bytes;")
    w("    Path path;")
    w("    tp::Mode mode;")
    w("    bool duplex, ddr4_immune;")
    w("};")
    w(f"constexpr int N_DECODE_EDGES = {len(decode_edges)}, N_PREFILL_EDGES = {len(prefill_edges)};")
    if decode_edges:
        w("constexpr EdgeDesc DECODE_EDGES[N_DECODE_EDGES] = {")
        out.extend(_emit_edge_rows(decode_edges))
        w("};")
    if prefill_edges:
        w("constexpr EdgeDesc PREFILL_EDGES[N_PREFILL_EDGES] = {")
        out.extend(_emit_edge_rows(prefill_edges))
        w("};")
    w("constexpr bool check_edges() {")
    if decode_edges:
        w("    for (int i = 0; i < N_DECODE_EDGES; ++i) {")
        w("        const EdgeDesc& e = DECODE_EDGES[i];")
        w("        if (e.mode != tp::mode_for(e.bytes, e.path == Path::kP2p)) return false;")
        w("        if (e.cells != tp::cells_for(e.bytes) || e.slot_bytes < tp::slot_bytes_for(e.bytes)) return false;")
        w("        const size_t end = ((e.slot_bytes + 4095) & ~(size_t) 4095) / 4;")
        w("        if (e.mode == tp::kModeBulkPeer && end < (size_t) e.wire_words + 32) return false;")
        w("    }")
    if prefill_edges:
        w("    for (int i = 0; i < N_PREFILL_EDGES; ++i) {")
        w("        const EdgeDesc& e = PREFILL_EDGES[i];")
        w("        if (e.mode != tp::mode_for(e.bytes, e.path == Path::kP2p)) return false;")
        w("        if (e.cells != tp::cells_for(e.bytes) || e.slot_bytes < tp::slot_bytes_for(e.bytes)) return false;")
        w("        const size_t end = ((e.slot_bytes + 4095) & ~(size_t) 4095) / 4;")
        w("        if (e.mode == tp::kModeBulkPeer && end < (size_t) e.wire_words + 32) return false;")
        w("    }")
    w("    return true;")
    w("}")
    w("static_assert(check_edges());")
    w(f"constexpr int N_CHANNELS = {len(pair_list)};")
    if pair_list:
        w("struct ChannelSpec { int bus_a, bus_b; size_t slot_bytes; };")
        w("constexpr ChannelSpec CHANNELS[N_CHANNELS] = {")
        for (ba, bb), sb in pair_list:
            w(f"    {{{ba}, {bb}, (size_t){sb}ull}},")
        w("};")
    _emit_quant_helpers(w)
    w("#ifndef FORGE_LANES")
    _emit_transport_kernels(w)
    w("#endif")
    w("__global__ void __launch_bounds__(256) reduce_add_2(float* dst, const float* s0, const float* s1, u32 count) {")
    w("    const Gptr<const float> a = (Gptr<const float>) s0, b = (Gptr<const float>) s1;")
    w("    const Gptr<float> o = (Gptr<float>) dst;")
    w("    for (u32 i = blockIdx.x * 256u + threadIdx.x; i < count; i += gridDim.x * 256u) o[i] = a[i] + b[i];")
    w("}")
    w("__global__ void __launch_bounds__(256) reduce_add_3(float* dst, const float* s0, const float* s1, const float* s2, u32 count) {")
    w("    const Gptr<const float> a = (Gptr<const float>) s0, b = (Gptr<const float>) s1, c = (Gptr<const float>) s2;")
    w("    const Gptr<float> o = (Gptr<float>) dst;")
    w("    for (u32 i = blockIdx.x * 256u + threadIdx.x; i < count; i += gridDim.x * 256u) o[i] = a[i] + b[i] + c[i];")
    w("}")
    w("#ifndef FORGE_LANES")
    w("template <int ROWS, int COLS, int P, int PER, int B> __global__ void __launch_bounds__(256) dense_gemv(const uint4* w, const SO* so, const u32* x, const float* gs, float* out, u32 job_off) {")
    w("    const int j = (int) (job_off + blockIdx.x * 8u + (threadIdx.x >> 5));")
    w("    if (j < (ROWS / 32) * (P / PER)) parts_job<ROWS, COLS, P, PER, 1, B, false>(w, so, x, gs, out, j);")
    w("}")
    w("template <int ROWS, int COLS, int P, int B, bool SWIGLU, int WIDE> __global__ void __launch_bounds__(256) dense_sumq(const float* src, const u32* amax_in, float* y, u32* amax_out, u32* x, float* gs) {")
    w("    __shared__ int lds[12];")
    w("    row_job<ROWS, COLS, P, B, SWIGLU, WIDE>(src, amax_in, y, amax_out, x, gs, (LI*) lds + 4, (int) blockIdx.x);")
    w("}")
    w("#endif")
    w("template <int FMT, int ROWS, int COLS, int B> __global__ void __launch_bounds__(256) q_mat_gemv(const uint8_t* w, const float* x, float* out, u32 row_off) {")
    w("    const int row = (int) (row_off + blockIdx.x * 8u + (threadIdx.x >> 5)), lane = threadIdx.x & 31;")
    w("    if (row >= ROWS) return;")
    w("    const Gptr<const uint8_t> base = (Gptr<const uint8_t>) w;")
    w("    const Gptr<const float> xf = (Gptr<const float>) x;")
    w("    const Gptr<float> of = (Gptr<float>) out;")
    w("    constexpr size_t rb = q_row_bytes<FMT>(COLS);")
    w("    const Gptr<const uint8_t> wr = base + (size_t) row * rb;")
    w("#pragma nounroll")
    w("    for (int t = 0; t < B; ++t) {")
    w("        const float v = q_dot_row<FMT>(wr, xf + (size_t) t * COLS, COLS, lane);")
    w("        if (lane == 0) of[(size_t) t * ROWS + (u32) row] = v;")
    w("    }")
    w("}")
    emitted_insts = set()
    def emit_inst(line):
        if line not in emitted_insts:
            emitted_insts.add(line)
            w("#ifndef FORGE_LANES")
            w(line)
            w("#endif")
    if heads_map:
        first_hmap = next(iter(heads_map.values()))
        heads_by_card = [int(first_hmap.get(str(b), first_hmap.get(b, 0))) for b in cards]
        for idx, (bus, bh) in enumerate(zip(cards, heads_by_card)):
            if bh <= 0:
                continue
            tot_h = sum(heads_by_card)
            kv_share = max(1, (bh * meta["kv_heads"] + tot_h - 1) // tot_h)
            q_extra = max(0, meta["attn_proj_rows"] - 2 * meta["kv_heads"] * meta["head_dim"])
            a_rows = q_extra * bh // tot_h + 2 * kv_share * meta["head_dim"]
            o_cols = meta["attn_out_cols"] * bh // tot_h if split_out else (meta["attn_out_cols"] if bus == hub else 0)
            if fmts["attn"] == "INT4_G256" and a_rows % 32 == 0 and meta["hidden"] % 256 == 0:
                w("#ifndef FORGE_LANES")
                emit_inst(f"template __global__ void dense_gemv<{a_rows}, {meta['hidden']}, 1, 1, {b_dense}>(const uint4*, const SO*, const u32*, const float*, float*, u32);")
                if o_cols > 0 and o_cols % 256 == 0:
                    emit_inst(f"template __global__ void dense_gemv<{meta['hidden']}, {o_cols}, 1, 1, {b_dense}>(const uint4*, const SO*, const u32*, const float*, float*, u32);")
                w("#endif")
            else:
                ac = quant_code(fmts["attn"])
                oc = quant_code(fmts["out"])
                emit_inst(f"template __global__ void q_mat_gemv<{ac}, {a_rows}, {meta['hidden']}, {b_dense}>(const uint8_t*, const float*, float*, u32);")
                if o_cols > 0:
                    emit_inst(f"template __global__ void q_mat_gemv<{oc}, {meta['hidden']}, {o_cols}, {b_dense}>(const uint8_t*, const float*, float*, u32);")
    elif not has_ffn and meta["attn_proj_rows"] > 0 and meta["attn_out_cols"] > 0 and not meta["has_recurrence"]:
        ac = quant_code(fmts["attn"])
        oc = quant_code(fmts["out"])
        if ac != 1:
            emit_inst(f"template __global__ void q_mat_gemv<{ac}, {meta['attn_proj_rows']}, {meta['hidden']}, {rows}>(const uint8_t*, const float*, float*, u32);")
        if oc != 1:
            emit_inst(f"template __global__ void q_mat_gemv<{oc}, {meta['hidden']}, {meta['attn_out_cols']}, {rows}>(const uint8_t*, const float*, float*, u32);")
    if aside_map and meta["rec_gate_rows"] > 0:
        gc = quant_code(fmts["attn"])
        if gc != 1:
            emit_inst(f"template __global__ void q_mat_gemv<{gc}, {meta['rec_gate_rows']}, {meta['hidden']}, {rows}>(const uint8_t*, const float*, float*, u32);")
    if has_ffn:
        for idx, (bus, fr) in enumerate(zip(cards, ffn_rows_by_card)):
            if fr <= 0:
                continue
            if fmts["ffn"] == "INT4_G256":
                if fr % 256 != 0:
                    raise ValueError(f"card {bus} INT4_G256 FFN split {fr} must be a multiple of 256")
                up_rows = fr * (2 if meta["ffn_gated"] else 1)
                w("#ifndef FORGE_LANES")
                emit_inst(f"template __global__ void dense_gemv<{up_rows}, {meta['hidden']}, 1, 1, {b_dense}>(const uint4*, const SO*, const u32*, const float*, float*, u32);")
                emit_inst(f"template __global__ void dense_sumq<{up_rows}, {fr}, 1, {b_dense}, {'true' if meta['ffn_gated'] else 'false'}, 1>(const float*, const u32*, float*, u32*, u32*, float*);")
                emit_inst(f"template __global__ void dense_gemv<{meta['hidden']}, {fr}, 1, 1, {b_dense}>(const uint4*, const SO*, const u32*, const float*, float*, u32);")
                w("#endif")
            else:
                fc = quant_code(fmts["ffn"])
                up_rows = fr * (2 if meta["ffn_gated"] else 1)
                emit_inst(f"template __global__ void q_mat_gemv<{fc}, {up_rows}, {meta['hidden']}, {b_dense}>(const uint8_t*, const float*, float*, u32);")
                emit_inst(f"template __global__ void q_mat_gemv<{fc}, {meta['hidden']}, {fr}, {b_dense}>(const uint8_t*, const float*, float*, u32);")
    if has_head:
        hc = quant_code(fmts["head"])
        for idx, (bus, hr) in enumerate(zip(cards, head_rows_by_card)):
            if hr <= 0:
                continue
            if hc == 1:
                if hr % 32 != 0:
                    raise ValueError(f"card {bus} INT4_G256 head split {hr} must be a multiple of 32")
                w("#ifndef FORGE_LANES")
                emit_inst(f"template __global__ void dense_gemv<{hr}, {meta['hidden']}, 1, 1, {b_dense}>(const uint4*, const SO*, const u32*, const float*, float*, u32);")
                w("#endif")
            else:
                emit_inst(f"template __global__ void q_mat_gemv<{hc}, {hr}, {meta['hidden']}, {b_dense}>(const uint8_t*, const float*, float*, u32);")
    if has_experts:
        if meta["expert_hid"] % 32 != 0 or meta["hidden"] % 32 != 0:
            raise ValueError("expert_hid and hidden must be multiples of 32")
        rc = quant_code(fmts["router"])
        uc = quant_code(fmts["expert_up"])
        dc = quant_code(fmts["expert_down"])
        w("template <int FMT, int HID, int EHID, bool GATED> __global__ void __launch_bounds__(256) moe_expert_gate_up(const uint8_t* w_gate, const uint8_t* w_up, const float* x, float* h_out, int phys_layer, int visit_idx, int kv_slot) {")
        w("    (void) phys_layer; (void) visit_idx; (void) kv_slot;")
        w("    const int row = (int) (blockIdx.x * 8u + (threadIdx.x >> 5)), lane = threadIdx.x & 31;")
        w("    if (row >= EHID) return;")
        w("    constexpr size_t rb = q_row_bytes<FMT>(HID);")
        w("    const Gptr<const uint8_t> wg = (Gptr<const uint8_t>) w_gate + (size_t) row * rb;")
        w("    const Gptr<const float> xf = (Gptr<const float>) x;")
        w("    const float g = q_dot_row<FMT>(wg, xf, HID, lane);")
        w("    float v = silu(g);")
        w("    if constexpr (GATED) {")
        w("        const Gptr<const uint8_t> wu = (Gptr<const uint8_t>) w_up + (size_t) row * rb;")
        w("        v *= q_dot_row<FMT>(wu, xf, HID, lane);")
        w("    }")
        w("    if (lane == 0) ((Gptr<float>) h_out)[row] = v;")
        w("}")
        w("template <int FMT, int HID, int EHID> __global__ void __launch_bounds__(256) moe_expert_down_acc(const uint8_t* w_down, const float* h_in, float* partial, float weight, int phys_layer, int visit_idx, int kv_slot) {")
        w("    (void) phys_layer; (void) visit_idx; (void) kv_slot;")
        w("    const int row = (int) (blockIdx.x * 8u + (threadIdx.x >> 5)), lane = threadIdx.x & 31;")
        w("    if (row >= HID) return;")
        w("    constexpr size_t rb = q_row_bytes<FMT>(EHID);")
        w("    const Gptr<const uint8_t> wd = (Gptr<const uint8_t>) w_down + (size_t) row * rb;")
        w("    const float y = q_dot_row<FMT>(wd, (Gptr<const float>) h_in, EHID, lane);")
        w("    if (lane == 0) ((Gptr<float>) partial)[row] += y * weight;")
        w("}")
        emit_inst(f"template __global__ void q_mat_gemv<{rc}, {meta['experts_per_layer']}, {meta['hidden']}, {rows}>(const uint8_t*, const float*, float*, u32);")
        emit_inst(f"template __global__ void moe_expert_gate_up<{uc}, {meta['hidden']}, {meta['expert_hid']}, {'true' if meta['expert_gated'] else 'false'}>(const uint8_t*, const uint8_t*, const float*, float*, int, int, int);")
        emit_inst(f"template __global__ void moe_expert_down_acc<{dc}, {meta['hidden']}, {meta['expert_hid']}>(const uint8_t*, const float*, float*, float, int, int, int);")
        if meta["has_shared"]:
            sc = quant_code(fmts["shared"])
            sh_rows = meta["shared_rows"]
            emit_inst(f"template __global__ void moe_expert_gate_up<{sc}, {meta['hidden']}, {sh_rows}, true>(const uint8_t*, const uint8_t*, const float*, float*, int, int, int);")
            emit_inst(f"template __global__ void moe_expert_down_acc<{sc}, {meta['hidden']}, {sh_rows}>(const uint8_t*, const float*, float*, float, int, int, int);")
    w("template <int N> __global__ void __launch_bounds__(256) kv_slot_store(float* kv_base, const float* row_in, int kv_slot, u32 slot_elems, u32 token_pos) {")
    w("    const Gptr<float> dst = (Gptr<float>) kv_base + (size_t) (u32) kv_slot * (size_t) slot_elems + (size_t) token_pos * (size_t) N;")
    w("    const Gptr<const float> src = (Gptr<const float>) row_in;")
    w("    for (u32 i = blockIdx.x * 256u + threadIdx.x; i < (u32) N; i += gridDim.x * 256u) dst[i] = src[i];")
    w("}")
    w("#ifndef FORGE_LANES")
    w(f"template __global__ void kv_slot_store<{meta['hidden']}>(float*, const float*, int, u32, u32);")
    w("#endif")
    w("struct PhysLayerWeights {")
    if has_experts:
        w("    const uint8_t *router, *expert_gate, *expert_up, *expert_down;")
        if meta["has_shared"]:
            w("    const uint8_t *shared_gate, *shared_up, *shared_down;")
    else:
        w("    const uint4 *wA, *wO, *wF, *wD;")
        w("    const SO *sA, *sO, *sF, *sD;")
    w("};")
    w("inline u32 step_tag(u32 epoch, int visit, u32 stage) { return epoch + (u32) visit * TAGS_PER_VISIT + stage; }")
    w("#ifndef FORGE_LANES")
    w("inline bool open_channels(tp::PeerChannel (&chs)[N_CHANNELS > 0 ? N_CHANNELS : 1], const int (&dev_of_bus)[32]) {")
    if pair_list:
        w("    for (int i = 0; i < N_CHANNELS; ++i) {")
        w("        if (!chs[i].open(dev_of_bus[CHANNELS[i].bus_a], dev_of_bus[CHANNELS[i].bus_b], CHANNELS[i].slot_bytes)) return false;")
        w("    }")
    else:
        w("    (void) chs; (void) dev_of_bus;")
    w("    return true;")
    w("}")
    if has_experts:
        w("inline void launch_visit_moe(const PhysLayerWeights* phys_tab, int visit, u32 epoch, const float* x, float* h_exp, float* partial, float* kv_base, u32 slot_elems, u32 token_pos, float weight, hipStream_t st) {")
        w("    const int phys = phys_of(visit), kv = kv_slot_of(visit);")
        w("    (void) epoch;")
        w("    const PhysLayerWeights& W = phys_tab[phys];")
        w(f"    kv_slot_store<{meta['hidden']}><<<1, 256, 0, st>>>(kv_base, x, kv, slot_elems, token_pos);")
        w(f"    moe_expert_gate_up<{quant_code(fmts['expert_up'])}, {meta['hidden']}, {meta['expert_hid']}, {'true' if meta['expert_gated'] else 'false'}><<<{(meta['expert_hid'] + 7) // 8}, 256, 0, st>>>(W.expert_gate, W.expert_up, x, h_exp, phys, visit, kv);")
        w(f"    moe_expert_down_acc<{quant_code(fmts['expert_down'])}, {meta['hidden']}, {meta['expert_hid']}><<<{(meta['hidden'] + 7) // 8}, 256, 0, st>>>(W.expert_down, h_exp, partial, weight, phys, visit, kv);")
        if meta["has_shared"]:
            sh_rows = meta["shared_rows"]
            w(f"    moe_expert_gate_up<{quant_code(fmts['shared'])}, {meta['hidden']}, {sh_rows}, true><<<{(sh_rows + 7) // 8}, 256, 0, st>>>(W.shared_gate, W.shared_up, x, h_exp, phys, visit, kv);")
            w(f"    moe_expert_down_acc<{quant_code(fmts['shared'])}, {meta['hidden']}, {sh_rows}><<<{(meta['hidden'] + 7) // 8}, 256, 0, st>>>(W.shared_down, h_exp, partial, 1.f, phys, visit, kv);")
        w("}")
    if has_ffn and fmts["ffn"] == "INT4_G256":
        w("template <int CARD_IDX> inline void launch_card_ffn(const PhysLayerWeights& W, const u32* xF, const float* gsF, float* oF, const u32* amax_in, float* yD, u32* amax_out, u32* xD, float* gsD, float* oD, hipStream_t st) {")
        first = True
        for idx, (bus, fr) in enumerate(zip(cards, ffn_rows_by_card)):
            if fr <= 0:
                continue
            up_rows = fr * (2 if meta["ffn_gated"] else 1)
            kw = "if constexpr" if first else "else if constexpr"
            first = False
            w(f"    {kw} (CARD_IDX == {idx}) {{")
            w(f"        dense_gemv<{up_rows}, {meta['hidden']}, 1, 1, {b_dense}><<<{(up_rows // 32 + 7) // 8}, 256, 0, st>>>(W.wF, W.sF, xF, gsF, oF, 0u);")
            w(f"        dense_sumq<{up_rows}, {fr}, 1, {b_dense}, {'true' if meta['ffn_gated'] else 'false'}, 1><<<{b_dense}, 256, 0, st>>>(oF, amax_in, yD, amax_out, xD, gsD);")
            w(f"        dense_gemv<{meta['hidden']}, {fr}, 1, 1, {b_dense}><<<{(meta['hidden'] // 32 + 7) // 8}, 256, 0, st>>>(W.wD, W.sD, xD, gsD, oD, 0u);")
            w("    }")
        w("}")
    if has_head:
        hc = quant_code(fmts["head"])
        if hc == 1:
            w("template <int CARD_IDX> inline void launch_card_head(const uint4* wH, const SO* sH, const u32* xH, const float* gsH, float* logits, hipStream_t st) {")
            first = True
            for idx, (bus, hr) in enumerate(zip(cards, head_rows_by_card)):
                if hr <= 0:
                    continue
                kw = "if constexpr" if first else "else if constexpr"
                first = False
                w(f"    {kw} (CARD_IDX == {idx}) dense_gemv<{hr}, {meta['hidden']}, 1, 1, {b_dense}><<<{(hr // 32 + 7) // 8}, 256, 0, st>>>(wH, sH, xH, gsH, logits, 0u);")
            w("}")
        else:
            w("template <int CARD_IDX> inline void launch_card_head(const uint8_t* wH, const float* xH, float* logits, hipStream_t st) {")
            first = True
            for idx, (bus, hr) in enumerate(zip(cards, head_rows_by_card)):
                if hr <= 0:
                    continue
                kw = "if constexpr" if first else "else if constexpr"
                first = False
                w(f"    {kw} (CARD_IDX == {idx}) q_mat_gemv<{hc}, {hr}, {meta['hidden']}, {b_dense}><<<{(hr + 7) // 8}, 256, 0, st>>>(wH, xH, logits, 0u);")
            w("}")
    w("#endif")
    w("}")
    return "\n".join(out) + "\n"


EMIT = {"dense": emit_dense, "moe": emit_moe}


STRATA_CUTS = {
    "rdna_side.cuh": r"template <int FMT, int T, int R, int U = 4>\n__global__(?:.*\n)*?(?=\}  // namespace strata::kernels::side\n)",
    "rdna_prog2.cuh": r"inline void launch\(const Run& r, hipStream_t s\) \{\n(?:.*\n)*?\}\n",
}


def trim_strata(src, out):
    d = out / "strata"
    d.mkdir(parents=True, exist_ok=True)
    for name, cut in STRATA_CUTS.items():
        text, n = re.subn(cut, "", (pathlib.Path(src) / name).read_text(encoding="utf-8"))
        if n != 1:
            raise SystemExit(f"{name}: expected one place to cut, found {n}")
        if name == "rdna_prog2.cuh":
            pointers = ", ".join("void*" for _ in QWEN_BUFFERS)
            if text.count("prog_kernel(Run)") != 1:
                raise SystemExit("expected one Strata program kernel")
            text = text.replace("prog_kernel(Run)", f"prog_kernel(Run, Ctl*, {pointers})")
            text += f"""
namespace strata::kernels::side::lp2 {{
template <int T, class Q> inline void launch_slice(const Run& r, const Q& q) {{
    prog_kernel<T><<<NG, 256, 0, q.st>>>(r, r.ctl, {pointer_args(QWEN_BUFFERS, "q")});
}}
}}
"""
        p = d / name.replace(".cuh", "_slice.cuh")
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            p.write_text(text, encoding="utf-8", newline="\n")
        print(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata", help="Strata's kernel folder: its row and program headers are written beside the generated code without the launchers that build every width and format")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec", action="append", default=[], help="a JSON file of {name: spec}, beside the built-in ones")
    ap.add_argument("--from-plan", help="a forge-plan/1 JSON file emitted by planner.py")
    ap.add_argument("--ir", help="optional model_ir JSON dump or model spec JSON beside --from-plan")
    ap.add_argument("--name", help="override generated namespace/filename when using --from-plan")
    ap.add_argument("--emit-slices", action="store_true", help="when using --from-plan, also emit per-card dense slice headers")
    ap.add_argument("--plan", action="store_true", help="print the plan and write nothing")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.from_plan:
        plan = json.loads(pathlib.Path(a.from_plan).read_text(encoding="utf-8"))
        ns = c_ident(a.name or plan["model"]["name"])
        if a.plan:
            print(ns, "cards", plan["decode"]["cards"], "visits", len(plan["model"]["layer_visit"]), "edges", len(plan["decode"]["edges"]))
            if a.emit_slices:
                for sk, sv in slices_from_plan(plan, a.ir).items():
                    card, waves = check_dense(sv)
                    print(" ", sk, card["name"], "waves", waves, dense_plans(sv))
            return
        text = emit_plan(plan, a.ir, a.name)
        p = out / f"plan_{ns}.gen.cuh"
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            p.write_text(text, encoding="utf-8", newline="\n")
        print(p)
        if a.emit_slices:
            for sk, sv in slices_from_plan(plan, a.ir).items():
                stext = emit_dense(f"{ns}_{sk}", sv)
                sp = out / f"slice_{ns}_{sk}.gen.cuh"
                if not sp.exists() or sp.read_text(encoding="utf-8") != stext:
                    sp.write_text(stext, encoding="utf-8", newline="\n")
                print(sp)
        return
    specs = dict(SPECS)
    for f in a.spec:
        specs.update(json.loads(pathlib.Path(f).read_text(encoding="utf-8")))
    names = a.names or list(specs)
    if a.strata:
        trim_strata(a.strata, out)
    for n in names:
        if n not in specs:
            raise SystemExit(f"unknown layer spec {n}: have {', '.join(specs)}")
        s = specs[n]
        if a.plan:
            card, waves = check_dense(s) if s["kind"] == "dense" else check_moe(s)
            print(n, card["name"], "waves", waves, dense_plans(s) if s["kind"] == "dense" else {})
            continue
        text = EMIT[s["kind"]](n, s)
        p = out / f"slice_{n}.gen.cuh"
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            p.write_text(text, encoding="utf-8", newline="\n")
        print(p)


if __name__ == "__main__":
    sys.exit(main())
