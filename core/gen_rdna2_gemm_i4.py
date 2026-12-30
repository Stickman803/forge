import pathlib

ACC_LO = [[(j * 16) + (i // 2) * 4 + (i & 1) for i in range(8)] for j in range(4)]
Y_OUT = [[(j * 16) + (i // 2) * 4 + 2 + (i & 1) for i in range(8)] for j in range(4)]
ACC_HI = [[64 + (j * 16) + (8 if i >= 4 else 0) + ((i & 3) // 2) * 4 + (i & 1) for i in range(8)] for j in range(4)]
W_BUF_A = [(66, 67), (70, 71), (74, 75), (78, 79)]
W_BUF_B = [(82, 83), (86, 87), (90, 91), (94, 95)]
SO_REGS = [98, 99, 102, 103]


def emit_dots(lines, s_lo_base, s_hi_base, w_pairs, step_bit, first=False, pfx="K16I4", skip_mode=2, high=ACC_HI):
    w_idx = step_bit & 1
    for j in range(4):
        wv = w_pairs[j][w_idx]
        for i in range(8):
            dst = ACC_LO[j][i]
            src2 = "0" if first else f"v{dst}"
            lines.append(f"v_dot8_i32_i4 v{dst}, s{s_lo_base + i}, v{wv}, {src2}")
    if skip_mode == 4:
        lbl_lo = f".L{pfx}_H0_{step_bit}_%="
        lbl_hi = f".L{pfx}_H1_{step_bit}_%="
        lines.append(f"s_bitcmp1_b32 s34, {step_bit}")
        lines.append(f"s_cbranch_scc0 {lbl_lo}")
        for j in range(4):
            wv = w_pairs[j][w_idx]
            for i in range(4):
                dst = high[j][i]
                lines.append(f"v_dot8_i32_i4 v{dst}, s{s_hi_base + i}, v{wv}, v{dst}")
        lines.append(f"{lbl_lo}:")
        lines.append(f"s_bitcmp1_b32 s35, {step_bit}")
        lines.append(f"s_cbranch_scc0 {lbl_hi}")
        for j in range(4):
            wv = w_pairs[j][w_idx]
            for i in range(4, 8):
                dst = high[j][i]
                lines.append(f"v_dot8_i32_i4 v{dst}, s{s_hi_base + i}, v{wv}, v{dst}")
        lines.append(f"{lbl_hi}:")
    elif skip_mode == 2:
        for p, (mreg, i0) in enumerate(((34, 0), (35, 2), (6, 4), (7, 6))):
            lbl = f".L{pfx}_P{p}_{step_bit}_%="
            lines.append(f"s_bitcmp1_b32 s{mreg}, {step_bit}")
            lines.append(f"s_cbranch_scc0 {lbl}")
            for j in range(4):
                wv = w_pairs[j][w_idx]
                for i in range(i0, i0 + 2):
                    dst = high[j][i]
                    lines.append(f"v_dot8_i32_i4 v{dst}, s{s_hi_base + i}, v{wv}, v{dst}")
            lines.append(f"{lbl}:")
    else:
        for q, (qreg, i0) in enumerate(((34, 0), (35, 4))):
            qlbl = f".L{pfx}_Q{q}_{step_bit}_%="
            lines.append(f"s_bitcmp1_b32 s{qreg}, {step_bit}")
            lines.append(f"s_cbranch_scc0 {qlbl}")
            for i in range(i0, i0 + 4):
                tlbl = f".L{pfx}_T{i}_{step_bit}_%="
                lines.append(f"s_bitcmp1_b32 s{8 + i}, {step_bit}")
                lines.append(f"s_cbranch_scc0 {tlbl}")
                for j in range(4):
                    wv = w_pairs[j][w_idx]
                    dst = high[j][i]
                    lines.append(f"v_dot8_i32_i4 v{dst}, s{s_hi_base + i}, v{wv}, v{dst}")
                lines.append(f"{tlbl}:")
            lines.append(f"{qlbl}:")


def third_rows(gated):
    if gated:
        return ["s_add_u32 s56, s56, s100", "s_addc_u32 s57, s57, 0"]
    return [
        "s_bitcmp1_b32 s38, 0",
        "s_cselect_b32 s33, 0, s39",
        "s_add_u32 s56, s56, s33",
        "s_addc_u32 s57, s57, 0",
    ]


def wrap_macro(name, lines):
    body = " \\\n".join(f'  "{ln}\\n"' for ln in lines)
    return f"#define {name} \\\n{body}\n"


PLAN_HI = [[64 + j * 16 + (8 if i >= 4 else 0) + (i % 4 if j < 2 else (i % 4 // 2) * 4 + i % 2) for i in range(8)] for j in range(4)]
PLAN_A = [(68, 69), (70, 71), (76, 77), (78, 79)]
PLAN_B = [(84, 85), (86, 87), (92, 93), (94, 95)]


def plan_read(pair):
    target = PLAN_B if pair & 1 else PLAN_A
    pointer = 107 if pair & 1 else 111
    first = pair // 2 * 4
    return [f"ds_read2st64_b64 v[{target[j][0]}:{target[j+1][1]}], v{pointer} offset0:{first + j} offset1:{first + j + 1}" for j in (0, 2)]


def plan_head(mt, pfx):
    def fetch(k, start=False):
        ahead = [] if start else ["s_add_u32 s88, s88, s37", "s_addc_u32 s89, s89, 0"]
        return ahead + [
            f"global_load_dwordx2 v[{k}:{k+1}], v106, s[88:89]",
            f"global_load_dwordx2 v[{k+4}:{k+5}], v106, s[88:89] offset:8",
        ]

    def stage(k, bank):
        return [f"v_xor_b32_e32 v{i}, 0x88888888, v{i}" for i in (k, k+1, k+4, k+5)] + [
            f"ds_write_b64 v110, v[{k}:{k+1}] offset:{bank * 4096}",
            f"ds_write_b64 v110, v[{k+4}:{k+5}] offset:{bank * 4096 + 256}",
        ]

    lines = [f"v_mov_b32_e32 v{v}, 0" for row in Y_OUT for v in row]
    lines += [
        *fetch(114, True), *fetch(122),
        "s_clause 0x2",
        "s_load_dwordx16 s[16:31], s[90:91], 0x0",
        "s_load_dwordx16 s[40:55], s[98:99], 0x0",
        "s_load_dwordx8 s[8:15], s[4:5], 0x0",
        "s_waitcnt vmcnt(2)", *stage(114, 0), *fetch(114),
        "s_waitcnt vmcnt(2)", *stage(122, 1), *fetch(122),
        "s_mov_b64 s[56:57], s[94:95]",
        "global_load_dword v98, v107, s[56:57]",
        "s_add_u32 s56, s56, s39",
        "s_addc_u32 s57, s57, 0",
        "global_load_dword v99, v107, s[56:57]",
        *third_rows(True),
        "global_load_dword v102, v107, s[56:57]",
        "s_add_u32 s56, s56, s39",
        "s_addc_u32 s57, s57, 0",
        "global_load_dword v103, v107, s[56:57]",
        "s_waitcnt lgkmcnt(0)", "s_barrier", *plan_read(0),
        "s_or_b32 s6, s8, s9", "s_or_b32 s7, s10, s11", "s_or_b32 s34, s6, s7",
        "s_or_b32 s6, s12, s13", "s_or_b32 s7, s14, s15", "s_or_b32 s35, s6, s7",
        "s_or_b32 s6, s34, s35",
        f".L{pfx}_GRP_%=:",
        "v_add_nc_u32_e32 v107, 256, v111",
    ]
    for pair in range(16):
        lines.append("s_waitcnt lgkmcnt(0)")
        if pair == 7:
            lines.append("s_barrier")
        if pair < 15:
            lo, hi = (16, 40) if pair & 1 else (56, 72)
            lines.append(f"s_load_dwordx16 s[{lo}:{lo+15}], s[90:91], {hex(64 * (pair + 1))}")
            word0 = 2 * (pair + 1)
            skip = f".L{pfx}_SKHP_{pair}_%="
            lines += [
                f"s_and_b32 s33, s6, {hex(3 << word0)}",
                f"s_cbranch_scc0 {skip}",
                f"s_load_dwordx16 s[{hi}:{hi+15}], s[98:99], {hex(64 * (pair + 1))}",
                f"{skip}:",
            ]
            lines.extend(plan_read(pair + 1))
        if pair == 0:
            lines.extend(f"v_mov_b32_e32 v{v}, 0" for row in PLAN_HI for v in row)
        if pair in (1, 5, 9, 13):
            reg = 114 if pair in (1, 9) else 122
            done = f".L{pfx}_NOFETCH_{pair}_%="
            if pair < 9:
                if pair == 1:
                    lines.append("s_waitcnt vmcnt(6)")
                else:
                    lines += ["s_cmp_eq_u32 s36, 1", f"s_cbranch_scc0 .L{pfx}_MORE_%=", "s_waitcnt vmcnt(4)", f".L{pfx}_MORE_%=:", "s_waitcnt vmcnt(6)"]
                lines.extend(stage(reg, 2 if pair == 1 else 3))
            lines += ["s_cmp_eq_u32 s36, 1", f"s_cbranch_scc1 {done}"]
            if pair >= 9:
                lines += ["s_waitcnt vmcnt(2)", *stage(reg, 0 if pair == 9 else 1)]
            lines += [*fetch(reg), f"{done}:"]
        if pair < 15:
            low, high, buf = (56, 72, PLAN_B) if pair & 1 else (16, 40, PLAN_A)
            for i in range(2):
                emit_dots(lines, low + 8 * i, high + 8 * i, buf, pair * 2 + i, pair + i == 0, pfx, 1, PLAN_HI)
    lines += [
        "v_and_b32_e32 v107, 255, v111",
        "v_lshrrev_b32_e32 v107, 1, v107",
        "s_cmp_eq_u32 s36, 1", f"s_cbranch_scc0 .L{pfx}_SCALE_%=",
        "s_waitcnt vmcnt(0)", f".L{pfx}_SCALE_%=:",
    ]
    return wrap_macro(f"FORGE_GEMM_I4_HEAD_{mt}_S1_XG", lines)


def build_asm_head(mt, skip_mode=2, xh_skip=True, gated=False):
    sub_b = 4 * mt
    pfx = f"GI4M{mt}S{skip_mode}{'X' if xh_skip else 'F'}{'G' if gated else ''}"
    paired = gated and skip_mode == 1
    if paired:
        return plan_head(mt, pfx)
    any_reg = "s15" if skip_mode == 2 else "s6"
    lines = []

    for j in range(4):
        for i in range(8):
            lines.append(f"v_mov_b32_e32 v{Y_OUT[j][i]}, 0")

    lines += [
        "global_load_dwordx2 v[114:115], v106, s[88:89]",
        "global_load_dwordx2 v[118:119], v106, s[88:89] offset:8",
        "s_add_u32 s88, s88, s37",
        "s_addc_u32 s89, s89, 0",
        *(["s_clause 0x3", "s_load_dwordx16 s[16:31], s[90:91], 0x0"] if paired else [
            "s_clause 0x4",
            "s_load_dwordx8 s[16:23], s[90:91], 0x0",
            f"s_load_dwordx8 s[24:31], s[90:91], {hex(sub_b)}",
        ]),
        "s_load_dwordx8 s[40:47], s[98:99], 0x0",
        f"s_load_dwordx8 s[48:55], s[98:99], {hex(sub_b)}",
        "s_load_dwordx8 s[8:15], s[4:5], 0x0",
        "s_waitcnt vmcnt(0)",
        "v_xor_b32_e32 v114, 0x88888888, v114",
        "v_xor_b32_e32 v115, 0x88888888, v115",
        "v_xor_b32_e32 v118, 0x88888888, v118",
        "v_xor_b32_e32 v119, 0x88888888, v119",
        "ds_write_b64 v110, v[114:115] offset:0",
        "ds_write_b64 v110, v[118:119] offset:8",
        "global_load_dwordx2 v[122:123], v106, s[88:89]",
        "global_load_dwordx2 v[126:127], v106, s[88:89] offset:8",
        "s_add_u32 s88, s88, s37",
        "s_addc_u32 s89, s89, 0",
        "global_load_dwordx2 v[114:115], v106, s[88:89]",
        "global_load_dwordx2 v[118:119], v106, s[88:89] offset:8",
        "s_mov_b64 s[56:57], s[94:95]",
        "global_load_dword v98, v107, s[56:57]",
        "s_add_u32 s56, s56, s39",
        "s_addc_u32 s57, s57, 0",
        "global_load_dword v99, v107, s[56:57]",
        *third_rows(gated),
        "global_load_dword v102, v107, s[56:57]",
        f"s_add_u32 s56, s56, {'s39' if gated else 's33'}",
        "s_addc_u32 s57, s57, 0",
        "global_load_dword v103, v107, s[56:57]",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "ds_read_b64 v[66:67], v111 offset:0",
        "ds_read_b64 v[70:71], v111 offset:1280",
        "ds_read_b64 v[74:75], v111 offset:2560",
        "ds_read_b64 v[78:79], v111 offset:3840",
    ]
    if skip_mode == 2:
        lines += [
            "s_or_b32 s34, s8, s9",
            "s_or_b32 s35, s10, s11",
            "s_or_b32 s6, s12, s13",
            "s_or_b32 s7, s14, s15",
        ]
        if xh_skip:
            lines += [
                "s_or_b32 s8, s34, s35",
                "s_or_b32 s9, s6, s7",
                "s_or_b32 s15, s8, s9",
            ]
    elif skip_mode == 1:
        lines += [
            "s_or_b32 s6, s8, s9",
            "s_or_b32 s7, s10, s11",
            "s_or_b32 s34, s6, s7",
            "s_or_b32 s6, s12, s13",
            "s_or_b32 s7, s14, s15",
            "s_or_b32 s35, s6, s7",
        ]
        if xh_skip:
            lines.append("s_or_b32 s6, s34, s35")
    else:
        lines += [
            "s_or_b32 s8, s8, s9",
            "s_or_b32 s10, s10, s11",
            "s_or_b32 s34, s8, s10",
            "s_or_b32 s12, s12, s13",
            "s_or_b32 s14, s14, s15",
            "s_or_b32 s35, s12, s14",
        ]
        if xh_skip:
            lines.append("s_or_b32 s6, s34, s35")
    lines.append(f".L{pfx}_GRP_%=:")

    for pair in range(16):
        is_even = (pair & 1) == 0
        lines.append("s_waitcnt lgkmcnt(0)")
        if pair in (2, 6, 10, 14):
            lines.append("s_barrier")

        nxt_pair = (pair + 1) & 15
        if pair < 15:
            p0 = 2 * nxt_pair
            p1 = p0 + 1
            l0 = "s[56:63]" if is_even else "s[16:23]"
            l1 = "s[64:71]" if is_even else "s[24:31]"
            h0 = "s[72:79]" if is_even else "s[40:47]"
            h1 = "s[80:87]" if is_even else "s[48:55]"
            if xh_skip:
                lines += [
                    *([f"s_load_dwordx16 {'s[56:71]' if is_even else 's[16:31]'}, s[90:91], {hex(64 * nxt_pair)}"] if paired else [
                        "s_clause 0x1",
                        f"s_load_dwordx8 {l0}, s[90:91], {hex(p0 * sub_b)}",
                        f"s_load_dwordx8 {l1}, s[90:91], {hex(p1 * sub_b)}",
                    ]),
                    f"s_bitcmp1_b32 {any_reg}, {p0}",
                    f"s_cbranch_scc0 .L{pfx}_SKH0_{pair}_%=",
                    f"s_load_dwordx8 {h0}, s[98:99], {hex(p0 * sub_b)}",
                    f".L{pfx}_SKH0_{pair}_%=:",
                    f"s_bitcmp1_b32 {any_reg}, {p1}",
                    f"s_cbranch_scc0 .L{pfx}_SKH1_{pair}_%=",
                    f"s_load_dwordx8 {h1}, s[98:99], {hex(p1 * sub_b)}",
                    f".L{pfx}_SKH1_{pair}_%=:",
                ]
            else:
                lines += [
                    "s_clause 0x3",
                    f"s_load_dwordx8 {l0}, s[90:91], {hex(p0 * sub_b)}",
                    f"s_load_dwordx8 {l1}, s[90:91], {hex(p1 * sub_b)}",
                    f"s_load_dwordx8 {h0}, s[98:99], {hex(p0 * sub_b)}",
                    f"s_load_dwordx8 {h1}, s[98:99], {hex(p1 * sub_b)}",
                ]
            lds_q = nxt_pair // 4
            lds_sub = (nxt_pair & 3) * 8
            lds_base = lds_q * 5120 + lds_sub
            w_dst = W_BUF_B if is_even else W_BUF_A
            for j in range(4):
                lo_r, hi_r = w_dst[j]
                lines.append(f"ds_read_b64 v[{lo_r}:{hi_r}], v111 offset:{lds_base + j * 1280}")

        if pair == 0:
            for j in range(4):
                for i in range(8):
                    lines.append(f"v_mov_b32_e32 v{ACC_HI[j][i]}, 0")
        elif pair == 1:
            lines += [
                "s_waitcnt vmcnt(6)",
                "v_xor_b32_e32 v122, 0x88888888, v122",
                "v_xor_b32_e32 v123, 0x88888888, v123",
                "v_xor_b32_e32 v126, 0x88888888, v126",
                "v_xor_b32_e32 v127, 0x88888888, v127",
                "ds_write_b64 v110, v[122:123] offset:5120",
                "ds_write_b64 v110, v[126:127] offset:5128",
                "s_add_u32 s88, s88, s37",
                "s_addc_u32 s89, s89, 0",
                "global_load_dwordx2 v[122:123], v106, s[88:89]",
                "global_load_dwordx2 v[126:127], v106, s[88:89] offset:8",
            ]
        elif pair == 5:
            lines += [
                "s_waitcnt vmcnt(6)",
                "v_xor_b32_e32 v114, 0x88888888, v114",
                "v_xor_b32_e32 v115, 0x88888888, v115",
                "v_xor_b32_e32 v118, 0x88888888, v118",
                "v_xor_b32_e32 v119, 0x88888888, v119",
                "ds_write_b64 v110, v[114:115] offset:10240",
                "ds_write_b64 v110, v[118:119] offset:10248",
                "s_cmp_eq_u32 s36, 1",
                f"s_cbranch_scc1 .L{pfx}_SKW5_%=",
                "s_add_u32 s88, s88, s37",
                "s_addc_u32 s89, s89, 0",
                "global_load_dwordx2 v[114:115], v106, s[88:89]",
                "global_load_dwordx2 v[118:119], v106, s[88:89] offset:8",
                f".L{pfx}_SKW5_%=:",
            ]
        elif pair == 9:
            lines += [
                "s_cmp_eq_u32 s36, 1",
                f"s_cbranch_scc1 .L{pfx}_W9L_%=",
                "s_waitcnt vmcnt(2)",
                f"s_branch .L{pfx}_W9R_%=",
                f".L{pfx}_W9L_%=:",
                "s_waitcnt vmcnt(0)",
                f".L{pfx}_W9R_%=:",
                "v_xor_b32_e32 v122, 0x88888888, v122",
                "v_xor_b32_e32 v123, 0x88888888, v123",
                "v_xor_b32_e32 v126, 0x88888888, v126",
                "v_xor_b32_e32 v127, 0x88888888, v127",
                "ds_write_b64 v110, v[122:123] offset:15360",
                "ds_write_b64 v110, v[126:127] offset:15368",
                "s_cmp_eq_u32 s36, 1",
                f"s_cbranch_scc1 .L{pfx}_SKW9_%=",
                "s_add_u32 s88, s88, s37",
                "s_addc_u32 s89, s89, 0",
                "global_load_dwordx2 v[122:123], v106, s[88:89]",
                "global_load_dwordx2 v[126:127], v106, s[88:89] offset:8",
                f".L{pfx}_SKW9_%=:",
            ]
        elif pair == 13:
            lines += [
                "s_cmp_eq_u32 s36, 1",
                f"s_cbranch_scc1 .L{pfx}_SKW13_%=",
                "s_waitcnt vmcnt(2)",
                "v_xor_b32_e32 v114, 0x88888888, v114",
                "v_xor_b32_e32 v115, 0x88888888, v115",
                "v_xor_b32_e32 v118, 0x88888888, v118",
                "v_xor_b32_e32 v119, 0x88888888, v119",
                "ds_write_b64 v110, v[114:115] offset:0",
                "ds_write_b64 v110, v[118:119] offset:8",
                "s_add_u32 s88, s88, s37",
                "s_addc_u32 s89, s89, 0",
                "global_load_dwordx2 v[114:115], v106, s[88:89]",
                "global_load_dwordx2 v[118:119], v106, s[88:89] offset:8",
                f".L{pfx}_SKW13_%=:",
            ]
        elif pair == 14 and skip_mode != 1:
            lines += [
                "s_cmp_eq_u32 s36, 1",
                f"s_cbranch_scc1 .L{pfx}_SKMK_%=",
                f"s_add_u32 s4, s4, {sub_b}",
                "s_addc_u32 s5, s5, 0",
                "s_load_dwordx8 s[8:15], s[4:5], 0x0",
                f".L{pfx}_SKMK_%=:",
            ]
        elif pair == 15:
            if skip_mode == 2:
                lines += [
                    "s_or_b32 s40, s8, s9",
                    "s_or_b32 s41, s10, s11",
                    "s_or_b32 s42, s12, s13",
                    "s_or_b32 s43, s14, s15",
                ]
            elif skip_mode == 4:
                lines += [
                    "s_or_b32 s40, s8, s9",
                    "s_or_b32 s41, s10, s11",
                    "s_or_b32 s6, s40, s41",
                    "s_or_b32 s42, s12, s13",
                    "s_or_b32 s43, s14, s15",
                    "s_or_b32 s7, s42, s43",
                ]

        if pair < 15:
            w_cur = W_BUF_A if is_even else W_BUF_B
            s_lo0 = 16 if is_even else 56
            s_hi0 = 40 if is_even else 72
            s_lo1 = 24 if is_even else 64
            s_hi1 = 48 if is_even else 80
            emit_dots(lines, s_lo0, s_hi0, w_cur, 2 * pair, first=(pair == 0), pfx=pfx, skip_mode=skip_mode)
            emit_dots(lines, s_lo1, s_hi1, w_cur, 2 * pair + 1, first=False, pfx=pfx, skip_mode=skip_mode)

    return wrap_macro(f"FORGE_GEMM_I4_HEAD_{mt}_S{skip_mode}_{'X' if xh_skip else 'F'}{'G' if gated else ''}", lines)


def build_asm_tail(mt, skip_mode=2, xh_skip=True, no_c2=False, gated=False):
    sub_b = 4 * mt
    paired = gated and skip_mode == 1
    addr, w0, w2 = (84, 85, 92) if paired else (82, 83, 90)
    high = PLAN_HI if paired else ACC_HI
    buf_b = PLAN_B if paired else W_BUF_B
    grp_b = 32 * sub_b
    pfx = f"GI4M{mt}S{skip_mode}{'X' if xh_skip else 'F'}{'G' if gated else ''}"
    gs_reg_range = "s[40:47]" if skip_mode == 1 else "s[8:15]"
    gs_base = 40 if skip_mode == 1 else 8
    lines = []

    if not no_c2:
        lines += [
            "s_clause 0x1",
            f"s_load_dwordx8 {gs_reg_range}, s[92:93], 0x0",
            "s_load_dwordx8 s[16:23], s[0:1], 0x0",
        ]
    else:
        lines.append(f"s_load_dwordx8 {gs_reg_range}, s[92:93], 0x0")

    emit_dots(lines, 56, 72, buf_b, 30, pfx=pfx, skip_mode=skip_mode, high=high)
    emit_dots(lines, 64, 80, buf_b, 31, pfx=pfx, skip_mode=skip_mode, high=high)

    if skip_mode == 2:
        lines += [
            "s_mov_b32 s34, s40",
            "s_mov_b32 s35, s41",
            "s_mov_b32 s6, s42",
            "s_mov_b32 s7, s43",
        ]
    elif skip_mode == 4:
        lines += [
            "s_mov_b32 s34, s6",
            "s_mov_b32 s35, s7",
        ]

    lines.append("s_waitcnt lgkmcnt(0)")

    if not no_c2:
        lines += [
            "s_or_b32 s64, s16, s17",
            "s_or_b32 s65, s18, s19",
            "s_or_b32 s66, s20, s21",
            "s_or_b32 s67, s22, s23",
            "s_or_b32 s64, s64, s65",
            "s_or_b32 s66, s66, s67",
            "s_or_b32 s64, s64, s66",
            f"s_cbranch_scc0 .L{pfx}_NOC2_%=",
            "s_lshl_b32 s65, s37, 1",
            "s_add_u32 s65, s65, s37",
            *(["s_mul_i32 s66, s37, 7"] if paired else ["s_lshl_b32 s66, s65, 1"]),
            "s_cmp_eq_u32 s36, 1",
            "s_cselect_b32 s65, s65, s66",
            "s_sub_u32 s68, s88, s65",
            "s_subb_u32 s69, s89, 0",
            f".L{pfx}_C2LP_%=:",
            "s_ff1_i32_b32 s70, s64",
            "s_bitset0_b32 s64, s70",
            f"s_mul_i32 s71, s70, {32 if paired else sub_b}",
            "s_add_u32 s72, s2, s71",
            "s_addc_u32 s73, s3, 0",
            "s_load_dwordx8 s[80:87], s[72:73], 0x0",
            *([] if paired else [
                "s_cmp_eq_u32 s36, 1",
                f"s_cbranch_scc1 .L{pfx}_C2LDS_%=",
                "s_cmp_ge_u32 s70, 16",
                f"s_cbranch_scc0 .L{pfx}_C2GLOB_%=",
                f".L{pfx}_C2LDS_%=:",
                "s_lshr_b32 s65, s70, 3",
                "s_mul_i32 s65, s65, 5120",
                "s_and_b32 s66, s70, 7",
                "s_lshl_b32 s66, s66, 2",
                "s_add_u32 s65, s65, s66",
                "v_add_nc_u32_e32 v82, s65, v111",
                "ds_read_b32 v83, v82 offset:0",
                "ds_read_b32 v86, v82 offset:1280",
                "ds_read_b32 v90, v82 offset:2560",
                "ds_read_b32 v94, v82 offset:3840",
                "s_waitcnt lgkmcnt(0)",
                f"s_branch .L{pfx}_C2DOT_%=",
                f".L{pfx}_C2GLOB_%=:",
            ]),
            f"v_lshlrev_b32_e32 v{addr}, 2, v107",
            "s_lshr_b32 s65, s70, 2",
            "s_lshr_b32 s66, s37, 1",
            "s_mul_i32 s65, s65, s66",
            "s_and_b32 s66, s70, 3",
            "s_lshl_b32 s66, s66, 2",
            "s_add_u32 s65, s65, s66",
            "s_add_u32 s74, s68, s65",
            "s_addc_u32 s75, s69, 0",
            *(["s_add_u32 s76, s74, s101"] if gated else ["s_bitcmp1_b32 s38, 0", "s_cselect_b32 s67, 0, 1024", "s_add_u32 s76, s74, s67"]),
            "s_addc_u32 s77, s75, 0",
            f"global_load_dword v{w0}, v{addr}, s[74:75]",
            f"global_load_dword v86, v{addr}, s[74:75] offset:512",
            f"global_load_dword v{w2}, v{addr}, s[76:77]",
            f"global_load_dword v94, v{addr}, s[76:77] offset:512",
            "s_waitcnt vmcnt(0) lgkmcnt(0)",
            f"v_xor_b32_e32 v{w0}, 0x88888888, v{w0}",
            "v_xor_b32_e32 v86, 0x88888888, v86",
            f"v_xor_b32_e32 v{w2}, 0x88888888, v{w2}",
            "v_xor_b32_e32 v94, 0x88888888, v94",
            f".L{pfx}_C2DOT_%=:",
        ]
        for i in range(8):
            lines.append(f"s_bitcmp1_b32 s{16 + i}, s70")
            lines.append(f"s_cselect_b32 s{80 + i}, s{80 + i}, 0")
        c2_w = [85, 86, 92, 94] if paired else [83, 86, 90, 94]
        for j in range(4):
            for i in range(8):
                dst = high[j][i]
                lines.append(f"v_dot8_i32_i4 v{dst}, s{80 + i}, v{c2_w[j]}, v{dst}")
        lines += [
            "s_cmp_lg_u32 s64, 0",
            f"s_cbranch_scc1 .L{pfx}_C2LP_%=",
            f".L{pfx}_NOC2_%=:",
        ]

    if skip_mode != 1:
        lines += [
            "s_cmp_eq_u32 s36, 1",
            f"s_cbranch_scc1 .L{pfx}_SKIPPF_%=",
            f"s_add_u32 s90, s90, {grp_b}",
            "s_addc_u32 s91, s91, 0",
            f"s_add_u32 s98, s98, {grp_b}",
            "s_addc_u32 s99, s99, 0",
        ]
        if xh_skip:
            if skip_mode == 2:
                lines += [
                    "s_or_b32 s64, s34, s35",
                    "s_or_b32 s65, s6, s7",
                    "s_or_b32 s64, s64, s65",
                ]
                pf_any = "s64"
            else:
                lines.append("s_or_b32 s6, s34, s35")
                pf_any = "s6"
            lines += [
                "s_clause 0x1",
                "s_load_dwordx8 s[16:23], s[90:91], 0x0",
                f"s_load_dwordx8 s[24:31], s[90:91], {hex(sub_b)}",
                f"s_bitcmp1_b32 {pf_any}, 0",
                f"s_cbranch_scc0 .L{pfx}_SKH0_PF_%=",
                "s_load_dwordx8 s[40:47], s[98:99], 0x0",
                f".L{pfx}_SKH0_PF_%=:",
                f"s_bitcmp1_b32 {pf_any}, 1",
                f"s_cbranch_scc0 .L{pfx}_SKH1_PF_%=",
                f"s_load_dwordx8 s[48:55], s[98:99], {hex(sub_b)}",
                f".L{pfx}_SKH1_PF_%=:",
            ]
        else:
            lines += [
                "s_clause 0x3",
                "s_load_dwordx8 s[16:23], s[90:91], 0x0",
                f"s_load_dwordx8 s[24:31], s[90:91], {hex(sub_b)}",
                "s_load_dwordx8 s[40:47], s[98:99], 0x0",
                f"s_load_dwordx8 s[48:55], s[98:99], {hex(sub_b)}",
            ]
        lines += [
            "ds_read_b64 v[66:67], v111 offset:0",
            "ds_read_b64 v[70:71], v111 offset:1280",
            "ds_read_b64 v[74:75], v111 offset:2560",
            "ds_read_b64 v[78:79], v111 offset:3840",
            f".L{pfx}_SKIPPF_%=:",
        ]
    else:
        lines += [
            "s_cmp_eq_u32 s36, 1",
            f"s_cbranch_scc1 .L{pfx}_SKIPPF_%=",
            f"s_add_u32 s4, s4, {sub_b}",
            "s_addc_u32 s5, s5, 0",
            f"s_add_u32 s90, s90, {grp_b}",
            "s_addc_u32 s91, s91, 0",
            f"s_add_u32 s98, s98, {grp_b}",
            "s_addc_u32 s99, s99, 0",
            "s_clause 0x2" if paired else "s_clause 0x3",
            "s_load_dwordx8 s[8:15], s[4:5], 0x0",
            *(["s_load_dwordx16 s[16:31], s[90:91], 0x0"] if paired else [
                "s_load_dwordx8 s[16:23], s[90:91], 0x0",
                f"s_load_dwordx8 s[24:31], s[90:91], {hex(sub_b)}",
            ]),
            f"s_load_dwordx8 s[48:55], s[98:99], {hex(32 if paired else sub_b)}",
            *(["s_barrier", *plan_read(0)] if paired else [
                "ds_read_b64 v[66:67], v111 offset:0",
                "ds_read_b64 v[70:71], v111 offset:1280",
                "ds_read_b64 v[74:75], v111 offset:2560",
                "ds_read_b64 v[78:79], v111 offset:3840",
            ]),
            f".L{pfx}_SKIPPF_%=:",
        ]

    for j in range(4):
        for i in range(8):
            lines.append(f"v_lshl_add_u32 v{ACC_LO[j][i]}, v{high[j][i]}, 4, v{ACC_LO[j][i]}")
    for j in range(4):
        for i in range(8):
            lines.append(f"v_cvt_f32_i32_e32 v{ACC_LO[j][i]}, v{ACC_LO[j][i]}")

    lines += [
        "v_mov_b32_e32 v82, 0x41000000",
        "v_mov_b32_e32 v83, 0x3f800000",
        "v_fma_mix_f32 v84, v83, v98, v82 op_sel:[0,1,0] op_sel_hi:[0,1,0]",
        "v_fma_mix_f32 v85, v83, v99, v82 op_sel:[0,1,0] op_sel_hi:[0,1,0]",
        "v_fma_mix_f32 v86, v83, v102, v82 op_sel:[0,1,0] op_sel_hi:[0,1,0]",
        "v_fma_mix_f32 v87, v83, v103, v82 op_sel:[0,1,0] op_sel_hi:[0,1,0]",
    ]
    for j in range(4):
        for i in range(8):
            lines.append(f"v_fmac_f32_e32 v{ACC_LO[j][i]}, s{gs_base + i}, v{84 + j}")

    if skip_mode == 1:
        lines += [
            "s_cmp_eq_u32 s36, 1",
            f"s_cbranch_scc1 .L{pfx}_SKIPHI0_%=",
            "s_load_dwordx8 s[40:47], s[98:99], 0x0",
            f".L{pfx}_SKIPHI0_%=:",
        ]

    for j in range(4):
        for i in range(8):
            lines.append(f"v_fma_mix_f32 v{Y_OUT[j][i]}, v{ACC_LO[j][i]}, v{SO_REGS[j]}, v{Y_OUT[j][i]} op_sel_hi:[0,1,0]")

    lines += [
        "s_sub_u32 s36, s36, 1",
        "s_cmp_eq_u32 s36, 0",
        f"s_cbranch_scc1 .L{pfx}_DONE_%=",
        "s_add_u32 s94, s94, 128",
        "s_addc_u32 s95, s95, 0",
        f"s_add_u32 s92, s92, {sub_b}",
        "s_addc_u32 s93, s93, 0",
    ]
    if not no_c2:
        lines += [
            f"s_add_u32 s0, s0, {sub_b}",
            "s_addc_u32 s1, s1, 0",
            f"s_add_u32 s2, s2, {grp_b}",
            "s_addc_u32 s3, s3, 0",
        ]
    lines += [
        "s_mov_b64 s[56:57], s[94:95]",
        "global_load_dword v98, v107, s[56:57]",
        "s_add_u32 s56, s56, s39",
        "s_addc_u32 s57, s57, 0",
        "global_load_dword v99, v107, s[56:57]",
        *third_rows(gated),
        "global_load_dword v102, v107, s[56:57]",
        f"s_add_u32 s56, s56, {'s39' if gated else 's33'}",
        "s_addc_u32 s57, s57, 0",
        "global_load_dword v103, v107, s[56:57]",
    ]
    if skip_mode == 1:
        lines += [
            "s_waitcnt lgkmcnt(0)",
            "s_or_b32 s6, s8, s9",
            "s_or_b32 s7, s10, s11",
            "s_or_b32 s34, s6, s7",
            "s_or_b32 s6, s12, s13",
            "s_or_b32 s7, s14, s15",
            "s_or_b32 s35, s6, s7",
        ]
        if xh_skip:
            lines.append("s_or_b32 s6, s34, s35")
    elif skip_mode == 2 and xh_skip:
        lines += [
            "s_or_b32 s8, s34, s35",
            "s_or_b32 s9, s6, s7",
            "s_or_b32 s15, s8, s9",
        ]
    lines += [
        f"s_branch .L{pfx}_GRP_%=",
        f".L{pfx}_DONE_%=:",
    ]
    if gated:
        lines.append("s_waitcnt vmcnt(0) lgkmcnt(0)")
        return wrap_macro(f"FORGE_GEMM_I4_TAIL_{mt}_S{skip_mode}_{'X' if xh_skip else 'F'}G", lines)
    lines += [
        "s_bitcmp1_b32 s38, 0",
        f"s_cbranch_scc1 .L{pfx}_ST64_%=",
    ]

    for i in range(8):
        lines.append(f"global_store_dword v107, v{Y_OUT[0][i]}, s[96:97]")
        lines.append(f"global_store_dword v107, v{Y_OUT[1][i]}, s[96:97] offset:128")
        lines.append(f"global_store_dword v107, v{Y_OUT[2][i]}, s[96:97] offset:256")
        lines.append(f"global_store_dword v107, v{Y_OUT[3][i]}, s[96:97] offset:384")
        if i < 7:
            lines.append("s_add_u32 s96, s96, s38")
            lines.append("s_addc_u32 s97, s97, 0")
    lines.append(f"s_branch .L{pfx}_END_%=")
    lines.append(f".L{pfx}_ST64_%=:")
    lines.append("s_andn2_b32 s38, s38, 1")
    for i in range(8):
        lines.append(f"global_store_dword v107, v{Y_OUT[0][i]}, s[96:97]")
        lines.append(f"global_store_dword v107, v{Y_OUT[1][i]}, s[96:97] offset:128")
        if i < 7:
            lines.append("s_add_u32 s96, s96, s38")
            lines.append("s_addc_u32 s97, s97, 0")
    lines.append(f".L{pfx}_END_%=:")
    lines.append("s_waitcnt vmcnt(0) lgkmcnt(0)")

    return wrap_macro(f"FORGE_GEMM_I4_TAIL_{mt}_S{skip_mode}_{'X' if xh_skip else 'F'}", lines)


def build_clobber():
    s_clob = [f'"s{i}"' for i in list(range(6, 32)) + [33, 34, 35] + list(range(40, 88))]
    v_clob = [f'"v{i}"' for i in range(128) if i not in (106, 107, 110, 111)]
    all_clob = ", ".join(s_clob + v_clob + ['"scc"', '"memory"'])
    outs = {Y_OUT[j][i] for j in range(4) for i in range(8)}
    gated = ", ".join(s_clob + [f'"v{i}"' for i in range(128) if i not in outs and i not in (106, 107, 110, 111)] + ['"scc"', '"memory"'])
    return f"#define FORGE_GEMM_I4_CLOB {all_clob}\n#define FORGE_GEMM_I4_CLOB_G {gated}\n"


HEADER_PRE = """#pragma once
#include "rdna2_norms.cuh"

#ifndef FORGE_GEMM_I4_SKIP
#define FORGE_GEMM_I4_SKIP 1
#endif

#ifndef FORGE_GEMM_I4_XH_SKIP
#define FORGE_GEMM_I4_XH_SKIP 1
#endif

namespace forge::ops {

constexpr int kGemmI4TileRows = 128;
constexpr int kGemmI4TileToks = 64;
constexpr int kGemmI4Threads = 256;
constexpr int kGemmI4LdsWords = 4 * 128 * 10;

#ifdef FORGE_GEMM_I4_NO_C2
template <int C, int MT>
constexpr size_t quant_i4_words = ((size_t)(C / 4) + 2u * (size_t)(C / 256) + 1u) * (size_t)MT;

__host__ __device__ __forceinline__ size_t quant_i4_words_rt(int cols, int mt) {
    return ((size_t)(cols / 4) + 2u * (size_t)(cols / 256) + 1u) * (size_t)mt;
}
#else
template <int C, int MT>
constexpr size_t quant_i4_words = ((size_t)(C / 4) + 3u * (size_t)(C / 256) + 1u + (size_t)(C / 8)) * (size_t)MT;

__host__ __device__ __forceinline__ size_t quant_i4_words_rt(int cols, int mt) {
    return ((size_t)(cols / 4) + 3u * (size_t)(cols / 256) + 1u + (size_t)(cols / 8)) * (size_t)mt;
}
#endif

template <bool HALF>
FORGE_FI float input_scale_i4(float peak) {
#ifdef FORGE_GEMM_I4_NO_C2
    const float s = fmaxf(peak * (1.0f / 119.0f), 5.9604645e-8f);
    return HALF ? (float)(_Float16)s : s;
#else
    return input_scale<HALF>(peak);
#endif
}

__host__ __device__ __forceinline__ const u32* x_i4_lo_rt(const u32* x) { return x; }
__host__ __device__ __forceinline__ u32* x_i4_lo_mut_rt(u32* x) { return x; }

__host__ __device__ __forceinline__ const u32* x_i4_hi_rt(const u32* x, int S, int mt) {
    return x + (size_t)(S * 4) * (size_t)mt;
}
__host__ __device__ __forceinline__ u32* x_i4_hi_mut_rt(u32* x, int S, int mt) {
    return x + (size_t)(S * 4) * (size_t)mt;
}

__host__ __device__ __forceinline__ const float* x_i4_gs_rt(const u32* x, int S, int mt) {
    return (const float*)(x + (size_t)(S * 8) * (size_t)mt);
}
__host__ __device__ __forceinline__ float* x_i4_gs_mut_rt(u32* x, int S, int mt) {
    return (float*)(x + (size_t)(S * 8) * (size_t)mt);
}

__host__ __device__ __forceinline__ const float* x_i4_scale_rt(const u32* x, int S, int mt) {
    return x_i4_gs_rt(x, S, mt) + (size_t)(S / 8) * (size_t)mt;
}
__host__ __device__ __forceinline__ float* x_i4_scale_mut_rt(u32* x, int S, int mt) {
    return x_i4_gs_mut_rt(x, S, mt) + (size_t)(S / 8) * (size_t)mt;
}

__host__ __device__ __forceinline__ const u32* x_i4_mk_rt(const u32* x, int S, int mt) {
    const int G = S / 8;
    return x + (size_t)(S * 8 + G + 1) * (size_t)mt;
}
__host__ __device__ __forceinline__ u32* x_i4_mk_mut_rt(u32* x, int S, int mt) {
    const int G = S / 8;
    return x + (size_t)(S * 8 + G + 1) * (size_t)mt;
}

__host__ __device__ __forceinline__ const u32* x_i4_c2mk_rt(const u32* x, int S, int mt) {
    const int G = S / 8;
    return x + (size_t)(S * 8 + 2 * G + 1) * (size_t)mt;
}
__host__ __device__ __forceinline__ u32* x_i4_c2mk_mut_rt(u32* x, int S, int mt) {
    const int G = S / 8;
    return x + (size_t)(S * 8 + 2 * G + 1) * (size_t)mt;
}

__host__ __device__ __forceinline__ const u32* x_i4_c2_rt(const u32* x, int S, int mt) {
    const int G = S / 8;
    return x + (size_t)(S * 8 + 3 * G + 1) * (size_t)mt;
}
__host__ __device__ __forceinline__ u32* x_i4_c2_mut_rt(u32* x, int S, int mt) {
    const int G = S / 8;
    return x + (size_t)(S * 8 + 3 * G + 1) * (size_t)mt;
}

template <int C, int MT>
__host__ __device__ __forceinline__ const float* x_i4_sums_ptr(const u32* x) { return x_i4_gs_rt(x, C / 32, MT); }
template <int C, int MT>
__host__ __device__ __forceinline__ float* x_i4_sums_mut(u32* x) { return x_i4_gs_mut_rt(x, C / 32, MT); }
template <int C, int MT>
__host__ __device__ __forceinline__ const float* x_i4_scale_ptr(const u32* x) { return x_i4_scale_rt(x, C / 32, MT); }
template <int C, int MT>
__host__ __device__ __forceinline__ float* x_i4_scale_mut(u32* x) { return x_i4_scale_mut_rt(x, C / 32, MT); }

__host__ __device__ __forceinline__ int gemm_i4_grid(int rows, int mt, int p) {
    return ((rows + 127) / 128) * (mt / 64) * p;
}

FORGE_FI void split_i8_digits8(u32 w0_even, u32 w1_odd, u32& lo, u32& hi, u32& c2) {
    lo = (w0_even & 0x0F0F0F0Fu) | ((w1_odd & 0x0F0F0F0Fu) << 4);
#ifdef FORGE_GEMM_I4_NO_C2
    const u32 a0 = (w0_even & 0x7F7F7F7Fu) + 0x08080808u;
    const u32 h0 = ((a0 ^ (w0_even & 0x80808080u)) >> 4) & 0x0F0F0F0Fu;
    const u32 a1 = (w1_odd & 0x7F7F7F7Fu) + 0x08080808u;
    const u32 h1 = (a1 ^ (w1_odd & 0x80808080u)) & 0xF0F0F0F0u;
    hi = h0 | h1;
    c2 = 0u;
#else
    const u32 a0 = (w0_even & 0x7F7F7F7Fu) + 0x08080808u;
    const u32 ov0 = (a0 & ~w0_even & 0x80808080u) >> 7;
    const u32 h0 = (((a0 ^ (w0_even & 0x80808080u)) >> 4) & 0x0F0F0F0Fu) - ov0;
    const u32 a1 = (w1_odd & 0x7F7F7F7Fu) + 0x08080808u;
    const u32 ov1 = (a1 & ~w1_odd & 0x80808080u) >> 7;
    const u32 h1 = (((a1 ^ (w1_odd & 0x80808080u)) >> 4) & 0x0F0F0F0Fu) - ov1;
    hi = h0 | (h1 << 4);
    c2 = ov0 | (ov1 << 4);
#endif
}

constexpr bool kPlanPairs = FORGE_GEMM_I4_SKIP == 1;

template <int B, bool PLAN>
__host__ __device__ __forceinline__ size_t digit_index(int g, int b, int lane) {
    static_assert(!PLAN || B == 128);
    if constexpr (PLAN && kPlanPairs) return (size_t)g * 32 * B + (b / 8) * 256 + lane * 8 + b % 8;
    return (size_t)(g * 32 + lane) * B + b;
}

template <int C, int B, bool PLAN = false>
FORGE_FI void zero_group_i4(Gptr<u32> X, int g, int b, int lane) {
    constexpr int S = C / 32;
    Gptr<u32> L = X;
    Gptr<u32> H = uni_g(x_i4_hi_mut_rt((u32*)X, S, B));
    Gptr<float> GS = uni_g(x_i4_gs_mut_rt((u32*)X, S, B));
    Gptr<u32> MK = uni_g(x_i4_mk_mut_rt((u32*)X, S, B));
#ifndef FORGE_GEMM_I4_NO_C2
    Gptr<u32> C2MK = uni_g(x_i4_c2mk_mut_rt((u32*)X, S, B));
#endif
    const size_t at = digit_index<B, PLAN>(g, b, lane);
    L[at] = 0u;
    H[at] = 0u;
    if (lane == 0) {
        const size_t gi = (size_t)g * (size_t)B + (size_t)b;
        GS[gi] = 0.f;
        MK[gi] = 0u;
#ifndef FORGE_GEMM_I4_NO_C2
        C2MK[gi] = 0u;
#endif
    }
}

template <int C, int B, bool PLAN = false>
FORGE_FI void emit_group_i4(Gptr<u32> X, int g, int b, const float (&v)[8], float k) {
    constexpr int S = C / 32;
    const int lane = lane_id();
    u32 w[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#ifdef FORGE_GEMM_I4_NO_C2
        const float qf = fminf(__builtin_rintf(v[i] * k) + 128.f, 247.f);
#else
        const float qf = __builtin_rintf(v[i] * k) + 128.f;
#endif
        w[i & 1] = __builtin_amdgcn_cvt_pk_u8_f32(qf, (u32)(i >> 1), w[i & 1]);
    }
    w[0] ^= 0x80808080u;
    w[1] ^= 0x80808080u;
    const int s8 = dot4(w[1], 0x01010101u, dot4(w[0], 0x01010101u, 0));
    u32 lo, hi, c2;
    split_i8_digits8(w[0], w[1], lo, hi, c2);
    Gptr<u32> L = X;
    Gptr<u32> H = uni_g(x_i4_hi_mut_rt((u32*)X, S, B));
    Gptr<float> GS = uni_g(x_i4_gs_mut_rt((u32*)X, S, B));
    Gptr<u32> MK = uni_g(x_i4_mk_mut_rt((u32*)X, S, B));
    const size_t at = digit_index<B, PLAN>(g, b, lane);
    L[at] = lo;
    H[at] = hi;
#ifndef FORGE_GEMM_I4_NO_C2
    Gptr<u32> C2MK = uni_g(x_i4_c2mk_mut_rt((u32*)X, S, B));
    Gptr<u32> C2 = uni_g(x_i4_c2_mut_rt((u32*)X, S, B));
    if (c2 != 0u) C2[at] = c2;
    const u32 c2mk = ballot(c2 != 0u);
#endif
    const u32 mk = ballot(hi != 0u);
    const int gs = wsum32i(s8);
    if (lane == 0) {
        const size_t gi = (size_t)g * (size_t)B + (size_t)b;
        GS[gi] = (float)gs;
        MK[gi] = mk;
#ifndef FORGE_GEMM_I4_NO_C2
        C2MK[gi] = c2mk;
#endif
    }
}

template <int DIM, int B, int WV, bool PLAN = false>
FORGE_FI void quant_cols_i4(const float (&z)[Cols<DIM, WV>::NG][8], float k, Gptr<u32> X, int b, int w) {
    typedef Cols<DIM, WV> Cl;
#pragma unroll
    for (int i = 0; i < Cl::NG; ++i) {
        if (Cl::on(i, w)) {
            emit_group_i4<DIM, B, PLAN>(X, Cl::group(i, w), b, z[i], k);
        }
    }
}

template <int MT, bool PLAN = false>
__global__ void __launch_bounds__(256) k_pack_x_to_i4(const u32* x_i8_, u32* x_i4_, int S) {
    const Gptr<const u32> X8 = uni_g(x_i8_);
    Gptr<u32> X4 = uni_g(x_i4_);
    const int G = S / 8;
    const int b = rfl((int)blockIdx.x);
    const int w = rfl((int)(threadIdx.x >> 5));
    const int lane = lane_id();
    Gptr<u32> L = X4;
    Gptr<u32> H = uni_g(x_i4_hi_mut_rt(x_i4_, S, MT));
    Gptr<float> GS_out = uni_g(x_i4_gs_mut_rt(x_i4_, S, MT));
    Gptr<float> XS_out = uni_g(x_i4_scale_mut_rt(x_i4_, S, MT));
    Gptr<u32> MK = uni_g(x_i4_mk_mut_rt(x_i4_, S, MT));
#ifndef FORGE_GEMM_I4_NO_C2
    Gptr<u32> C2MK = uni_g(x_i4_c2mk_mut_rt(x_i4_, S, MT));
    Gptr<u32> C2 = uni_g(x_i4_c2_mut_rt(x_i4_, S, MT));
#endif
    const Gptr<const float> GS_in = uni_g((const float*)(x_i8_ + (size_t)(S * 8) * (size_t)MT));
    const Gptr<const float> XS_in = GS_in + (size_t)G * (size_t)MT;
    for (int g = w; g < G; g += 8) {
        const size_t at8 = (size_t)(g * 64 + lane * 2) * (size_t)MT + (size_t)b;
        const u32 w0 = X8[at8];
        const u32 w1 = X8[at8 + (size_t)MT];
        u32 lo, hi, c2;
        split_i8_digits8(w0, w1, lo, hi, c2);
        const size_t at4 = digit_index<MT, PLAN>(g, b, lane);
        L[at4] = lo;
        H[at4] = hi;
#ifndef FORGE_GEMM_I4_NO_C2
        if (c2 != 0u) C2[at4] = c2;
        const u32 c2mk = ballot(c2 != 0u);
#endif
        const u32 mk = ballot(hi != 0u);
        if (lane == 0) {
            const size_t gi = (size_t)g * (size_t)MT + (size_t)b;
            GS_out[gi] = GS_in[gi];
            MK[gi] = mk;
#ifndef FORGE_GEMM_I4_NO_C2
            C2MK[gi] = c2mk;
#endif
        }
    }
    if (w == 0 && lane == 0) XS_out[b] = XS_in[b];
}
"""

GATED_OUTS = ", ".join(f'"=&{{v[{Y_OUT[j][2 * k]}:{Y_OUT[j][2 * k] + 1}]}}"(y[{j * 4 + k}])' for j in range(4) for k in range(4))

GATED = """
FORGE_FI void gemm_i4_gated(
    const uint4* w, const SO* sp, const u32* X, int steps, int first,
    int rows, int up, int g0, int groups, int total_groups, u32* lw_, const float*& scale, const float*& lift, float*& out, u32& step, u32& lane4, float2 (&y)[16]) {
    const int tid = (int)threadIdx.x, lane = lane_id();
    const size_t base = digit_index<128, true>(g0, first, 0);
    const size_t mbase = (size_t)g0 * 128u + (size_t)first;
    const u32* x = x_i4_lo_rt(X) + base;
    const u32* xh = x_i4_hi_rt(X, steps, 128) + base;
    const u32* mk = x_i4_mk_rt(X, steps, 128) + mbase;
    const u32* c2mk = x_i4_c2mk_rt(X, steps, 128) + mbase;
    const u32* c2 = x_i4_c2_rt(X, steps, 128) + base;
    const float* gs = x_i4_gs_rt(X, steps, 128) + mbase;
#ifdef FORGE_LANES
    (void)tid;
    (void)lw_;
    (void)mk;
    (void)c2mk;
    (void)scale;
    (void)lift;
    (void)out;
    (void)step;
    (void)lane4;
    for (int j = 0; j < 4; ++j) {
        const int above = j / 2 * up, at = above + j % 2 * 32 + lane;
        const SO* const so = sp + (size_t)(above / 32 + j % 2) * (size_t)total_groups * 32u + lane;
        for (int i = 0; i < 8; ++i) {
            float sum = 0.f;
            for (int g = 0; g < groups; ++g) {
                int acc = 0;
                for (int sub = 0; sub < 32; ++sub) {
                    const uint4 four = w[(size_t)(g * 8 + sub / 4) * (size_t)rows + (size_t)at];
                    const u32 word[4] = {four.x, four.y, four.z, four.w};
                    const u32 code = word[sub % 4] ^ 0x88888888u;
                    const size_t k = digit_index<128, true>(g, i, sub);
                    acc = dot8(x[k], code, acc) + (dot8(xh[k], code, 0) << 4);
#ifndef FORGE_GEMM_I4_NO_C2
                    if ((c2mk[(size_t)g * 128u + (size_t)i] >> sub) & 1u) acc += dot8(c2[k], code, 0) << 4;
#endif
                }
                const SO by = so[(size_t)g * 32u];
                sum = __builtin_fmaf(__builtin_fmaf(gs[(size_t)g * 128u + (size_t)i], (float)by.o + 8.f, (float)acc), (float)by.s, sum);
            }
            (i % 2 ? y[j * 4 + i / 2].y : y[j * 4 + i / 2].x) = sum;
        }
    }
#else
    u32 ws = (u32)rows * 32u, sr = (u32)total_groups * 128u, n = (u32)groups;
    u32 up_scales = (u32)(up / 32 - 1) * sr, up_codes = (u32)up * 16u;
    const u32 lds = (u32)(uintptr_t)(LdsWord*)lw_;
    const int row = tid & 127, half = tid >> 7;
    u32 v_woff = (u32)half * (ws / 2) + (u32)((row & 63) + (row >> 6) * up) * 16u;
    u32 v_ldsw = kPlanPairs ? lds + (u32)lane * 8u + (u32)(row >> 5) * 512u + (u32)half * 2048u : lds + (u32)row * 40u + (u32)half * 16u;
    u32 v_ldsr = lds + (u32)lane * (kPlanPairs ? 8u : 40u);
    asm volatile(
        FORGE_GEMM_I4_ASM_128_G
        : @OUTS@,
          "+{s[0:1]}"(c2mk), "+{s[2:3]}"(c2), "+{s[4:5]}"(mk), "+{s36}"(n),
          "+{s[88:89]}"(w), "+{s[90:91]}"(x), "+{s[92:93]}"(gs), "+{s[94:95]}"(sp), "+{s[98:99]}"(xh),
          "+{s[96:97]}"(out), "+{s[102:103]}"(scale), "+{s[104:105]}"(lift), "+{s38}"(step), "+{v107}"(lane4)
        : "{s37}"(ws), "{s39}"(sr), "{s100}"(up_scales), "{s101}"(up_codes),
          "{v106}"(v_woff), "{v110}"(v_ldsw), "{v111}"(v_ldsr)
        : FORGE_GEMM_I4_CLOB_G);
#endif
}
""".replace("@OUTS@", GATED_OUTS)

HEADER_POST = GATED + """
template <int MT>
FORGE_FI void gemm_i4_u4_body_bid(
    const uint4* W_, const SO* so_, const u32* X_, float* out_,
    int nblk, int S, int P, int bid_, u32* lw_) {
    static_assert(MT == 128 || MT == 64);
    constexpr int NTT = MT / 64;
    const int tid = (int)threadIdx.x;
    const int lane = lane_id();
    const int wv = rfl((int)(threadIdx.x >> 5));
    const int rows = rfl(nblk * 32);
    const int G = rfl(S / 8);
    const int nrt = rfl((rows + 127) / 128);
    const int bid = rfl(bid_);
    const int tt = rfl((int)((u32)bid % (u32)NTT));
    const int rt = rfl((int)(((u32)bid / (u32)NTT) % (u32)nrt));
    const int p = (P == 1) ? 0 : rfl(bid / (NTT * nrt));
    const int n0 = rfl(rt * 128);
    const int tw = rfl(tt * 64 + wv * 8);
    const int g0 = (P == 1) ? 0 : rfl(p * G / P);
    const int g1 = (P == 1) ? G : rfl((p + 1) * G / P);
    const bool tail64 = (n0 + 64 >= rows);

    const u32* L_base = x_i4_lo_rt(X_);
    const u32* H_base = x_i4_hi_rt(X_, S, MT);
    const float* GS_base = x_i4_gs_rt(X_, S, MT);
    const u32* MK_base = x_i4_mk_rt(X_, S, MT);
    const u32* C2MK_base = x_i4_c2mk_rt(X_, S, MT);
    const u32* C2_base = x_i4_c2_rt(X_, S, MT);

#ifdef FORGE_LANES
    (void)tid;
    (void)lw_;
    const int jb_lim = tail64 ? 2 : 4;
    float y[4][8];
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 8; ++i) y[j][i] = 0.f;
    for (int g = g0; g < g1; ++g) {
        int acc_lo[4][8] = {};
        int acc_hi[4][8] = {};
        u32 mk_t[8] = {};
#ifndef FORGE_GEMM_I4_NO_C2
        u32 c2mk_t[8] = {};
#else
        (void)C2MK_base;
        (void)C2_base;
#endif
        for (int i = 0; i < 8; ++i) {
            mk_t[i] = MK_base[(size_t)g * (size_t)MT + (size_t)(tw + i)];
#ifndef FORGE_GEMM_I4_NO_C2
            c2mk_t[i] = C2MK_base[(size_t)g * (size_t)MT + (size_t)(tw + i)];
#endif
        }
        const u32 mk_p[4] = {mk_t[0] | mk_t[1], mk_t[2] | mk_t[3], mk_t[4] | mk_t[5], mk_t[6] | mk_t[7]};
        for (int st = 0; st < 8; ++st) {
            uint4 wq[4];
            for (int j = 0; j < jb_lim; ++j) {
                wq[j] = W_[(size_t)(g * 8 + st) * (size_t)rows + (size_t)(n0 + 32 * j + lane)];
                wq[j].x ^= 0x88888888u;
                wq[j].y ^= 0x88888888u;
                wq[j].z ^= 0x88888888u;
                wq[j].w ^= 0x88888888u;
            }
            const u32 warr[4][4] = {
                {wq[0].x, wq[0].y, wq[0].z, wq[0].w},
                {wq[1].x, wq[1].y, wq[1].z, wq[1].w},
                {wq[2].x, wq[2].y, wq[2].z, wq[2].w},
                {wq[3].x, wq[3].y, wq[3].z, wq[3].w},
            };
            for (int d = 0; d < 4; ++d) {
                const int sub = st * 4 + d;
                const size_t idx = (size_t)(g * 32 + sub) * (size_t)MT + (size_t)tw;
                for (int j = 0; j < jb_lim; ++j) {
                    for (int i = 0; i < 8; ++i) {
                        acc_lo[j][i] = dot8(L_base[idx + (size_t)i], warr[j][d], acc_lo[j][i]);
                    }
                    for (int pr = 0; pr < 4; ++pr) {
                        if ((mk_p[pr] >> sub) & 1u) {
                            for (int i = pr * 2; i < pr * 2 + 2; ++i) {
                                acc_hi[j][i] = dot8(H_base[idx + (size_t)i], warr[j][d], acc_hi[j][i]);
                            }
                        }
                    }
#ifndef FORGE_GEMM_I4_NO_C2
                    for (int i = 0; i < 8; ++i) {
                        if ((c2mk_t[i] >> sub) & 1u) {
                            acc_hi[j][i] = dot8(C2_base[idx + (size_t)i], warr[j][d], acc_hi[j][i]);
                        }
                    }
#endif
                }
            }
        }
        for (int j = 0; j < jb_lim; ++j) {
            const SO sq = so_[((size_t)((n0 >> 5) + j) * (size_t)G + (size_t)g) * 32u + (size_t)lane];
            const float sc = (float)sq.s;
            const float of = (float)sq.o;
            for (int i = 0; i < 8; ++i) {
                const float gsf = GS_base[(size_t)g * (size_t)MT + (size_t)(tw + i)];
                const int acc_s = acc_lo[j][i] + (acc_hi[j][i] << 4);
#ifdef FORGE_GEMM_I4_NO_C2
                const float of8 = __builtin_fmaf(1.0f, of, 8.0f);
                const float term = __builtin_fmaf(gsf, of8, (float)acc_s);
#else
                const float acc_u = __builtin_fmaf(gsf, 8.0f, (float)acc_s);
                const float term = __builtin_fmaf(gsf, of, acc_u);
#endif
                y[j][i] = __builtin_fmaf(term, sc, y[j][i]);
            }
        }
    }
    for (int j = 0; j < jb_lim; ++j) {
        for (int i = 0; i < 8; ++i) {
            out_[((size_t)p * (size_t)MT + (size_t)(tw + i)) * (size_t)rows + (size_t)(n0 + 32 * j + lane)] = y[j][i];
        }
    }
#else
    const size_t xo = (size_t)g0 * 32u * (size_t)MT + (size_t)tw;
    const size_t go = (size_t)g0 * (size_t)MT + (size_t)tw;
    const int row = tid & 127;
    const int r_eff = (tail64 && row >= 64) ? (row - 64) : row;
    const int stp = tid >> 7;
    constexpr u32 RB = 40u;
    const u32 lds = (u32)(uintptr_t)(LdsWord*)lw_;
    const uint4* w = uni(W_) + (size_t)(g0 * 8) * (size_t)rows + (size_t)n0;
    const u32* x = uni(L_base) + xo;
    const u32* xh = uni(H_base) + xo;
    const u32* mk = uni(MK_base) + go;
    const u32* c2mk = uni(C2MK_base) + go;
    const u32* c2 = uni(C2_base) + xo;
    const float* gs = uni(GS_base) + go;
    const SO* sp = uni(so_) + ((size_t)(n0 >> 5) * (size_t)G + (size_t)g0) * 32u;
    float* o = uni(out_) + ((size_t)p * (size_t)MT + (size_t)tw) * (size_t)rows + (size_t)n0;
    u32 ws = (u32)rows * 32u;
    u32 rb_flag = ((u32)rows * 4u) | (tail64 ? 1u : 0u);
    u32 n = (u32)(g1 - g0);
    u32 sr = (u32)G * 128u;
    u32 v_woff = (u32)(stp * rows + r_eff) * 16u;
    u32 v_loff = (u32)lane * 4u;
    u32 v_ldsw = lds + (u32)row * RB + (u32)stp * 16u;
    u32 v_ldsr = lds + (u32)lane * RB;
    if constexpr (MT == 128) {
        asm volatile(
            FORGE_GEMM_I4_ASM_128
            : "+{s[0:1]}"(c2mk), "+{s[2:3]}"(c2), "+{s[4:5]}"(mk), "+{s36}"(n),
              "+{s[88:89]}"(w), "+{s[90:91]}"(x), "+{s[92:93]}"(gs), "+{s[94:95]}"(sp),
              "+{s[96:97]}"(o), "+{s[98:99]}"(xh)
            : "{s37}"(ws), "{s38}"(rb_flag), "{s39}"(sr),
              "{v106}"(v_woff), "{v107}"(v_loff), "{v110}"(v_ldsw), "{v111}"(v_ldsr)
            : FORGE_GEMM_I4_CLOB);
    } else {
        asm volatile(
            FORGE_GEMM_I4_ASM_64
            : "+{s[0:1]}"(c2mk), "+{s[2:3]}"(c2), "+{s[4:5]}"(mk), "+{s36}"(n),
              "+{s[88:89]}"(w), "+{s[90:91]}"(x), "+{s[92:93]}"(gs), "+{s[94:95]}"(sp),
              "+{s[96:97]}"(o), "+{s[98:99]}"(xh)
            : "{s37}"(ws), "{s38}"(rb_flag), "{s39}"(sr),
              "{v106}"(v_woff), "{v107}"(v_loff), "{v110}"(v_ldsw), "{v111}"(v_ldsr)
            : FORGE_GEMM_I4_CLOB);
    }
#endif
}

template <int MT>
__global__ void __launch_bounds__(kGemmI4Threads) k_gemm_i4_u4(
    const uint4* W_, const SO* so_, const u32* X_, float* out_, int nblk, int S, int P) {
    __shared__ __attribute__((aligned(16))) u32 lw_[kGemmI4LdsWords];
    gemm_i4_u4_body_bid<MT>(W_, so_, X_, out_, nblk, S, P, (int)blockIdx.x, lw_);
}

template <int MT>
__global__ void __launch_bounds__(kGemmI4Threads) k_gemm_i4_u4_pair(
    const uint4* W0_, const SO* so0_, float* out0_,
    const uint4* W1_, const SO* so1_, float* out1_,
    const u32* X_, int nblk, int S, int P) {
    __shared__ __attribute__((aligned(16))) u32 lw_[kGemmI4LdsWords];
    const bool h1 = rfl((int)blockIdx.y) != 0;
    gemm_i4_u4_body_bid<MT>(
        h1 ? W1_ : W0_, h1 ? so1_ : so0_, X_, h1 ? out1_ : out0_,
        nblk, S, P, (int)blockIdx.x, lw_);
}

template <int MT>
__global__ void __launch_bounds__(kGemmI4Threads) k_gemm_i4_u4_hetero_pair(
    const uint4* W0_, const SO* so0_, const u32* X0_, float* out0_, int nblk0, int S0, int grid0,
    const uint4* W1_, const SO* so1_, const u32* X1_, float* out1_, int nblk1, int S1, int P) {
    __shared__ __attribute__((aligned(16))) u32 lw_[kGemmI4LdsWords];
    const int b = rfl((int)blockIdx.x);
    const bool h1 = b >= grid0;
    gemm_i4_u4_body_bid<MT>(
        h1 ? W1_ : W0_, h1 ? so1_ : so0_, h1 ? X1_ : X0_, h1 ? out1_ : out0_,
        h1 ? nblk1 : nblk0, h1 ? S1 : S0, P, h1 ? (b - grid0) : b, lw_);
}

constexpr int kGemmI4PlanWords = 8;

template <bool GATED>
__global__ void __launch_bounds__(kGemmI4Threads) k_gemm_i4_plan(
    const u32* plan, int sides, const uint4* w0, const uint4* w1, const uint4* w2, const SO* s0, const SO* s1, const SO* s2,
    const float* l0, const float* l1, const float* l2, const u32* x01, const u32* x2, float* o0, float* o1, float* o2, float* o3 = nullptr) {
    __shared__ __attribute__((aligned(16))) u32 lw_[kPlanPairs ? 4096 : kGemmI4LdsWords];
    const int lane = lane_id(), id = rfl((int)blockIdx.x);
    const u32 FORGE_AS4* const t = (const u32 FORGE_AS4*)uni(plan) + id / sides * kGemmI4PlanWords;
    const bool one = rfl(t[0] == 1), two = rfl(t[0] == 2);
    const int at = (int)t[1], rows = (int)t[3] / 32, groups = (int)t[6], up = GATED ? (int)t[7] : 64;
    const int g0 = GATED ? 0 : rfl((t[5] >> 16) ? (int)(t[5] & 0xFFFFu) : 0);
    const int total_groups = GATED ? groups : rfl((t[5] >> 16) ? (int)(t[5] >> 16) : groups);
    const int out_sel = GATED ? 0 : rfl((int)t[7]);
    const int first = rfl(id % sides * 64 + ((int)threadIdx.x >> 5) * 8);
    const u32* const X = uni(two ? x2 : x01);
    const float* scale = x_i4_scale_rt(X, total_groups * 8, 128) + first;
    const float* lift = uni(two ? l2 : one ? l1 : l0) + at;
    u32 apart = t[4], lane4 = (u32)lane * 4u;
    float* const obase = GATED ? (two ? o2 : one ? o1 : o0) : (out_sel == 3 ? o3 : out_sel == 2 ? o2 : out_sel == 1 ? o1 : (two ? o2 : one ? o1 : o0));
    float* out = uni(obase) + t[2] + (size_t)first * (apart / 4);
    float2 y[16];
    gemm_i4_gated(
        uni(two ? w2 : one ? w1 : w0) + at + (size_t)(g0 * 8) * (size_t)rows,
        uni(two ? s2 : one ? s1 : s0) + ((size_t)(at / 32) * (size_t)total_groups + (size_t)g0) * 32u,
        X, total_groups * 8, first, rows, up, g0, groups, total_groups, lw_, scale, lift, out, apart, lane4, y);
    float more[4];
    if (!GATED && g0 != 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) more[j] = 0.f;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) more[j] = *(Gptr<const float>)((Gptr<const uint8_t>)lift + (GATED && j > 1 ? (size_t)(t[7] - 64) * 4 : 0) + lane4 + j * 128);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float f = ((const float FORGE_AS4*)scale)[i];
        const Gptr<uint8_t> row = (Gptr<uint8_t>)out + (size_t)i * apart;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = i & 1 ? y[j * 4 + i / 2].y : y[j * 4 + i / 2].x;
        if constexpr (GATED) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float g = fmaf(v[j], f, more[j]);
                *(Gptr<float>)(row + lane4 + j * 128) = (g * sigmn(g)) * fmaf(v[j + 2], f, more[j + 2]);
            }
        } else
#pragma unroll
            for (int j = 0; j < 4; ++j) *(Gptr<float>)(row + lane4 + j * 128) = fmaf(v[j], f, more[j]);
    }
}

template <int WG>
__global__ void __launch_bounds__(WG) k_gemm_i4_mean(const uint4* codes, const SO* scales, const float* mid, float* out, int rows, int cols) {
    const int row = (int)(blockIdx.x * WG + threadIdx.x);
    if (row >= rows) return;
    const int groups = cols / 256;
    float all = 0.f;
    for (int g = 0; g < groups; ++g) {
        const SO by = scales[((size_t)(row / 32) * groups + g) * 32 + row % 32];
        const float s = (float)by.s, o = (float)by.o;
        float sum = 0.f, plain = 0.f;
        for (int st = 0; st < 8; ++st) {
            const uint4 w = codes[(size_t)(g * 8 + st) * rows + row];
            const u32 word[4] = {w.x, w.y, w.z, w.w};
            for (int c = 0; c < 32; ++c) {
                const float m = mid[g * 256 + st * 32 + c];
                sum += (float)(word[c / 8] >> (c % 8 * 4) & 15u) * m;
                plain += m;
            }
        }
        all += s * (sum + o * plain);
    }
    out[row] = all;
}

}
"""


def generate(out_path):
    parts = [HEADER_PRE, "\n#ifndef FORGE_LANES\n", build_clobber()]
    for sk in (2, 1, 4):
        parts.append(f"#if FORGE_GEMM_I4_SKIP == {sk}\n")
        parts.append(build_asm_head(128, sk, True))
        parts.append(build_asm_head(64, sk, True))
        parts.append(build_asm_head(128, sk, True, True))
        parts.append(f"#define FORGE_GEMM_I4_ASM_128_G FORGE_GEMM_I4_HEAD_128_S{sk}_XG FORGE_GEMM_I4_TAIL_128_S{sk}_XG\n")
        parts.append("#ifndef FORGE_GEMM_I4_NO_C2\n")
        parts.append(build_asm_tail(128, sk, True, False))
        parts.append(build_asm_tail(128, sk, True, False, True))
        parts.append(build_asm_tail(64, sk, True, False))
        parts.append("#else\n")
        parts.append(build_asm_tail(128, sk, True, True))
        parts.append(build_asm_tail(128, sk, True, True, True))
        parts.append(build_asm_tail(64, sk, True, True))
        parts.append("#endif\n")
        parts.append(f"#define FORGE_GEMM_I4_ASM_128 FORGE_GEMM_I4_HEAD_128_S{sk}_X FORGE_GEMM_I4_TAIL_128_S{sk}_X\n")
        parts.append(f"#define FORGE_GEMM_I4_ASM_64 FORGE_GEMM_I4_HEAD_64_S{sk}_X FORGE_GEMM_I4_TAIL_64_S{sk}_X\n")
        parts.append("#endif\n")
    parts.append("#endif\n")
    parts.append(HEADER_POST)
    pathlib.Path(out_path).write_text("".join(parts), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    here = pathlib.Path(__file__).resolve().parent
    generate(here / "ops" / "rdna2_gemm_i4.cuh")
