import pathlib
import re
import sys


def main():
    out = pathlib.Path(sys.argv[1])
    chk = pathlib.Path(sys.argv[2])
    sys.path.insert(0, str(chk))
    import args_check
    import isa_check
    args_check.OUT = out
    isa_check.code = lambda n, c: (out / f"{n}.{c}.s").read_text()
    names = ["hip_glimmer_3card_unified"]
    ba = sum(map(args_check.check, names)) + args_check.control()
    known = isa_check.known()
    bi = sum(isa_check.check(n, c, known) for n in names for c in isa_check.CHIPS) + isa_check.control()
    spill_bad = 0
    for c in ("gfx1031", "gfx1032"):
        text = (out / f"hip_glimmer_3card_unified.{c}.s").read_text()
        raw = args_check.kernels(text)
        dm = args_check.demangle(list(raw))
        sg = {}
        for blk in re.split(r"\n  - (?=\.a)", text[text.index("amdhsa.kernels:"):])[1:]:
            kn = re.search(r"^    \.name:\s+(\S+)", blk, re.M)[1]
            m = re.search(r"^    \.sgpr_spill_count:\s+(\S+)", blk, re.M)
            sg[kn] = m[1] if m else "0"
        vs = sum(int(i["vgpr_spill_count"]) for _, i in raw.values())
        ss = sum(int(sg.get(k, "0")) for k in raw)
        priv = sum(int(i["private_segment_fixed_size"]) for _, i in raw.values())
        dyn = sum(i["uses_dynamic_stack"] != "false" for _, i in raw.values())
        mx = max(int(i["vgpr_count"]) for _, i in raw.values())
        print(f"SPILL_SUMMARY {c} kernels={len(raw)} max_vgpr={mx} vs={vs} ss={ss} priv={priv} dyn={dyn}")
        for k, (_, i) in raw.items():
            ss_k = sg.get(k, "0")
            if i["vgpr_spill_count"] != "0" or ss_k != "0" or i["private_segment_fixed_size"] != "0" or i["uses_dynamic_stack"] != "false":
                print(f"  SPILL {c} {dm[k]} vgpr={i['vgpr_count']} vs={i['vgpr_spill_count']} ss={ss_k} priv={i['private_segment_fixed_size']} dyn={i['uses_dynamic_stack']}")
                spill_bad += 1
    sys.exit(bool(ba + bi + spill_bad))


if __name__ == "__main__":
    main()
