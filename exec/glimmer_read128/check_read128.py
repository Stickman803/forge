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
    names = ["glimmer_read128"]
    ba = sum(map(args_check.check, names))
    known = isa_check.known()
    bi = sum(isa_check.check(n, c, known) for n in names for c in isa_check.CHIPS)
    print("SPILLS_TABLE")
    spill_bad = 0
    for c in ("gfx1031", "gfx1032"):
        text = (out / f"glimmer_read128.{c}.s").read_text()
        raw = args_check.kernels(text)
        dm = args_check.demangle(list(raw))
        sgpr_spills = {}
        for block in re.split(r"\n  - (?=\.a)", text[text.index("amdhsa.kernels:"):])[1:]:
            kname = re.search(r"^    \.name:\s+(\S+)", block, re.M)[1]
            m = re.search(r"^    \.sgpr_spill_count:\s+(\S+)", block, re.M)
            sgpr_spills[kname] = m[1] if m else "0"
        for m, (_, i) in raw.items():
            short = dm[m].split("(")[0].replace("forge::read128::", "")
            ss = sgpr_spills.get(m, "0")
            vs = i["vgpr_spill_count"]
            priv = i["private_segment_fixed_size"]
            dyn = i["uses_dynamic_stack"]
            if vs != "0" or ss != "0" or priv != "0" or dyn != "false":
                spill_bad += 1
            print(f"{c} {short} vgpr={i['vgpr_count']} vs={vs} ss={ss} priv={priv} dyn={dyn}")
    sys.exit(bool(ba + bi + spill_bad))

if __name__ == "__main__":
    main()
