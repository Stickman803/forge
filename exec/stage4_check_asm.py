import pathlib
import re
import sys


def main():
    out = pathlib.Path(sys.argv[1])
    name = sys.argv[2]
    check_dir = pathlib.Path(sys.argv[3])
    sys.path.insert(0, str(check_dir))
    import args_check
    import isa_check

    args_check.OUT = out
    host = args_check.launched(name)
    known = isa_check.known()
    bad = 0
    print(f"host_syms={len(host)}")
    for chip in ("gfx1031", "gfx1032"):
        text = (out / f"{name}.{chip}.s").read_text(encoding="utf-8")
        found = args_check.kernels(text)
        names = args_check.demangle(list(found))
        lost = host ^ set(found)
        wrong = [f"{names[k]}: {f}" for k, (args, info) in found.items() for f in args_check.faults(names[k], args, info)]
        bufs = sum(a["value_kind"] == "global_buffer" for args, _ in found.values() for a in args)
        blocks = re.split(r"\n  - (?=\.a)", text[text.index("amdhsa.kernels:"):])[1:]
        vs = sum(int(re.search(r"\.vgpr_spill_count:\s+(\d+)", b).group(1)) for b in blocks)
        ss = sum(int(re.search(r"\.sgpr_spill_count:\s+(\d+)", b).group(1)) for b in blocks)
        priv = sum(int(re.search(r"\.private_segment_fixed_size:\s+(\d+)", b).group(1)) for b in blocks)
        dyn = sum(re.search(r"\.uses_dynamic_stack:\s+(\S+)", b).group(1) != "false" for b in blocks)
        max_v = max(int(i["vgpr_count"]) for _, i in found.values())
        used = {re.sub(r"_(e32|e64|dpp|dpp8|sdwa)$", "", m) for m in re.findall(r"^\s+((?:[vs]|ds|global|flat|scratch|buffer|image)_[a-z0-9_]+)\b", text, re.M)}
        missing = isa_check.unnamed(used, known)
        fls = {k: n for k, n in isa_check.flat(text).items() if n}
        loose = len(re.findall(r"^\s+flat_", text, re.M))
        print(f"{chip} {name}: kernels={len(found)} buf_args={bufs} max_vgpr={max_v} wrong={len(wrong)} lost={len(lost)} vs={vs} ss={ss} priv={priv} dyn={dyn}")
        print(f"{chip} ISA: used={len(used)} missing={missing or 'none'} flat={fls or loose or 'none'}")
        for x in wrong:
            print("  WRONG:", x)
        for x in sorted(lost):
            print("  LOST:", x)
        bad += len(wrong) + len(lost) + vs + ss + priv + dyn + len(missing) + len(fls) + loose + (not found) + (not used)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
