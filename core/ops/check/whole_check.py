import pathlib
import re
import sys

import args_check
import isa_check

OWN = {"signed char", "strata::kernels::side::Q81", "forge::qwen4::whole::search::Work"}
FOLDS = {"strata::kernels::side::lp2::fold_kernel": 0, "strata::kernels::side::lp2::ple_fold": 0, "strata::kernels::side::pp::peer_kernel": 16}
TABLES = {"gfx1031": FOLDS | {f"strata::kernels::side::lp2::prog_kernel<{t}>": 144 for t in range(1, 9)} | {"strata::kernels::side::pp40::peer_kernel": 16, "forge::qwen4::whole::k_conv_keep": 0, "forge::qwen4::whole::k_tail": 0},
          "gfx1032": FOLDS}


def short(signature):
    return re.sub(r"^void ", "", signature.split("(", 1)[0])


def refused(signature, args, info, tables):
    name = short(signature)
    found = args_check.faults(signature, args, info)
    if name not in tables:
        return found
    return [f"uses {info['private_segment_fixed_size']} bytes of scratch memory, {tables[name]} are known"] if int(info["private_segment_fixed_size"]) > tables[name] or info["uses_dynamic_stack"] != "false" else []


def main(out, chip):
    tables = TABLES[chip]
    text = (pathlib.Path(out) / f"whole.{chip}.s").read_text()
    args_check.PLAIN |= OWN
    found = args_check.kernels(text)
    names = args_check.demangle(list(found))
    wrong = [f"{names[k]}: {f}" for k, (args, info) in found.items() for f in refused(names[k], args, info, tables)]
    strict = {short(names[k]) for k, (args, info) in found.items() if refused(names[k], args, info, {})}
    odd = sorted(strict ^ set(tables))
    used = {re.sub(r"_(e32|e64|dpp|dpp8|sdwa)$", "", m) for m in re.findall(r"^\s+((?:[vs]|ds|global|flat|scratch|buffer|image)_[a-z0-9_]+)\b", text, re.M)}
    missing = isa_check.unnamed(used, isa_check.known())
    print(chip, "whole", len(found), "kernels,", len(strict), "read their buffers from a table - wrong:", len(wrong), "- table list out of date:", odd or "no", "- not in the ISA text:", missing or "none")
    for w in wrong:
        print("  ", w)
    return bool(wrong or odd or missing or not found)


if __name__ == "__main__":
    sys.exit(max([main(sys.argv[1], chip) for chip in TABLES]))
