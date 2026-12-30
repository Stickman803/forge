import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import forge_paths

OUT = pathlib.Path(os.environ.get("OUT", forge_paths.OPS))
CHIPS = ("gfx1031", "gfx1032")


def code(name, chip):
    return (OUT / f"{name}.{chip}.s").read_text()


def known():
    return forge_paths.isa_names()


def unnamed(used, known):
    return [] if known is None else sorted(m for m in used if m.upper() not in known)


def flat(text):
    kernels = re.findall(r"^(_Z\w+):.*?^\.Lfunc_end\d+:", text, re.M | re.S)
    bodies = re.findall(r"^_Z\w+:(.*?)^\.Lfunc_end\d+:", text, re.M | re.S)
    return {k: len(re.findall(r"^\s+flat_\w+", b, re.M)) for k, b in zip(kernels, bodies)}


def check(name, chip, known):
    text = code(name, chip)
    used = {re.sub(r"_(e32|e64|dpp|dpp8|sdwa)$", "", m) for m in re.findall(r"^\s+((?:[vs]|ds|global|flat|scratch|buffer|image)_[a-z0-9_]+)\b", text, re.M)}
    missing = unnamed(used, known)
    found = {k: n for k, n in flat(text).items() if n}
    loose = len(re.findall(r"^\s+flat_", text, re.M))
    print(chip, name, len(used), "instructions, not in the ISA text:", missing or ("not checked, FORGE_ISA_TXT is not set" if known is None else "none"), "- flat memory instructions:", found or loose or "none")
    return len(missing) + (not used) + loose


def control():
    missed = [f"{chip} {k}" for chip in CHIPS for k, n in flat(code("control", chip)).items() if not n]
    print("control: flat memory instructions seen in", "every kernel" if not missed else f"all but {missed}")
    return len(missed) + any(len(flat(code("control", chip))) != 4 for chip in CHIPS)


if __name__ == "__main__":
    names_known = known()
    names = sys.argv[1:] or ["ops", "layers"]
    sys.exit(bool(sum(check(n, c, names_known) for n in names for c in CHIPS) + (control() if "layers" in names else 0)))
