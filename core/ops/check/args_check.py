import os
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import forge_paths

OUT = pathlib.Path(os.environ.get("OUT", forge_paths.OPS))
PLAIN = {"float", "_Float16", "int", "unsigned int", "unsigned char", "unsigned short", "unsigned long", "unsigned long long", "HIP_vector_type<float, 2u>", "HIP_vector_type<unsigned int, 2u>", "HIP_vector_type<unsigned int, 4u>",
         "forge::SO", "forge::ops::PageRef", "forge::ops::PlanHead", "forge::ops::ChunkHead", "forge::ops::ChunkRun", "forge::ops::PlaneCall", "forge::layer::Chain<4>"}


def demangle(names):
    done = subprocess.run([forge_paths.llvm_tool("llvm-cxxfilt")], input="\n".join(names), capture_output=True, text=True, check=True)
    return dict(zip(names, done.stdout.splitlines()))


def kernels(text):
    out = {}
    for block in re.split(r"\n  - (?=\.a)", text[text.index("amdhsa.kernels:"):])[1:]:
        args = [dict(re.findall(r"\.(\w+):\s+(\S+)", a)) for a in re.split(r"\n      - ", block.split("\n    .", 1)[0])[1:]]
        out[re.search(r"^    \.name:\s+(\S+)", block, re.M)[1]] = args, {k: re.search(rf"^    \.{k}:\s+(\S+)", block, re.M)[1] for k in ("private_segment_fixed_size", "uses_dynamic_stack", "vgpr_spill_count", "vgpr_count")}
    return out


def params(signature):
    depth, start, out = 0, None, []
    for i, c in enumerate(signature):
        if c == "(" and depth == 0 and start is None:
            start = i + 1
        elif c == "<" or c == "(":
            depth += 1
        elif c in ">)":
            if c == ")" and depth == 0:
                return out + [signature[start:i].strip()]
            depth -= 1
        elif c == "," and depth == 0 and start is not None:
            out.append(signature[start:i].strip())
            start = i + 1
    raise ValueError(signature)


def faults(signature, args, info):
    want, bad = params(signature), []
    seen = [a for a in args if not a["value_kind"].startswith("hidden_")]
    if len(want) != len(seen):
        return [f"{len(want)} parameters but {len(seen)} compiled arguments"]
    for i, (p, a) in enumerate(zip(want, seen)):
        if p.endswith("*"):
            to = re.sub(r"\b(const|volatile)\b", "", p[:-1]).strip()
            if a["value_kind"] != "global_buffer" or a["size"] != "8":
                bad.append(f"argument {i}, {p}, is not a buffer to the runtime")
            if to not in PLAIN:
                bad.append(f"argument {i} points at {to}, which may hold pointers")
        elif a["value_kind"] != "by_value" or int(a["size"]) > 4:
            bad.append(f"argument {i}, {p}, is {a['size']} bytes by value and could hide a pointer")
    if info["private_segment_fixed_size"] != "0" or info["uses_dynamic_stack"] != "false" or info["vgpr_spill_count"] != "0":
        bad.append("uses scratch memory")
    return bad


def launched(name):
    return {s.decode() for s in re.findall(rb"(_Z\w+)(?=\0)", (OUT / f"{name}.obj").read_bytes())}


def check(name):
    bad = 0
    host = launched(name)
    for chip in ("gfx1031", "gfx1032"):
        found = kernels((OUT / f"{name}.{chip}.s").read_text())
        names = demangle(list(found))
        lost = host ^ set(found)
        wrong = [f"{names[k]}: {f}" for k, (args, info) in found.items() for f in faults(names[k], args, info)]
        buffers = sum(a["value_kind"] == "global_buffer" for args, _ in found.values() for a in args)
        print(chip, name, len(found), "kernels,", buffers, "buffer arguments, most vector registers", max(int(i["vgpr_count"]) for _, i in found.values()), "- wrong:", len(wrong), "- launched but not compiled or the reverse:", len(lost))
        for w in [*wrong, *sorted(lost)]:
            print("  ", w)
        bad += len(wrong) + len(lost) + (not found)
    return bad


def control():
    found = kernels((OUT / "control.gfx1031.s").read_text())
    names = demangle(list(found))
    passed = [names[k] for k, (args, info) in found.items() if not faults(names[k], args, info)]
    print("control:", len(found) - len(passed), "of", len(found), "kernels that hide a buffer in a struct, a table or a number are refused", *passed)
    return len(passed) + (len(found) != 4)


if __name__ == "__main__":
    which = sys.argv[1:] or ["ops", "layers"]
    sys.exit(bool(sum(map(check, which)) + (control() if "layers" in which else 0)))
