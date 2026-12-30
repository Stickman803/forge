import pathlib
import sys


def main():
    out, check = map(pathlib.Path, sys.argv[1:3])
    sys.path.insert(0, str(check))
    import args_check
    import isa_check

    args_check.OUT = out
    isa_check.code = lambda name, chip: (out / f"{name}.{chip}.s").read_text()
    bad = args_check.check("minicpmo55") + args_check.control()
    known = isa_check.known()
    bad += sum(isa_check.check("minicpmo55", chip, known) for chip in isa_check.CHIPS) + isa_check.control()
    for name, (args, info) in args_check.kernels((out / "minicpmo55.gfx1031.s").read_text()).items():
        print(f"{info['vgpr_count']:>4} vgprs  {args_check.demangle([name])[name].split('(')[0][:110]}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
