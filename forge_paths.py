"""Where Forge finds its toolchain, models and build outputs. Every location is an environment variable with a default inside the checkout.

  FORGE_HOME        build outputs and scratch files      <repo>/build
  FORGE_MODELS_DIR  model weights and packed weights     <repo>/models
  FORGE_ROCM        ROCm/HIP SDK root                    HIP_PATH, then ROCM_PATH
  FORGE_HIP_BIN     folder with the amdhip64_7.dll to load at run time     $FORGE_ROCM/bin
  FORGE_REF_DIR     reference logits and residuals       $FORGE_HOME/ref
  FORGE_ISA_TXT     text of AMD's RDNA 2 ISA guide, for the instruction-name audit (optional)
  FORGE_CXX         C++20 compiler for the host tests    clang++ of the SDK, then PATH
"""
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _folder(name, default):
    return Path(os.environ.get(name) or default).resolve()


HOME = _folder("FORGE_HOME", ROOT / "build")
MODELS = _folder("FORGE_MODELS_DIR", ROOT / "models")
REFS = _folder("FORGE_REF_DIR", HOME / "ref")
OPS = HOME / "ops"
_sdk = os.environ.get("FORGE_ROCM") or os.environ.get("HIP_PATH") or os.environ.get("ROCM_PATH")
ROCM = Path(_sdk) if _sdk else None
HIP_BIN = Path(os.environ["FORGE_HIP_BIN"]) if os.environ.get("FORGE_HIP_BIN") else ROCM / "bin" if ROCM else None


def llvm_tool(name):
    for folder in (ROCM / "lib/llvm/bin", ROCM / "bin") if ROCM else ():
        for tool in (folder / f"{name}.exe", folder / name):
            if tool.exists():
                return tool
    found = shutil.which(name)
    return Path(found) if found else None


def cxx():
    named = os.environ.get("FORGE_CXX")
    return Path(named) if named else llvm_tool("clang++")


def isa_names():
    """Every name in the ISA guide's text, or None when FORGE_ISA_TXT is not set."""
    path = os.environ.get("FORGE_ISA_TXT")
    if not path:
        return None
    text = Path(path).read_text(encoding="utf-8", errors="replace").upper()
    return set(re.findall(r"[A-Z][A-Z0-9_]+", re.sub(r"_\s*\n\s*", "_", text)))


def hip_env(**more):
    """The environment for a program that loads HIP: FORGE_HIP_BIN goes first on PATH."""
    env = dict(os.environ, **more)
    if HIP_BIN:
        env["PATH"] = str(HIP_BIN) + os.pathsep + env.get("PATH", "")
    return env
