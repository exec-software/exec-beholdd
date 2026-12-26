#!/usr/bin/env python3
"""Reassemble the three wave64 vision operators without executing any shader."""

import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile


KERNELS = Path(__file__).resolve().parents[1] / "crates/beholdd-backend/src/hag/kernels"
LLVM = Path(os.environ.get("BEHOLDD_LLVM_BIN", ""))
TARGET = ["--mcpu=gfx1151", "--mattr=+wavefrontsize64,-wavefrontsize32"]


def llvm(name, *args):
    return subprocess.check_output([LLVM / name, *args], text=True)


def check(source, temporary, tag):
    name = f"vision_{tag}_gfx1151"
    words = source.split(f"const {tag.upper()}: &[u32] = &[", 1)[1].split("];", 1)[0]
    expected = b"".join(
        struct.pack("<I", int(word, 0)) for word in words.split(",") if word.strip()
    ) + bytes.fromhex("00009fbf") * 64
    obj = temporary / f"{name}.o"
    binary = temporary / f"{name}.bin"
    llvm("llvm-mc", "--triple=amdgcn-amd-amdhsa", *TARGET, "--filetype=obj",
         KERNELS / f"{name}.s", "-o", obj)
    llvm("llvm-objcopy", "--dump-section", f".text={binary}", obj)
    if len(expected) > 4096 or binary.read_bytes() != expected:
        raise ValueError(f"{name} has inconsistent or oversized instruction bytes")
    if "R_AMDGPU" in llvm("llvm-objdump", "--reloc", obj):
        raise ValueError(f"{name} needs relocation")
    text = llvm("llvm-objdump", "--disassemble", *TARGET, obj)
    if any(op in text for op in ("<unknown>", "flat_", "global_", "ds_", "v_fma_f32", "v_mac")):
        raise ValueError(f"{name} contains an unexpected instruction")
    for low, high in re.findall(r"\bv\[?(\d+)(?::(\d+))?\]?", text):
        if max(int(low), int(high or low)) >= 8:
            raise ValueError(f"{name} exceeds the eight-VGPR ABI")
    for line in text.splitlines():
        if "buffer_store" in line or (tag != "layer_norm" and "buffer_load" in line):
            if "s[8:11]" not in line:
                raise ValueError(f"{name} uses an unexpected descriptor in {line}")
    print(f"{name} matches all {len(expected)} bytes")


def main():
    source = (KERNELS / "vision_ops.rs").read_text()
    with tempfile.TemporaryDirectory(prefix="beholdd-vision-") as tmp:
        for tag in ("layer_norm", "tanh_gelu", "gaussian_gelu"):
            check(source, Path(tmp), tag)


if __name__ == "__main__":
    main()
