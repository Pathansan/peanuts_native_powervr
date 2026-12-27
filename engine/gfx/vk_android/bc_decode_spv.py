#!/usr/bin/env python3
"""Compile bc_decode.comp with NDK glslc into vka_bc_decode_spv.h."""
import glob
import os
import shutil
import struct
import subprocess
import sys
import tempfile


def find_glslc(ndk_root):
    if ndk_root:
        for p in sorted(glob.glob(os.path.join(ndk_root, "shader-tools", "*", "glslc*"))):
            if os.path.isfile(p) and os.access(p, os.X_OK):
                return p
    return shutil.which("glslc")


def main():
    if len(sys.argv) < 3:
        sys.stderr.write("usage: bc_decode_spv.py <bc_decode.comp> <out.h> [ndk_root]\n")
        return 2
    comp_path, out_h = sys.argv[1], sys.argv[2]
    ndk_root = sys.argv[3] if len(sys.argv) > 3 else ""
    os.makedirs(os.path.dirname(os.path.abspath(out_h)), exist_ok=True)
    glslc = find_glslc(ndk_root)
    if not glslc:
        text = "// glslc not found: GPU BCn transcode disabled\n#pragma once\n#define PN_HAS_BC_GPU_SPV 0\n"
        open(out_h, "w", encoding="utf-8").write(text)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        spv = os.path.join(tmp, "bc_decode.spv")
        subprocess.run(
            [glslc, "-O", "--target-env=vulkan1.1", "-o", spv, comp_path],
            check=True,
        )
        data = open(spv, "rb").read()
    words = struct.unpack("<%dI" % (len(data) // 4), data)
    lines = [
        "// Generated from bc_decode.comp with glslc -O --target-env=vulkan1.1. Do not edit.",
        "#pragma once",
        "#include <stdint.h>",
        "#define PN_HAS_BC_GPU_SPV 1",
        f"static const uint32_t SPV_BC_DECODE[{len(words)}] = {{",
    ]
    for i in range(0, len(words), 12):
        lines.append("    " + ", ".join("0x%08x" % w for w in words[i : i + 12]) + ",")
    lines.append("};")
    new_text = "\n".join(lines) + "\n"
    if os.path.exists(out_h) and open(out_h, "r", encoding="utf-8").read() == new_text:
        return 0
    open(out_h, "w", encoding="utf-8").write(new_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
