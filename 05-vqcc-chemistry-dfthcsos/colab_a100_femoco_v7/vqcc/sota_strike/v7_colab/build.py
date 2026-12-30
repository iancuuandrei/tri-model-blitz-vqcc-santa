# SPDX-License-Identifier: Apache-2.0
"""Cross-platform C++20 native kernel builder (.so on Linux/Colab, .dll on Windows)."""
import os
import subprocess
import sys
from pathlib import Path
from common import HERE, sha, save, check


def run():
    (HERE / "results").mkdir(parents=True, exist_ok=True)
    rec = {}
    is_win = (sys.platform == "win32")
    ext = ".dll" if is_win else ".so"
    for name in ["trellis", "chain", "planes", "hybrid77"]:
        out_name = (name + ".dll") if is_win else ("lib" + name + ".so")
        if is_win:
            args = ["g++", "-std=c++20", "-march=native", "-O2", "-shared", "-static", "-o", out_name, name + ".cpp"]
            subprocess.run(args, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            args = ["g++", "-std=c++20", "-O3", "-shared", "-fPIC", "-o", out_name, name + ".cpp"]
            subprocess.run(args, check=True)
        rec[name] = dict(source=sha(name + ".cpp"), binary=sha(out_name), args=args)
    save("results/build.json", dict(peak=check(), platform=sys.platform, compilers=rec))
    print("Built all 4 native C++20 kernels:", list(rec.keys()), flush=True)


if __name__ == "__main__":
    run()
