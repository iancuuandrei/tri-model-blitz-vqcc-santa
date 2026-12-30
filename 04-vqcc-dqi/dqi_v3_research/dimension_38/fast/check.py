# SPDX-License-Identifier: Apache-2.0
"""From dimension_38, run python -I -B guard.py fast/check.py."""
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
assert Path.cwd() == root
assert any(Path(s).name == "guard.py" for s in sys.orig_argv)
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert Path(os.environ["TEMP"]).resolve() == root
flags = ["-std=c++20", "-O3", "-march=native", "-Wall", "-Wextra",
         "-Wpedantic", "-Werror", "-Wl,--no-insert-timestamp"]
compiler = subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip()
sources = ["fast.cpp", "test.cpp", "check.py", "../common/abi.hpp",
           "../../meta_flip_37/chair/bounded.hpp"]
receipt = dict(compiler="g++ " + compiler, flags=flags,
               sha256={s: sha256(Path(s).read_bytes()).hexdigest() for s in sources})
with tempfile.TemporaryDirectory(dir=root) as build:
    exe = str(Path(build) / "check.exe")
    subprocess.run(["g++", *flags, "fast.cpp", "test.cpp", "-o", exe], check=True)
    stats = subprocess.check_output([exe], text=True, timeout=30)
    print(stats, end="")
    receipt["tests"] = stats.splitlines()
Path("verified.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
