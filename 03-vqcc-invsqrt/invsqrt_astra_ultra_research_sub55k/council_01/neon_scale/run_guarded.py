# SPDX-License-Identifier: Apache-2.0
"""Guarded single-threaded launcher for scripts inside council_01/neon_scale/verify_five_swap/."""
import os, sys, runpy
from pathlib import Path

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(BASE / "research"))
import guard  # MUST be imported before numpy / scipy!

target = Path(sys.argv[1]).resolve()
assert str(target).startswith(str((BASE / "council_01" / "neon_scale").resolve())), f"Refusing out-of-scope script: {target}"
os.chdir(target.parent)
sys.path.insert(0, str(target.parent))
sys.argv = [str(target)] + sys.argv[2:]
runpy.run_path(str(target), run_name="__main__")
