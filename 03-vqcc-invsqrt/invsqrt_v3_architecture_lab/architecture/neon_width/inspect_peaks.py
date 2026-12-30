#!/usr/bin/env python3
"""Detailed breakdown of every live==36 peak across all stages (forward and reverse) of key13."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import traceback
from pathlib import Path
from collections import Counter

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import core
from oracle import config
import build as B

# Also track raw norm_root reverse peak by checking st_norm's block!
events = {}  # (stage, mode) -> Counter of call site tuples

orig_init = core.Tape.__init__
orig_alloc = core.Tape.alloc
orig_install = core.Tape.install

def new_init(self, width=36):
    orig_init(self, width)
    self._mode = "fwd"

def new_alloc(self, k=1):
    res = orig_alloc(self, k)
    if self.live >= 36 and self.tags:
        nm = self.tags[-1][1]
        st = traceback.extract_stack()
        # grab top 3 frames inside key13
        frames = []
        for f in st:
            if "key13" in f.filename:
                frames.append(f"{Path(f.filename).name}:{f.lineno}({f.name})")
        sig = " -> ".join(frames[-4:])
        events.setdefault((nm, self._mode), Counter())[sig] += 1
    return res

def new_install(self, start, func, spares=None):
    prev = self._mode
    def wrapped():
        self._mode = "rev"
        try:
            func()
        finally:
            self._mode = prev
    return orig_install(self, start, wrapped, spares=spares)

core.Tape.__init__ = new_init
core.Tape.alloc = new_alloc
core.Tape.install = new_install

coef = config("root")
coef.setdefault("complement", False)
c, data = B.make(coef, "root")

print("=== EXACT CALL SITES HITTING LIVE == 36 ===")
for (nm, mode), cnt in events.items():
    print(f"\n[{nm} / {mode}] total hits={sum(cnt.values())}")
    for sig, n in cnt.most_common(10):
        print(f"  {n:4d}x  {sig}")

# Also simulate actual live qubit usage on the final emitted op stream (c.ops)
# by tracking which qubits are non-zero or touched in each stage of forward and reverse!
# Better: verify max qubit index and live count in c.ops using a symbolic alloc/free tracker or direct check on NORM block.
print("\n=== CHECKING NORM REVERSE BLOCK ALLOCS ===")
# Notice st_norm did c.blocks[bid] = c.ops without install, so self._mode was still 'fwd' during st_norm reverse!
for sig, n in events.get(("NORM", "fwd"), Counter()).items():
    print(f"  {n:4d}x  {sig}")

# Check exact peak live wire count of EVERY stage in key13 if we just query how many wires are live at entry & peak
print("\n=== CHECKING ACTUAL QUBIT INDICES USED IN FINAL invsqrt.kmx ===")
kmx = (KEY13 / "output" / "invsqrt.kmx").read_text().splitlines()
import re
q_used = set()
for line in kmx:
    for m in re.findall(r"\bq(\d+)\b", line):
        q_used.add(int(m))
print("Qubits referenced in key13/output/invsqrt.kmx:", len(q_used), "min=", min(q_used), "max=", max(q_used))
