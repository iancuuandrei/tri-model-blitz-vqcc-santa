# SPDX-License-Identifier: Apache-2.0
"""Fast RTX 5050 probe of guarded.npz headroom & 5-word XOR relation planting costs!
1. Checks exact official error_1, error_2, lambda_eff on guarded.npz.
2. Runs fast W-only refit on RTX 5050 to measure exact free error_2 headroom (expected ~19.58 mHa!).
3. Computes exact per-word, per-address sensitivity d(error_2^2) for +-1 (bit 0) and +-2 (bit 1) moves,
   then prices the EXACT best multi-slot XOR relation (bit 0 on uncoded k=1,5,7,11; bit 1 on coded k=2..14)
   taking advantage of dead words (0 cost!) + min over 5 slots + optimal h(H) per bank!"""
import os, sys, time
from pathlib import Path
import numpy as np
import torch

VQCC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
W6 = VQCC / "sota_strike" / "chem_neon_qromplan_sub243m" / "wave6_strict"
sys.path.insert(0, str(VQCC / "data" / "official" / "verifiers" / "dfthcsos"))
sys.path.insert(0, str(W6 / "src47"))

from synth import wordcols, basis, Cache, bits

# Load FCIDUMP + fixed shifts to compute exact official e2 / e1
# Wait: check exact helper modules in verifiers/dfthcsos!
import scoreinfra.dfthc_math as dm_mod

def load_chem_problem():
    fci = VQCC / "data" / "official" / "verifiers" / "dfthcsos" / "FeMoCo76o113e.fcidump"
    shf = VQCC / "data" / "official" / "verifiers" / "dfthcsos" / "FeMoCo76o113e.fixed_shifts.npz"
    # Check if files exist there or in data/
    if not fci.exists():
        for p in VQCC.rglob("FeMoCo76o113e.fcidump"):
            fci = p; break
    if not shf.exists():
        for p in VQCC.rglob("FeMoCo76o113e.fixed_shifts.npz"):
            shf = p; break
    print("FCIDUMP:", fci, "SHIFTS:", shf, flush=True)
    return fci, shf

def decode_U_np(words, edges):
    ang = words.astype(np.float64) * (np.pi / 64.0)
    U = np.zeros((len(words), 76), dtype=np.float64)
    U[:, 0] = 1.0
    for e_idx, (p, c) in enumerate(edges):
        th = ang[:, e_idx]
        ct, st = np.cos(th), np.sin(th)
        vp = U[:, p].copy()
        U[:, p] = vp * ct
        U[:, c] = vp * st
    return U

if __name__ == "__main__":
    fci, shf = load_chem_problem()
    z = dict(np.load(W6 / "guarded.npz"))
    w = z["angle_words"].astype(np.int64)
    edges = z["tree_edges"].astype(np.int64)
    W = z["W"].astype(np.float64)       # (9, 127, 45)
    H2_I = z["H2_I"].astype(np.float64) # (9, 45)
    dead = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\dead_guarded.npy")

    # Compute exact official metrics using dm_mod!
    print("dm_mod attrs:", [a for a in dir(dm_mod) if not a.startswith("_")], flush=True)
    h1_int, tei_int, ecore, nelec = dm_mod.load_fcidump(str(fci)) if hasattr(dm_mod, "load_fcidump") else (None,)*4
    # Inspect exact function signatures in dm_mod
    import inspect
    for name in dir(dm_mod):
        if any(k in name.lower() for k in ("metric", "eval", "fci", "shift", "error", "load")):
            obj = getattr(dm_mod, name)
            if callable(obj):
                print(" ", name, inspect.signature(obj), flush=True)
