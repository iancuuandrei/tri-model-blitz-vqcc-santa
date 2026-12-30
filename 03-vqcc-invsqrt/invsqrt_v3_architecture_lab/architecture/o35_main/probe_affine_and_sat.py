# SPDX-License-Identifier: Apache-2.0
"""Run exact affine_erase scan over ALL CCX/CSWAP gates of MAIN + o35_end (500.50 T)
using actual legal (U, v, min(k,7)) inputs, PLUS symmetry-broken SAT for w23 and rot15!"""
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "council58"
END_DIR = HERE.parent / "o35_end"
sys.path.insert(0, str(END_DIR))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(HERE))

import short_end
import o35_end
from centre_odd import core
from prefix import solve
from probe_fast_all import sec4_symbreak_sat


def packed(x):
    return int.from_bytes(np.packbits(x.astype(np.uint8)), "little")


def run_affine_erase_scan():
    print("=== 1. Full affine_erase scan over ALL CCX/CSWAP in MAIN + o35_end (500.50 T) ===", flush=True)
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    c, doc = o35_end.make(cfg, high_t=False)
    kmx = core.K.kmx_text(c, list(range(21)) + list(range(23, 32)))
    lines = kmx.splitlines()

    # Build stratified sample of 16,384 legal inputs across all 3,133,452!
    us, vs, ks = [], [], []
    for st, cnt in [(0, 4096), (500000, 4096), (1500000, 4096), (2500000, 4096)]:
        u1, v1, k1, _, _ = short_end.data(cfg, slice(st, st + cnt))
        us.append(u1); vs.append(v1); ks.append(k1)
    u = np.concatenate(us); v = np.concatenate(vs); k = np.concatenate(ks)
    km = np.minimum(k, 7)
    M = len(u)
    one = packed(np.ones(M, dtype=np.uint8))
    w = [0] * 35
    for b in range(21):
        w[b] = packed((u >> b) & 1)
    for b in range(6):
        w[23 + b] = packed((v >> b) & 1)
    for b in range(3):
        w[29 + b] = packed((km >> b) & 1)

    enabled = []
    inverted = set()
    hits = []
    total_ccx = 0
    # Track stage tags by counting ops? Let's print line number and op!
    for i, line in enumerate(lines):
        if not line or line.startswith(("QUBITS", "BITS", "X_QUBITS", "END_HEADER")):
            continue
        t = line.split(); op = t[0]
        if op == "BIT_INVERT":
            inverted.symmetric_difference_update([t[-1]]); continue
        if op == "PUSH_CONDITION":
            enabled.append(t[-1] in inverted); continue
        if op == "POP_CONDITION":
            enabled.pop(); continue
        if not all(enabled) or "if" in t:
            continue
        q = [int(e[1:]) for e in t[1:] if e.startswith("q")]
        if op == "X": w[q[0]] ^= one
        elif op == "CX": w[q[1]] ^= w[q[0]]
        elif op == "HMR": w[q[0]] = 0
        elif op == "SWAP": w[q[0]], w[q[1]] = w[q[1]], w[q[0]]
        elif op in ("CCX", "CSWAP"):
            total_ccx += 1
            a, b, z = q
            if op == "CSWAP": w[b] ^= w[z]
            prod = w[a] & w[b]
            w[z] ^= prod
            basis = w[:]; basis[z] = 0; basis.append(one)
            for name, test in [("linear", prod), ("erase", w[z])]:
                sol = solve(basis, test)
                if sol is not None:
                    taps = [kk for kk in range(36) if (sol >> kk) & 1]
                    hits.append((i, name, line, taps))
                    print(f"  HIT line {i:5d} [{name:6s}]: {line:22s} taps={taps}", flush=True)
                    break
            if op == "CSWAP": w[b] ^= w[z]
    print(f"  Scanned {total_ccx} unconditional CCX/CSWAP gates -> {len(hits)} affine_erase HIT(S)!", flush=True)


if __name__ == "__main__":
    run_affine_erase_scan()
    sec4_symbreak_sat()
