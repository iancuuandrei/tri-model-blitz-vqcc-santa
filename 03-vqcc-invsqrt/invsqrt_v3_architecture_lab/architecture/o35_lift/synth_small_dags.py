# SPDX-License-Identifier: Apache-2.0
"""Synthesize ultra-compact XOR-AND DAGs for:
  1. L=7 7+3: q>>3 on (A4[0..3], c2) [5 vars -> 3 outputs, NO s, BOTH sides!]
  2. L=6 6+3: q>>3 on (A5[0..4], c1, c2) [7 vars -> 4 outputs, NO s, BOTH sides!]
  3. L=7 7+2: q>>2 on (A5[0..4], s, c0, c1) AND g(s, A5) [6 vars -> 5 outputs]
  4. Check exact C_hi3 for 7+3 and 6+3!
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json
from pathlib import Path
from itertools import combinations
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
CURVE = ROOT / "o35_curve"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))

from short_audit import formula
from verify_full_domain_taps import build_table, load_front_db
from logic import factors

def gf2_solve_mask(basis, target, mask):
    """If target & mask is in GF(2) span of basis & mask, return coeff bitmask, else None."""
    piv = {}
    for i, v in enumerate(basis):
        x = v & mask
        cm = 1 << i
        while x:
            b = x.bit_length() - 1
            if b not in piv:
                piv[b] = (x, cm); break
            px, pm = piv[b]
            x ^= px; cm ^= pm
    x = target & mask; am = 0
    while x:
        b = x.bit_length() - 1
        if b not in piv:
            return None
        px, pm = piv[b]
        x ^= px; am ^= pm
    return am

def pack_bits(arr):
    val = 0
    for i, b in enumerate(arr):
        if b:
            val |= (1 << i)
    return val

def find_deg2_completion(inp_vecs, target, mask):
    """Check if target on mask has a degree <= 2 completion; if so, return (lin, prods) via logic.factors."""
    n = len(inp_vecs)
    cols = [mask] + [v & mask for v in inp_vecs]
    names = [()] + [(i,) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            cols.append(inp_vecs[i] & inp_vecs[j] & mask)
            names.append((i, j))
    am = gf2_solve_mask(cols, target, mask)
    if am is None:
        return None
    terms = [names[i] for i in range(len(cols)) if (am >> i) & 1]
    return factors(terms)

def synth_l7_73():
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    c7 = next(x for x in curves if x["name"] == "T1_j61_L7_D16h_4q2and")
    meta = c7["meta"]
    res7 = build_table(meta["L"], meta["D"], meta["keep_half"], meta["max_i"], meta["cubic"], meta["ub"], meta["step4"])
    arrs = [x for x in res7 if isinstance(x, np.ndarray) and len(x) == 8192]
    f_even7 = arrs[1] if len(arrs) > 1 and np.all((arrs[1] & 1) == 0) else arrs[0]
    H7_pos = (f_even7 >> 1) + 1
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T = p7 >> 7; L = p7 & 127
    h = H7_pos[T + 4096]; q = (L + h) >> 7; T_new = T + q
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    A4o = M >> 8; A4n = Mn >> 8

    # Check g(A4) multiples of 4 on H7_pos BOTH SIDES!
    lo = np.full(16, 999); hi = np.full(16, -999)
    for Ac in (A4o, A4n):
        for av in range(16):
            m = (Ac == av)
            if np.any(m):
                lo[av] = min(lo[av], int(q[m].min())); hi[av] = max(hi[av], int(q[m].max()))
    print("=== L=7 [H7_pos] 7+3 A4 BOTH SIDES (NO s!) ===")
    m4_ok = True
    for av in range(16):
        m4s = [x for x in range(hi[av] - 7, lo[av] + 1) if x % 4 == 0]
        if not m4s: m4_ok = False
        print(f"  A4={av:2d}: q in [{lo[av]:2d},{hi[av]:2d}], valid g in [{hi[av]-7:2d},{lo[av]:2d}], mult4={m4s}")
    print("  ALL mult4 ok?", m4_ok)

    # Check if q>>3 depends ONLY on (A4[0..3], c2) = 5 bits!
    c2 = (q >> 2) & 1
    q3 = q >> 3
    keys = np.concatenate([(A4o << 1) | c2, (A4n << 1) | c2])
    vals = np.concatenate([q3, q3])
    uk, idx = np.unique(keys, return_index=True)
    # Check uniqueness!
    order = np.argsort(keys, kind="mergesort")
    bad = int(np.sum((keys[order[1:]] == keys[order[:-1]]) & (vals[order[1:]] != vals[order[:-1]])))
    print(f"  q>>3 on (A4[0..3], c2) ONLY (5 bits!, {len(uk)}/32 care): conflicts = {bad}!!")
    if bad == 0:
        for kv, vv in zip(uk, vals[idx]):
            print(f"    A4={kv>>1:2d} ({kv>>1:04b}), c2={kv&1} -> q>>3 = {vv} ({vv:03b})")
        # Find exact minimal circuit on 5 vars (c2, a0, a1, a2, a3)!
        care = (1 << len(uk)) - 1
        inps = [pack_bits(((uk >> b) & 1) != 0) for b in range(5)]
        for bit in range(3):
            yb = pack_bits(((vals[idx] >> bit) & 1) != 0)
            d2 = find_deg2_completion(inps, yb, care)
            print(f"  q>>3 bit {bit} deg<=2? {d2}")

def synth_l6_63():
    t_all, sq, c3 = formula(0)
    H = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p = np.unique(db["p"].astype(np.int64))
    T = p >> 6; L = p & 63
    h = H[T + 8192]; q = (L + h) >> 6; T_new = T + q
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    A5o = M >> 8; A5n = Mn >> 8
    q12 = (q >> 1) & 3
    q3 = q >> 3
    keys = np.concatenate([(A5o << 2) | q12, (A5n << 2) | q12])
    vals = np.concatenate([q3, q3])
    order = np.argsort(keys, kind="mergesort")
    bad = int(np.sum((keys[order[1:]] == keys[order[:-1]]) & (vals[order[1:]] != vals[order[:-1]])))
    uk, idx = np.unique(keys, return_index=True)
    print(f"\n=== L=6 [p0.npy] 6+3 q>>3 on (A5[0..4], c1, c2) ONLY (7 bits, {len(uk)}/128 care): conflicts={bad} ===")
    if bad == 0:
        care = (1 << len(uk)) - 1
        inps = [pack_bits(((uk >> b) & 1) != 0) for b in range(7)]  # c1, c2, a0..a4
        for bit in range(4):
            yb = pack_bits(((vals[idx] >> bit) & 1) != 0)
            d2 = find_deg2_completion(inps, yb, care)
            print(f"  q>>3 bit {bit} deg<=2? {d2 is not None}")

if __name__ == "__main__":
    synth_l7_73()
    synth_l6_63()
