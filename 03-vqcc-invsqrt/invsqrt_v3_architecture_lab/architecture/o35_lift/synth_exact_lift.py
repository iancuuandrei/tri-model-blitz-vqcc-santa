# SPDX-License-Identifier: Apache-2.0
"""Analyze exact minimum Boolean / algebraic complexity of LIFT and RECOVER across:
  - L=7 (T1_j61_L7_D16h_4q2and, H_pos = H+1 in [0, 4064]): 7+2 and 7+3
  - L=6 (council58 formula(0) on p0.npy): 6+2 and 6+3
Specifically:
  1. Check minimum-variable support for carry[1] (q[1]) alone vs q>>1!
  2. Check exact minimum algebraic degree & greedy/SAT-free XOR-AND DAG synthesis for:
     - L=7 7+2 g(s, A5) (64 rows with don't-cares!) and q_hi (8 vars)
     - L=7 7+3 g(A4) (16 rows with don't-cares!) and q>>3 (7 vars)
     - L=6 6+3 g5(A5) (32 rows with don't-cares!) and q>>3 (7 vars)
     - L=6 6+2 g(s, A6) (128 rows with don't-cares!)
  3. Check exact 1-bit / 2-bit residual decompositions (e.g. A4^2 + tiny residual!)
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

def pack_bits(arr):
    val = 0
    for i, b in enumerate(arr):
        if b:
            val |= (1 << i)
    return val

def check_span(basis, target, mask):
    piv = {}
    for v in basis:
        x = v & mask
        while x:
            b = x.bit_length() - 1
            if b not in piv:
                piv[b] = x; break
            x ^= piv[b]
    t = target & mask
    while t:
        b = t.bit_length() - 1
        if b not in piv:
            return False
        t ^= piv[b]
    return True

def min_deg(inputs, target, mask, max_deg=5):
    cols = [mask]
    if check_span(cols, target, mask):
        return 0
    n = len(inputs)
    for d in range(1, max_deg + 1):
        for comb in combinations(range(n), d):
            v = mask
            for i in comb:
                v &= inputs[i]
            if v:
                cols.append(v)
        if check_span(cols, target, mask):
            return d
    return max_deg + 1

def check_unique_bool(keys, vals):
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]; vs = vals[order]
    bad = (ks[1:] == ks[:-1]) & (vs[1:] != vs[:-1])
    return int(np.sum(bad))

def search_small_dag(inputs, targets, mask, max_gates=10):
    """Exact/heuristic search for small XOR-AND DAG computing `targets` (list of ints) on `mask`.
    Uses quadratic factorization & 1-gate lookahead over GF(2).
    """
    n = len(inputs)
    # First: for each target, check if it's degree <= 2 -> find exact min products via logic.factors!
    return None

def analyze_l7():
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    c7 = next(x for x in curves if x["name"] == "T1_j61_L7_D16h_4q2and")
    meta = c7["meta"]
    res7 = build_table(meta["L"], meta["D"], meta["keep_half"], meta["max_i"], meta["cubic"], meta["ub"], meta["step4"])
    arrs = [x for x in res7 if isinstance(x, np.ndarray) and len(x) == 8192]
    f_even7 = arrs[1] if len(arrs) > 1 and np.all((arrs[1] & 1) == 0) else arrs[0]
    H7 = f_even7 >> 1
    H7_pos = H7 + 1  # in [0, 4064]! Wait: check H7_pos min/max and whether U = 2*(P + H7) + T[0] vs H_pos!
    print(f"H7 range: [{H7.min()}, {H7.max()}], H7_pos=H7+1 range: [{H7_pos.min()}, {H7_pos.max()}]")
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T = p7 >> 7; L = p7 & 127
    # NOTE: With H_pos = H7 + 1, we add H_pos to (L - 1)? Wait: P + H7 = (128*T + L) + (H_pos - 1)!
    # Check coordinator's exact H_pos convention: if L_out = (L + H7) & 127, or (L + H_pos) & 127!
    # Wait: if you shift H by +1, then U = 2*P + f_even + T[0] changes by +2! Unless L starts with -1 or ub=+1!
    # Let's check BOTH H7 (exact T1_j61_L7_D16h_4q2and) AND H7_pos!
    for h_label, H_use in [("H7_exact (ub=-1)", H7), ("H7_pos (H7+1)", H7_pos)]:
        h = H_use[T + 4096]
        q = (L + h) >> 7
        L_out = (L + h) & 127
        T_new = T + q
        s = (T < 0).astype(np.int64)
        M = np.where(T < 0, ~T, T)
        Mn = np.where(T_new < 0, ~T_new, T_new)
        c0 = q & 1
        c1 = (q >> 1) & 1
        q_hi = q >> 2
        print(f"\n=== L=7 [{h_label}] ===")
        print(f"  q in [{q.min()}, {q.max()}], q_hi in [{q_hi.min()}, {q_hi.max()}], sign_flips={int(np.sum((T_new<0)!=(T<0)))}")

        # Check EXACT minimal bit-support for c1 ALONE (Boolean uniqueness, no linear constraint!):
        print("  Minimal bit support for c1 = q[1] ALONE (from s, M_new>>k, L_out>>m, c0):")
        for k_sh in (5, 6, 7):
            Ak = Mn >> k_sh  # (12 - k_sh) bits!
            nb = 12 - k_sh
            for lb in (0, 1, 2, 3, 4):
                Lt = L_out >> (7 - lb) if lb > 0 else np.zeros_like(L_out)
                key = (((s << nb) | Ak) << (lb + 1)) | (Lt << 1) | c0
                bad_c1 = check_unique_bool(key, c1)
                bad_qhi = check_unique_bool(key, q_hi)
                if bad_c1 == 0 or lb in (1, 2, 3):
                    print(f"    A{nb}_new (Mn>>{k_sh}) + L_top({lb}b) + s + c0 ({nb+lb+2:2d} bits, {len(np.unique(key)):4d} care): bad_c1={bad_c1:5d}, bad_qhi={bad_qhi:5d}")

        # Check degrees of q_hi[0..3] on (s, A5 = M>>7, c0, c1) — 8 bits!
        A5 = M >> 7
        key8 = (s << 7) | (A5 << 2) | (q & 3)
        uk, idx = np.unique(key8, return_index=True)
        qhi_u = q_hi[idx]
        if check_unique_bool(key8, q_hi) == 0:
            care = (1 << len(uk)) - 1
            inps = [pack_bits(((uk >> b) & 1) != 0) for b in range(8)]
            degs = [min_deg(inps, pack_bits(((qhi_u >> b) & 1) != 0), care, max_deg=5) for b in range(4)]
            print(f"  L=7 7+2 q_hi[0..3] on (c0,c1,A5[0..4],s) ({len(uk)}/256 care): min degrees = {degs}")
        # Check g(s, A5) with don't-cares:
        glo = np.full(64, -999); ghi = np.full(64, 999)
        for sv in (0, 1):
            for av in range(32):
                m = (s == sv) & (A5 == av)
                if np.any(m):
                    glo[sv*32+av] = q[m].max() - 3
                    ghi[sv*32+av] = q[m].min()
        inps6 = [pack_bits(((np.arange(64) >> b) & 1) != 0) for b in range(6)]
        print("  L=7 7+2 g(s, A5) (64 rows) per-bit min degrees:")
        for bit in range(5):
            m0 = np.array([all(((v >> bit) & 1) == 0 for v in range(glo[i], ghi[i]+1)) for i in range(64)])
            m1 = np.array([all(((v >> bit) & 1) == 1 for v in range(glo[i], ghi[i]+1)) for i in range(64)])
            d = min_deg(inps6, pack_bits(m1), pack_bits(m0 | m1), max_deg=5)
            print(f"    g[{bit}] (care={int((m0|m1).sum()):2d}/64): min deg = {d}")

        # Check A6 BOTH-SIDES (NO s!) degrees for q_hi[0..3]!
        A6o = M >> 6; A6n = Mn >> 6
        key_b = np.concatenate([(A6o << 2) | (q & 3), (A6n << 2) | (q & 3)])
        qhi_b = np.concatenate([q_hi, q_hi])
        if check_unique_bool(key_b, qhi_b) == 0:
            ukb, idxb = np.unique(key_b, return_index=True)
            care_b = (1 << len(ukb)) - 1
            inps_b = [pack_bits(((ukb >> b) & 1) != 0) for b in range(8)]
            degs_b = [min_deg(inps_b, pack_bits(((qhi_b[idxb] >> b) & 1) != 0), care_b, max_deg=5) for b in range(4)]
            print(f"  L=7 7+2 A6 BOTH-SIDES (NO s!) q_hi[0..3] ({len(ukb)}/256 care): min degrees = {degs_b}")

        # Check L=7 7+3 A4 BOTH-SIDES (NO s!) degrees for q>>3 [0..2]!
        A4o = M >> 8; A4n = Mn >> 8
        key_73 = np.concatenate([(A4o << 3) | (q & 7), (A4n << 3) | (q & 7)])
        q3_b = np.concatenate([q >> 3, q >> 3])
        if check_unique_bool(key_73, q3_b) == 0:
            uk3, idx3 = np.unique(key_73, return_index=True)
            care3 = (1 << len(uk3)) - 1
            inps3 = [pack_bits(((uk3 >> b) & 1) != 0) for b in range(7)]
            degs3 = [min_deg(inps3, pack_bits(((q3_b[idx3] >> b) & 1) != 0), care3, max_deg=5) for b in range(3)]
            print(f"  L=7 7+3 A4 BOTH-SIDES (NO s!) q>>3 [0..2] ({len(uk3)}/128 care): min degrees = {degs3}")

def analyze_l6():
    t_all, sq, c3 = formula(0)
    H = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p = np.unique(db["p"].astype(np.int64))
    T = p >> 6; L = p & 63
    h = H[T + 8192]; q = (L + h) >> 6; L_out = (L + h) & 63; T_new = T + q
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    c0 = q & 1; c1 = (q >> 1) & 1; q_hi = q >> 2

    print("\n=== L=6 [council58 p0.npy] MINIMAL BIT SUPPORT FOR c1 = q[1] ALONE ===")
    for k_sh in (5, 6, 7):
        Ak = Mn >> k_sh
        nb = 13 - k_sh
        for lb in (0, 1, 2, 3, 4):
            Lt = L_out >> (6 - lb) if lb > 0 else np.zeros_like(L_out)
            key = (((s << nb) | Ak) << (lb + 1)) | (Lt << 1) | c0
            bad_c1 = check_unique_bool(key, c1)
            bad_qhi = check_unique_bool(key, q_hi)
            if bad_c1 == 0 or lb in (1, 2, 3):
                print(f"  A{nb}_new (Mn>>{k_sh}) + L_top({lb}b) + s + c0 ({nb+lb+2:2d} bits, {len(np.unique(key)):4d} care): bad_c1={bad_c1:5d}, bad_qhi={bad_qhi:5d}")

    # Check ALSO WITHOUT s!
    print("  L=6 c1 WITHOUT s (on A8_new + L_top + c0):")
    for lb in (2, 3, 4):
        Lt = L_out >> (6 - lb)
        key = (((Mn >> 5) << (lb + 1)) | (Lt << 1) | c0)
        print(f"    A8_new (NO s!) + L_top({lb}b) + c0: bad_c1={check_unique_bool(key, c1)}")

    # Check L=6 q_hi on (s, A7_new = Mn>>6, c0, c1) — 10 bits, NO L_out!!
    key_a7 = (((s << 7) | (Mn >> 6)) << 2) | (q & 3)
    print(f"  L=6 q_hi on (s, A7_new=Mn>>6, c0, c1) (NO L_out!): bad_qhi={check_unique_bool(key_a7, q_hi)}")
    # Check L=6 q_hi on (A7_new=Mn>>6, c0, c1) (NO s, NO L_out!!):
    key_a7_ns = ((Mn >> 6) << 2) | (q & 3)
    print(f"  L=6 q_hi on (A7_new=Mn>>6, c0, c1) (NO s, NO L_out!): bad_qhi={check_unique_bool(key_a7_ns, q_hi)}")
    # Check L=6 q_hi on (A7_old OR A7_new, c0, c1) (BOTH SIDES, NO s, NO L_out!!):
    key_a7_both = np.concatenate([((M >> 6) << 2) | (q & 3), ((Mn >> 6) << 2) | (q & 3)])
    print(f"  L=6 q_hi on (A7 BOTH SIDES, NO s, NO L_out!): bad_qhi={check_unique_bool(key_a7_both, np.concatenate([q_hi, q_hi]))}")

if __name__ == "__main__":
    analyze_l7()
    analyze_l6()
