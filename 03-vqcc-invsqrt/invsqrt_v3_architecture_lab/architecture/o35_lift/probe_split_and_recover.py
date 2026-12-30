# SPDX-License-Identifier: Apache-2.0
"""Analyze split-at-bit-6 and split-at-bit-7 architectures: k_6, k_7, T_old[1], C_hi, and exact algebraic formulas."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(ROOT / "neon58_short"))

from short_audit import formula

def check_unique(keys, vals):
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]; vs = vals[order]
    bad = np.flatnonzero((ks[1:] == ks[:-1]) & (vs[1:] != vs[:-1]))
    return 0 if len(bad) == 0 else len(np.unique(ks[bad]))

def main():
    t_all, sq, c3 = formula(0)
    c_cap = np.minimum(c3, 60)
    H = ((sq + c_cap + 1) & ~1) >> 1

    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    T = p_u >> 6
    L = p_u & 63
    h = H[T + 8192]
    q = (L + h) >> 6
    L_out = (L + h) & 63
    T_new = T + q
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)
    M_new = np.where(T_new < 0, ~T_new, T_new)
    c0 = q & 1
    c1 = (q >> 1) & 1
    t1 = (T >> 1) & 1

    # 1. Check k_7 and k_6!
    k7 = ((T & 127) + q) >> 7
    k6 = ((T & 63) + q) >> 6
    print("=== SPLIT CARRY BITS k_7 and k_6 ===")
    print(f"  k_7 unique: {np.unique(k7)}, count(k7==1) = {np.sum(k7==1)} / {len(p_u)}")
    print(f"  k_7 == 1 implies T_new[6] == 0? conflicts = {np.sum((k7 == 1) & (((T_new >> 6) & 1) == 1))}")
    print(f"  k_6 unique: {np.unique(k6)}, count(k6==1) = {np.sum(k6==1)} / {len(p_u)}")

    # Check if k_7 is JUST (T_new[0..6] < q_approx)!
    # Since k_7 == 1 iff T_new[0..6] < q:
    # Check: when T_new[6] == 0, how often does T_new[0..5] fall in the ambiguity band of q?
    # Better: check k_7 == (T_new[0..6] < g(M_new))!
    print("\n=== HOW SIMPLE IS k_7 AS A COMPARISON T_new[0..6] < q_est(U)? ===")
    # Note: T_new[0..6] < q  <=>  T_new[6] == 0 AND T_new[0..5] < q!
    # Wait: if T_new[0..5] < q_min(bucket), then k_7 = 1!
    #       if T_new[0..5] >= q_max(bucket), then k_7 = 0!
    #       ONLY when q_min <= T_new[0..5] < q_max can k_7 be uncertain!
    # WAIT A SECOND!
    # What if we test (T_new[0..6] < q) vs (T_new[0..6] < q_approx) for cheap q_approx(T_new)?!
    # Remember: if q_approx differs from q by at most +/- 1, they ONLY disagree when T_new[0..5] == q or q-1!
    # WAIT: What happens when T_new[0..5] == q or q-1?
    # Look at T_old[0..6] when k_7 == 1 vs k_7 == 0:
    #   If T_new[0..5] == q - 1 (so k_7 == 1): T_old[0..6] = 127 (all 1s! So T_old[0] = 1!).
    #   If T_new[0..5] == q     (so k_7 == 0): T_old[0..6] = 0   (all 0s! So T_old[0] = 0!).
    # WAIT A SECOND!! CHECK THAT!!
    #   T_new[0..5] - q = T_old[0..6] (mod 128)!
    #   Specifically: T_new[0..6] = T_old[0..6] + q - 128*k_7!
    #   Notice: parity of T_new[0..6] - q is T_old[0] = U[0]!
    #   WE ALREADY KNOW c0 = q & 1 = U[0] ^ T_new[0]!
    #   SO IF WE KNOW q_even (q to within {0, 1}), THEN q = q_even + (c0 ^ (q_even & 1)) IS EXACT!
    # Let's check what minimal bits of U uniquely determine k_7!
    tn7 = T_new & 127
    tn6 = T_new & 63
    for kb in range(3, 9):
        mtop = M_new >> (13 - kb)
        for lb in (0, 1, 2):
            ltop = (L_out >> (6 - lb)) if lb > 0 else np.zeros_like(L_out)
            # Without c0 (just T_new[0..6], M_new_top, s, L_out_top):
            key0 = (s << (kb + lb + 7)) | (mtop << (lb + 7)) | (ltop << 7) | tn7
            amb0 = check_unique(key0, k7)
            # With c0 (i.e. U[0]):
            key1 = (key0 << 1) | c0
            amb1 = check_unique(key1, k7)
            # Without s, with c0:
            key2 = ((mtop << (lb + 7)) | (ltop << 7) | tn7) << 1 | c0
            amb2 = check_unique(key2, k7)
            if amb0 == 0 or amb1 == 0 or amb2 == 0:
                print(f"  k_7 exact: M_new_top[{kb}] L_top[{lb}] T_new[0..6]: no_c0(s)={amb0}, with_c0(s)={amb1}, with_c0(no_s)={amb2}")

    # Check if k_7 = (T_new[0..6] < q_approx) for simple q_approx = ((A^2 + ...) >> sh) adjusted by c0!!
    print("\n=== CHECKING DIRECT COMPARISON FORMULA FOR k_7: T_new[0..6] < q_est ===")
    for k in (5, 6, 7, 8):
        A = M_new >> (13 - k)
        # Try q_lo = (A^2 + c1*A + c0) >> (2*k - 6), then adjust parity with c0!
        # Wait: if q - q_lo in {0, 1}, then q = q_lo + ((c0 ^ q_lo) & 1)!
        # Let's check: for k=5,6,7,8, what is min conflicts of (tn7 < q_adj) vs k7?!
        # Actually, test q_lo = ((A*A + c1*A + cc) >> sh) where sh = 2*k - 6
        sh = 2 * k - 6
        best_err = 10**9; best_p = None
        for c1_v in (-2, -1, 0, 1, 2):
            for cc in range(-32, 65, 2):
                # Without s:
                q0 = np.maximum(0, (A * A + c1_v * A + cc) >> sh)
                # Direct comparison (NO c0!):
                e_direct = int(np.sum((tn7 < q0) != k7))
                if e_direct < best_err:
                    best_err = e_direct; best_p = ("direct", c1_v, cc)
                # Parity-adjusted q_adj = q0 + ((c0 ^ q0) & 1):
                qa = q0 + ((c0 ^ q0) & 1)
                e_adj = int(np.sum((tn7 < qa) != k7))
                if e_adj < best_err:
                    best_err = e_adj; best_p = ("parity+1", c1_v, cc)
        print(f"  k={k} (NO s, NO L_out): best k_7 mismatches = {best_err} with {best_p}")

    # 2. Check (A6^2 - 32*s) >> 6 for LIFT!
    print("\n=== CHECKING (A6^2 + c_lin*A6 + c_s*s + c_0) >> 6 FOR LIFT g(s, A6) ===")
    A6 = M >> 7
    lo6 = np.full((2, 64), 999, dtype=np.int64)
    hi6 = np.full((2, 64), -999, dtype=np.int64)
    for sv in (0, 1):
        for av in range(64):
            mask = (s == sv) & (A6 == av)
            if np.any(mask):
                lo6[sv, av] = q[mask].min()
                hi6[sv, av] = q[mask].max()
    a6 = np.arange(64, dtype=np.int64)
    found = []
    for cl in range(-3, 4):
        for cs in range(-64, 1, 8):
            for c0_v in range(-32, 65, 8):
                bad = 0
                for sv in (0, 1):
                    g = (a6 * a6 + cl * a6 + cs * sv + c0_v) >> 6
                    bad += int(np.sum((lo6[sv] < g) | (hi6[sv] > g + 3)))
                if bad == 0:
                    found.append((cl, cs, c0_v))
    print(f"  EXACT 0-error formulas (A6^2 + cl*A6 + cs*s + c0)>>6: {len(found)} found! Examples: {found[:10]}")

    # Also check WITH T_old AND T_new on (s, A6)!
    #Wait: earlier (s, A6) on BOTH sides had 10 amb buckets; only A7 had 0 amb buckets on both sides.

    # 3. Check C_hi = ((T & 3) + q) >> 2 properties for Interface B!
    C_hi = ((T & 3) + q) >> 2
    print("\n=== C_hi = ((T&3) + q) >> 2 PROPERTIES (INTERFACE B) ===")
    print(f"  C_hi range: [{C_hi.min()}, {C_hi.max()}], count(C_hi==16) = {np.sum(C_hi==16)}")
    idx16 = np.flatnonzero(C_hi == 16)
    print(f"  C_hi==16: T in [{T[idx16].min()}, {T[idx16].max()}], q in [{q[idx16].min()}, {q[idx16].max()}], s unique={np.unique(s[idx16])}, A6 unique={np.unique(A6[idx16])}")
    # Check if C_hi == 16 EVER produces a carry out of bit 6 (i.e. k_7 == 1)?!
    print(f"  C_hi==16 and k_7==1 count: {np.sum((C_hi == 16) & (k7 == 1))}")
    print(f"  C_hi==16 and T[6]==1 count: {np.sum((C_hi == 16) & (((T >> 6) & 1) == 1))}")
    # Check if C_hi == 16 ALWAYS implies C_hi[0..3] == 0! Yes, 16 = 0b10000!

    # 4. Check RECOVER of T_old[1] AFTER T[7..12] is restored to T_old[7..12]!!
    # At that moment we have: T_old[7..13] (= s, A6), T_old[0], T_new[0..6], L_out[0..5], k_7!
    print("\n=== RECOVER T_old[1] GIVEN T_old[7..13] (AFTER T[7..12] -= k_7) ===")
    # Note: T_old[1] = T_new[1] ^ c1 ^ (T_old[0] & ~T_new[0]), so recovering T_old[1] is equivalent to recovering c1 = (q>>1)&1!
    # Check what subset of (s, A6, T_new[2..6], k_7, L_out, c0) determines c1!
    for lbits in (0, 1, 2, 3, 4, 5, 6):
        ltop = (L_out >> (6 - lbits)) if lbits > 0 else np.zeros_like(L_out)
        # Just (s, A6, L_top, c0):
        keyA = (s << (6 + lbits + 1)) | (A6 << (lbits + 1)) | (ltop << 1) | c0
        ambA = check_unique(keyA, c1)
        # With T_new[6] and k_7 too? (Wait: T_old[6] = T_new[6] ^ k_7 ^ ... not linear!)
        keyB = (keyA << 2) | (((T_new >> 6) & 1) << 1) | k7
        ambB = check_unique(keyB, c1)
        # With T_new[5..6] and k_7:
        keyC = (keyA << 3) | (((T_new >> 5) & 3) << 1) | k7
        ambC = check_unique(keyC, c1)
        print(f"  lbits={lbits}: (s,A6,L_top,c0) amb={ambA:4d} | +Tn6,k7 amb={ambB:4d} | +Tn56,k7 amb={ambC:4d}")

    # WAIT A SECOND! Check RECOVER of c1 AFTER T[6..12] -= k_6 (split at bit 6)!
    # Then we have T_old[6..13] (= s, A7), L_out, c0!
    A7 = M >> 6
    print("\n=== RECOVER T_old[1] (c1) GIVEN T_old[6..13] (AFTER T[6..12] -= k_6) ===")
    for lbits in (0, 1, 2, 3, 4, 5, 6):
        ltop = (L_out >> (6 - lbits)) if lbits > 0 else np.zeros_like(L_out)
        keyA = (s << (7 + lbits + 1)) | (A7 << (lbits + 1)) | (ltop << 1) | c0
        ambA = check_unique(keyA, c1)
        print(f"  lbits={lbits}: (s,A7,L_top,c0) amb={ambA:4d}")

    # 5. CHECK IF q_est FROM (T_old[6..13], L_out) OR (T_new[6..13], L_out) DETERMINES BOTH k_7 AND c1!!
    # Wait: remember earlier we proved:
    #   H(T_old) - [M_new^2/2^14 - (1-2s)*M_new^3/2^34] is in [-2, 3]!
    #   AND q - ((H_taylor - L_out - 127) >> 6) is in {2, 3} -> span 1!!
    # THAT MEANS ONE SINGLE COMPUTATION OF H_taylor(s, M_new) - L_out GIVES ALL 7 BITS OF q (INCLUDING c1 AND k_7 AND C_hi)!!
    print("\n=== CHECKING COARSE H_taylor(s, M_new_top) FOR ONE-SHOT RECOVER OF ALL OF q! ===")
    for k in (7, 8):
        A = M_new >> (13 - k)
        # Exact Taylor on A: M ≈ (A + 0.5) * 2^(13-k)
        # M^2 / 2^14 = (2A + 1)^2 * 2^(10 - 2k)
        # At k=7: (2A + 1)^2 >> 4 = (A^2 + A) >> 2 + ...
        # Let's test integer formula: ((A*A + c1*A + c0) >> sh) + (2*s - 1)*cubic(A>>4)
        # First check simple: H_approx = ((A*A + A) >> (2*k - 12)) + (2*s - 1) * ((A >> (k-3))**3 >> ...)
        sh = 2 * k - 12  # k=7 -> sh=2, k=8 -> sh=4
        H3 = A >> (k - 3)  # top 3 bits of M_new: 0..7!
        # Cubic term: M^3 / 2^34 = (H3 + 0.5)^3 * 2^(30 - 34) = (H3 + 0.5)^3 / 16 (ranges 0..26!)
        cub = np.rint(((H3 + 0.5) ** 3) / 16.0).astype(np.int64)
        h_app = ((A * A + A) >> sh) + (2 * s - 1) * cub
        dh = h - h_app
        print(f"  k={k}: H(T_old) - h_app(A, s) range = [{dh.min()}, {dh.max()}] (width={dh.max()-dh.min()})")
        for bias in range(0, 128):
            qe = (h_app - L_out + bias) >> 6
            d = q - qe
            if int(d.max() - d.min()) <= 1:
                print(f"    EXACT ONE-SHOT RECOVER AT k={k}, bias={bias}: q - q_est in [{d.min()}, {d.max()}]! (c0 fixes ALL 7 bits of q!!)")
                break

if __name__ == "__main__":
    main()
