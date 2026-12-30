# SPDX-License-Identifier: Apache-2.0
"""Verify exact folded-bipolar identity for C_hi, q_hi, and search minimal-AND column compression."""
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
    A6 = M >> 7

    q_lo = q & 3
    q_hi = q >> 2
    t_lo = T & 3
    tn_lo = T_new & 3
    C_hi = (t_lo + q) >> 2

    # 1. Verify the exact identities with g = (A6^2 - 32*s) >> 6!
    g = np.maximum(0, (A6 * A6 - 32 * s) >> 6)
    # Wait: check without np.maximum(0, ...): when A6=0, s=1: (-32)>>6 = -1!
    g_raw = (A6 * A6 - 32 * s) >> 6
    q_hi_pred = (g_raw + (3 - q_lo)) >> 2
    C_hi_pred = (g_raw + t_lo + (3 - tn_lo)) >> 2
    print("With g_raw = (A6^2 - 32*s) >> 6 (NO clamp!):")
    print("  q_hi mismatches:", int(np.sum(q_hi_pred != q_hi)))
    print("  C_hi mismatches:", int(np.sum(C_hi_pred != C_hi)))
    if np.any(q_hi_pred != q_hi):
        ix = np.flatnonzero(q_hi_pred != q_hi)[:5]
        print("   q_hi bad:", A6[ix], s[ix], g_raw[ix], q[ix], q_hi[ix], q_hi_pred[ix])
    if np.any(C_hi_pred != C_hi):
        ix = np.flatnonzero(C_hi_pred != C_hi)[:5]
        print("   C_hi bad:", A6[ix], s[ix], g_raw[ix], t_lo[ix], tn_lo[ix], C_hi[ix], C_hi_pred[ix])

    # Check A6^2 exact bipolar formula!
    # For any 6-bit integer A6 in 0..63, let a[k] = (A6 >> k) & 1 for k=0..5.
    # Let Z[1] = 0, Z[2] = ~a5, Z[3] = ~a4, Z[4] = ~a3, Z[5] = ~a2, Z[6] = ~a1, Z[7] = ~a0!
    # Wait: 2*A6 + 1 = 64 - sum_{k=0..5} (1 - 2*a[k]) * 2^k ... wait:
    # sum_{k=0..5} (2*a[k] - 1) * 2^k = 2*A6 - 63!
    # Let's check exact bipolar expansion of (2*A6 + 1)^2 vs A6^2!
    # Note: (2*A6 + 1)^2 = (64 + (2*A6 - 63))^2? No:
    # Put b_6 = 1, b_k = 2*a[k] - 1 for k=0..5:
    # sum_{k=0..5} b_k * 2^k + 64 = 2*A6 + 1!
    # Square it:
    # (2*A6 + 1)^2 = (64 + sum b_k 2^k)^2
    #   = 64^2 + sum 4^k + 2 * 64 * sum b_k 2^k + 2 * sum_{j<k} b_j b_k 2^(j+k)
    # Since b_j * b_k = 1 - 2*(a[j] ^ a[k]), and b_k = 1 - 2*(~a[k]):
    # (2*A6 + 1)^2 = (127)^2 - 4 * [ 64 * sum_{k=0..5} (~a[k]) * 2^k + sum_{0<=j<k<=5} (a[j]^a[k]) * 2^(j+k) ] !
    # Divide by 4:
    # A6^2 + A6 = 4032 - [ 64 * (~A6) + sum_{0<=j<k<=5} (a[j]^a[k]) * 2^(j+k) ] !!
    # WAIT A SECOND!! CHECK THAT!!
    a = [(A6 >> k) & 1 for k in range(6)]
    bipolar_sum = 64 * (63 - A6)
    for j in range(6):
        for k in range(j + 1, 6):
            bipolar_sum += (a[j] ^ a[k]) << (j + k)
    assert np.array_equal(A6 * A6 + A6, 4032 - bipolar_sum)
    print("\nEXACT BIPOLAR IDENTITY VERIFIED: A6^2 + A6 == 4032 - bipolar_sum!")
    # Note: A6^2 = 4032 - A6 - bipolar_sum!
    # Even simpler: what is S_trunc = 4032 - bipolar_sum_truncated?!
    # Divide by 64:
    # (A6^2 + A6) / 64 = 63 - (~A6) - sum_{j<k} (a[j]^a[k]) * 2^(j+k-6)
    #                  = A6 - sum_{j<k} (a[j]^a[k]) * 2^(j+k-6) !!
    # WHOA!! LOOK HOW CLEAN THAT IS!!
    # (A6^2 + A6) / 64 == A6 - sum_{0<=j<k<=5} (a[j] ^ a[k]) * 2^(j+k-6) !!
    # LET'S CHECK EACH TERM (j, k) BY WEIGHT 2^(j+k-6):
    #   j+k = 9 (wt 8):  (4,5) -> a4^a5
    #   j+k = 8 (wt 4):  (3,5) -> a3^a5
    #   j+k = 7 (wt 2):  (2,5), (3,4) -> a2^a5, a3^a4
    #   j+k = 6 (wt 1):  (1,5), (2,4) -> a1^a5, a2^a4
    #   j+k = 5 (wt 1/2): (0,5), (1,4), (2,3) -> a0^a5, a1^a4, a2^a3
    #   j+k = 4 (wt 1/4): (0,4), (1,3) -> a0^a4, a1^a3
    #   j+k = 3 (wt 1/8): (0,3), (1,2) -> a0^a3, a1^a2
    #   j+k = 2 (wt 1/16): (0,2)
    #   j+k = 1 (wt 1/32): (0,1)
    # WAIT A SECOND!! Remember A6^2 + A6 = 64*A6 - sum (a[j]^a[k])*2^(j+k)!
    # Notice: H(T) ≈ (2T+1)^2 / 2^16 = (2*128*A6 + 2*B + 1)^2 / 2^16!
    # At B = 0, (256*A6)^2 / 2^16 = A6^2!
    # So A6^2 / 64 = (A6^2 + A6) / 64 - A6 / 64 = A6 - sum_{j<k} (a[j]^a[k])*2^(j+k-6) - A6/64!
    # Let's test DROPPING terms with j+k <= cut (cut = 4, 5, 6)!
    print("\n=== TESTING TRUNCATED BIPOLAR SUM FOR g(s, A6)!! ===")
    # Remember: 64*A6 - sum_{j+k >= min_jk} (a[j]^a[k])<< (j+k)
    # Let's check for min_jk = 7, 6, 5, 4!
    for min_jk in (7, 6, 5, 4):
        D = np.zeros_like(A6)
        terms = []
        for j in range(6):
            for k in range(j + 1, 6):
                if j + k >= min_jk:
                    D += (a[j] ^ a[k]) << (j + k)
                    terms.append((j, k, j + k - 6))
        # Test g = (64*A6 - D - c_a*A6 + c_s*s + c_0) >> 6!
        found = []
        for ca in (0, 1):
            for cs in range(-64, 1, 8):
                for c0_v in range(-64, 65, 4):
                    g_t = (64 * A6 - D - ca * A6 + cs * s + c0_v) >> 6
                    # Check BOTH q_hi and C_hi directly!
                    ok_q = np.array_equal((g_t + (3 - q_lo)) >> 2, q_hi)
                    ok_c = np.array_equal((g_t + t_lo + (3 - tn_lo)) >> 2, C_hi)
                    if ok_q and ok_c:
                        found.append((ca, cs, c0_v))
        print(f"  min_jk={min_jk} ({len(terms):2d} XOR terms, min wt=2^{min_jk-6}): 0-error formulas = {len(found)}, ex={found[:6]}")
        if found:
            print(f"    terms (j,k,log2_wt): {terms}")

    # WAIT A SECOND!! CHECK IF EVEN FEWER TERMS WORK WHEN WE INCLUDE ONE EXTRA TERM OR DROP (2,3)!
    print("\n=== TESTING DROPPING INDIVIDUAL WEIGHT-1/2 TERMS (j+k==5) ===")
    # Base: j+k >= 6 (ONLY 6 XOR TERMS: (4,5)@8, (3,5)@4, (2,5)@2, (3,4)@2, (1,5)@1, (2,4)@1!)
    D6 = ((a[4]^a[5])<<9) + ((a[3]^a[5])<<8) + (((a[2]^a[5])+(a[3]^a[4]))<<7) + (((a[1]^a[5])+(a[2]^a[4]))<<6)
    w5 = [(a[0]^a[5], "0^5"), (a[1]^a[4], "1^4"), (a[2]^a[3], "2^3")]
    for mask in range(8):
        D = D6.copy()
        names = []
        for idx, (arr, nm) in enumerate(w5):
            if (mask >> idx) & 1:
                D += arr << 5
                names.append(nm)
        # Try with ca=0 (NO -A6!) and cs in {-64, -32, 0} and c0 in multiples of 32!
        hits = []
        for cs in (-64, -32, 0):
            for c0_v in (-64, -32, 0, 32, 64):
                g_t = (64 * A6 - D + cs * s + c0_v) >> 6
                if np.array_equal((g_t + (3 - q_lo)) >> 2, q_hi) and np.array_equal((g_t + t_lo + (3 - tn_lo)) >> 2, C_hi):
                    hits.append((cs, c0_v))
        # Also try fine cs, c0 with step 16 (weight 1/4)
        hits16 = []
        if not hits:
            for cs in (-64, -48, -32, -16, 0):
                for c0_v in range(-64, 65, 16):
                    g_t = (64 * A6 - D + cs * s + c0_v) >> 6
                    if np.array_equal((g_t + (3 - q_lo)) >> 2, q_hi) and np.array_equal((g_t + t_lo + (3 - tn_lo)) >> 2, C_hi):
                        hits16.append((cs, c0_v))
        print(f"  wt-1/2 terms {str(names):22s}: step32_hits={hits[:4]}, step16_hits={hits16[:4]}")

    # ALSO CHECK: WHAT IF WE USE A7 (M >> 6, 7 bits) WITH ZERO s DEPENDENCE, WORKING ON BOTH T_old AND T_new?!
    print("\n=== TESTING TRUNCATED BIPOLAR SUM ON A7 (BOTH SIDES, NO s!!) ===")
    A7_old = M >> 6
    A7_new = np.where(T_new < 0, ~T_new, T_new) >> 6
    for min_jk in (8, 7, 6):
        # For A7 in 0..127: (A7^2 + A7) / 256 = A7/2 - sum_{0<=j<k<=6} (a[j]^a[k]) * 2^(j+k-8)
        # Wait: 256*A7/2 = 128*A7!
        ok_list = []
        for c0_v in range(-128, 129, 32):
            good = True
            for A7 in (A7_old, A7_new):
                b7 = [(A7 >> k) & 1 for k in range(7)]
                D7 = np.zeros_like(A7)
                for j in range(7):
                    for k in range(j + 1, 7):
                        if j + k >= min_jk:
                            D7 += (b7[j] ^ b7[k]) << (j + k)
                g7 = (128 * A7 - D7 + c0_v) >> 8
                if not (np.array_equal((g7 + (3 - q_lo)) >> 2, q_hi) and np.array_equal((g7 + t_lo + (3 - tn_lo)) >> 2, C_hi)):
                    good = False; break
            if good:
                ok_list.append(c0_v)
        print(f"  A7 BOTH SIDES min_jk={min_jk} (min wt=2^{min_jk-8}): hits (step 32) = {ok_list[:6]}")

if __name__ == "__main__":
    main()
