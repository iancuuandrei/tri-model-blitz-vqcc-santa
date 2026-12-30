# SPDX-License-Identifier: Apache-2.0
"""Verify exact integer identities, ranges, and carry counts for row-based D4 (LIFT) and X_rec (RECOVER)."""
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
    M_new = np.where(T_new < 0, ~T_new, T_new)
    A6 = M >> 7
    A8 = M_new >> 5
    c0 = q & 1
    q_lo = q & 3
    q_hi = q >> 2
    t_lo = T & 3
    tn_lo = T_new & 3
    b2 = (tn_lo < t_lo).astype(np.int64)
    C_hi = (t_lo + q) >> 2
    assert np.array_equal(C_hi, q_hi + b2)
    k7 = ((T & 127) + q) >> 7

    # =========================================================================
    # 1. VERIFY EXACT D4 IDENTITY FOR q_hi AND C_low!
    # =========================================================================
    a = [(A6 >> i) & 1 for i in range(6)]
    # All positive complemented bits!
    # Recall: 64*A6 - D4 - 48*s - 64 + 64*(3 - q_lo)
    #   = 64*A6 + 16*(~(0^4) + ~(1^3) + ~s) + 32*(~(0^5) + ~(1^4) + ~(2^3) + ~s)
    #     + 64*(~(1^5) + ~(2^4) + ~q_lo[0]) + 128*(~(2^5) + ~(3^4) + ~q_lo[1])
    #     + 256*(~(3^5)) + 512*(~(4^5)) - 1392
    # And -1392 = -6*256 + 144 = -6*256 + 128 + 16!
    col4 = (1 - (a[0]^a[4])) + (1 - (a[1]^a[3])) + (1 - s) + 1           # 1..4 (at wt 16)
    col5 = (1 - (a[0]^a[5])) + (1 - (a[1]^a[4])) + (1 - (a[2]^a[3])) + (1 - s)  # 0..4 (at wt 32)
    col6 = a[0] + (1 - (a[1]^a[5])) + (1 - (a[2]^a[4])) + (1 - (q_lo & 1))      # 0..4 (at wt 64)
    col7 = a[1] + (1 - (a[2]^a[5])) + (1 - (a[3]^a[4])) + (1 - ((q_lo >> 1) & 1)) + 1  # 1..5 (at wt 128)
    S_lo_q = 16*col4 + 32*col5 + 64*col6 + 128*col7
    c_into_256_q = S_lo_q >> 8
    hi_A6 = (A6 >> 2) + (1 - (a[3]^a[5])) + 2 * (1 - (a[4]^a[5]))  # = B + 3!
    q_hi_chk = hi_A6 + c_into_256_q - 6
    assert np.array_equal(q_hi_chk, q_hi)
    print("=== 1. D4 (q_hi) EXACT DECOMPOSITION VERIFIED! ===")
    print(f"  col4 range: [{col4.min()}, {col4.max()}]")
    print(f"  col5 range: [{col5.min()}, {col5.max()}]")
    print(f"  col6 range: [{col6.min()}, {col6.max()}]")
    print(f"  col7 range: [{col7.min()}, {col7.max()}]")
    print(f"  c_into_256_q = S_lo_q >> 8 range: [{c_into_256_q.min()}, {c_into_256_q.max()}], unique: {np.unique(c_into_256_q)}")
    # WAIT A SECOND! Look at c_into_256_q!!
    # Check: S_lo_q >> 8 is ONLY in {1, 2, 3, 4} or {0, 1, 2, 3, 4}?!
    # Also check c_into_256_C (with t_lo + ~tn_lo instead of ~q_lo):
    col6_B = a[0] + (1 - (a[1]^a[5])) + (1 - (a[2]^a[4])) + (t_lo & 1) + (1 - (tn_lo & 1))
    col7_B = a[1] + (1 - (a[2]^a[5])) + (1 - (a[3]^a[4])) + ((t_lo >> 1) & 1) + (1 - ((tn_lo >> 1) & 1)) + 1
    S_lo_B = 16*col4 + 32*col5 + 64*col6_B + 128*col7_B
    c_into_256_B = S_lo_B >> 8
    assert np.array_equal(hi_A6 + c_into_256_B - 6, C_hi)
    print(f"  c_into_256_B (Interface B!) range: [{c_into_256_B.min()}, {c_into_256_B.max()}], unique: {np.unique(c_into_256_B)}")
    # CHECK: does hi_A6 + c_into_256_B - 6 EVER underflow if we add (T[2..6] + hi_A6) first?
    t26 = (T >> 2) & 31
    print(f"  T[2..6] + hi_A6 range: [{(t26 + hi_A6).min()}, {(t26 + hi_A6).max()}] (fits in 6 bits <= 63!)")
    print(f"  T[2..6] + hi_A6 + c_into_256_B - 6 range: [{(t26 + C_hi).min()}, {(t26 + C_hi).max()}]")

    # =========================================================================
    # 2. VERIFY EXACT X_rec IDENTITY FOR q >> 1 = q[1] + 2*q_hi!
    # =========================================================================
    b = [(A8 >> i) & 1 for i in range(8)]
    # X_rec = 16*A8 - D7 + 16*(b7^~s) + 16*s + 8*(b6^~s) + 8*s + 16 - (L_out & 56) + 64*(~c0)
    # Complement D7 (16 terms, comp_wt = 1296 + 32 = 1328) and L_out&56 (comp_wt = 56), plus cub offset -24, plus bias +16:
    # const = 16 - 1328 - 56 - 24 = -1392 = -11*128 + 16!
    r3 = (1-(b[0]^b[7])) + (1-(b[1]^b[6])) + (1-(b[2]^b[5])) + (1-(b[3]^b[4])) + (1-((L_out>>3)&1)) + (b[6]^(1-s)) + s
    r4 = b[0] + (1-(b[1]^b[7])) + (1-(b[2]^b[6])) + (1-(b[3]^b[5])) + (1-((L_out>>4)&1)) + (b[7]^(1-s)) + s + 1
    r5 = b[1] + (1-(b[2]^b[7])) + (1-(b[3]^b[6])) + (1-(b[4]^b[5])) + (1-((L_out>>5)&1))
    r6 = b[2] + (1-(b[3]^b[7])) + (1-(b[4]^b[6])) + (1 - c0)
    S_lo_rec = 8*r3 + 16*r4 + 32*r5 + 64*r6
    c_into_128_rec = S_lo_rec >> 7
    hi_A8 = (A8 >> 3) + (1-(b[4]^b[7])) + (1-(b[5]^b[6])) + 2*(1-(b[5]^b[7])) + 4*(1-(b[6]^b[7]))
    q_half_chk = hi_A8 + c_into_128_rec - 11
    assert np.array_equal(q_half_chk, q >> 1)
    print("\n=== 2. X_rec (q >> 1) EXACT DECOMPOSITION VERIFIED! ===")
    print(f"  r3..r6 maxes: r3={r3.max()}, r4={r4.max()}, r5={r5.max()}, r6={r6.max()}")
    print(f"  c_into_128_rec = S_lo_rec >> 7 range: [{c_into_128_rec.min()}, {c_into_128_rec.max()}], unique: {np.unique(c_into_128_rec)}")
    print(f"  hi_A8 range: [{hi_A8.min()}, {hi_A8.max()}]")
    # Check: hi_A8 = (A8 >> 3) + (1-(b4^b7)) + (1-(b5^b6)) + 2*(1-(b5^b7)) + 4*(1-(b6^b7))
    # Notice: (hi_A8 - 11) + c_into_128_rec == q >> 1 in [0, 32]!
    # Check if ~T_new[2..6] + q_hi + b2 == ~T_old[2..6] + 32*k7!!
    tn26 = (T_new >> 2) & 31
    ntn26 = 31 - tn26
    nt26 = 31 - t26
    assert np.array_equal((ntn26 + q_hi + b2) & 31, nt26)
    assert np.array_equal((ntn26 + q_hi + b2) >> 5, k7)
    print("  EXACT REVERSE ADDER VERIFIED: (~T_new[2..6] + q_hi + b2) == ~T_old[2..6] + 32*k7 !")
    # Check (~T_new[2..6] + q_hi) BEFORE + b2:
    # Wait: what is (ntn26 + q_hi) >> 5 vs k7? They can differ when ntn26 + q_hi == 31 and b2 == 1!
    # Check if [0] + 2*(~T_new[2..6]) + (q >> 1) + 2*b2 == q[1] + 2*(~T_old[2..6]) + 64*k7!
    val_Y = 2 * ntn26 + (q >> 1) + 2 * b2
    assert np.array_equal(val_Y & 1, (q >> 1) & 1)
    assert np.array_equal((val_Y >> 1) & 31, nt26)
    assert np.array_equal(val_Y >> 6, k7)
    print("  EXACT FUSED Y_rev VERIFIED: 2*(~T_new[2..6]) + (q>>1) + 2*b2 == q[1] + 2*(~T_old[2..6]) + 64*k7 !")

    # =========================================================================
    # 3. CHECK IF c_into_256_q (ONLY 4 VALUES!) AND c_into_128_rec (ONLY 4 VALUES?!) FIT IN 2 BITS!!
    # =========================================================================
    # WAIT A SECOND!! STOP!! LOOK AT THE RANGE OF c_into_256_q AND c_into_128_rec!!
    # If c_into_256_q has ONLY 4 values (e.g. {1, 2, 3, 4} -> 0..3 after subtracting 1!!), IT IS ONLY **2 BITS**!!
    # If c_into_128_rec has ONLY 4 values (e.g. {2, 3, 4, 5} -> 0..3!!), IT IS ONLY **2 BITS**!!

if __name__ == "__main__":
    main()
