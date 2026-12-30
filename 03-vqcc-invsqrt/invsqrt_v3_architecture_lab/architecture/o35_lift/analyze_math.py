# SPDX-License-Identifier: Apache-2.0
"""Analyze exact mathematics of LIFT and RECOVER for m=6, Q35."""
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
    F_even = (sq + c_cap + 1) & ~1
    H = F_even >> 1
    assert np.array_equal(F_even, 2 * H)

    print("=== FULL T GRID [-8192, 8191] ===")
    print(f"sq range: [{sq.min()}, {sq.max()}]")
    print(f"c3 range: [{c3.min()}, {c3.max()}], capped: [{c_cap.min()}, {c_cap.max()}]")
    print(f"H(T) range: [{H.min()}, {H.max()}]")
    print(f"H(T)//64 range: [{(H>>6).min()}, {(H>>6).max()}]")
    print(f"(H(T)+63)//64 range: [{((H+63)>>6).min()}, {((H+63)>>6).max()}]")

    # Legal data from p0.npy
    p0_path = COUNCIL / "p0.npy"
    db = np.load(p0_path, mmap_mode="r")
    p_leg = db["p"].astype(np.int64)
    q_leg = db["q"].astype(np.int64)
    k_leg = db["k"].astype(np.int64)
    t_leg = p_leg >> 6
    l_leg = p_leg & 63
    h_leg = H[t_leg + 8192]
    u_leg = 2 * p_leg + F_even[t_leg + 8192] + (t_leg & 1)
    assert np.array_equal(u_leg >> 1, p_leg + h_leg)

    print("\n=== LEGAL DOMAIN (N = %d) ===" % len(p_leg))
    print(f"P range: [{p_leg.min()}, {p_leg.max()}]")
    print(f"T range: [{t_leg.min()}, {t_leg.max()}], distinct T: {len(np.unique(t_leg))} / 16384")
    print(f"distinct P: {len(np.unique(p_leg))} / {1<<20}")
    print(f"H(T) legal range: [{h_leg.min()}, {h_leg.max()}]")
    q_carry = (l_leg + h_leg) >> 6
    print(f"q_carry = (L+H)>>6 range: [{q_carry.min()}, {q_carry.max()}], unique: {np.unique(q_carry)}")
    t_new = t_leg + q_carry
    print(f"T_new range: [{t_new.min()}, {t_new.max()}]")
    print(f"Sign flips T<0 vs T_new<0: {np.sum((t_leg < 0) != (t_new < 0))}")
    print(f"U range: [{u_leg.min()}, {u_leg.max()}]")
    print(f"U>>1 range: [{(u_leg>>1).min()}, {(u_leg>>1).max()}]")

    # Check Case B: C_hi = (64*(T&3) + L + H) >> 8 = ((T&3) + q_carry) >> 2
    t_lo = t_leg & 3
    c_hi = (t_lo + q_carry) >> 2
    print(f"C_hi = ((T&3)+q_carry)>>2 range: [{c_hi.min()}, {c_hi.max()}], unique: {np.unique(c_hi)}")
    print(f"Sign flips T>>2 vs (T>>2)+C_hi: {np.sum(((t_leg>>2)<0) != (((t_leg>>2)+c_hi)<0))}")

    # Check how top bits of T determine q_carry and C_hi!
    # Folded magnitude bits of T:
    # T is 14-bit signed: bit 13 is sign s = (T < 0), bits 0..12 are T[0..12].
    # Folded magnitude: M = T ^ (T >> 13) (i.e. ~T if T<0 else T), 13 bits M[0..12].
    # Let's check for each k = 1..8 top bits of M (and sign s), how wide is the range of q_carry and C_hi!
    s_leg = (t_leg < 0).astype(np.int64)
    m_leg = np.where(t_leg < 0, ~t_leg, t_leg)
    q_mod4 = q_carry & 3
    t_new_lo = t_new & 3

    print("\n=== DETERMINING q_carry FROM (q_mod4, s, top k bits of M) ===")
    for kbits in range(1, 8):
        key_full = (s_leg << (kbits + 2)) | ((m_leg >> (13 - kbits)) << 2) | q_mod4
        # Check if q_carry is uniquely determined by key_full!
        order = np.argsort(key_full, kind="mergesort")
        ks = key_full[order]
        qs = q_carry[order]
        # find boundaries
        diff = np.flatnonzero(ks[1:] != ks[:-1]) + 1
        starts = np.r_[0, diff]
        ends = np.r_[diff, len(ks)]
        bad = 0
        for a, b in zip(starts, ends):
            if qs[a:b].min() != qs[a:b].max():
                bad += 1
        print(f"  with s + top {kbits} bits of M + q_mod4 ({kbits+3} vars): ambiguous buckets = {bad}")

        # Without s!
        key_nos = ((m_leg >> (13 - kbits)) << 2) | q_mod4
        order = np.argsort(key_nos, kind="mergesort")
        ks = key_nos[order]
        qs = q_carry[order]
        diff = np.flatnonzero(ks[1:] != ks[:-1]) + 1
        starts = np.r_[0, diff]
        ends = np.r_[diff, len(ks)]
        bad_nos = 0
        for a, b in zip(starts, ends):
            if qs[a:b].min() != qs[a:b].max():
                bad_nos += 1
        print(f"  without s, top {kbits} bits of M + q_mod4 ({kbits+2} vars): ambiguous buckets = {bad_nos}")

    print("\n=== DETERMINING C_hi FROM (t_new_lo, t_lo, s, top k bits of M) ===")
    for kbits in range(1, 8):
        # Case B1: from t_new_lo (2) + s (1) + top k bits of M (NO t_lo!)
        key1 = (s_leg << (kbits + 2)) | ((m_leg >> (13 - kbits)) << 2) | t_new_lo
        order = np.argsort(key1, kind="mergesort")
        ks = key1[order]; cs = c_hi[order]
        diff = np.flatnonzero(ks[1:] != ks[:-1]) + 1
        bad1 = sum(1 for a, b in zip(np.r_[0, diff], np.r_[diff, len(ks)]) if cs[a:b].min() != cs[a:b].max())

        # Case B2: from t_new_lo (2) + t_lo (2) + s (1) + top k bits of M
        key2 = (s_leg << (kbits + 4)) | ((m_leg >> (13 - kbits)) << 4) | (t_lo << 2) | t_new_lo
        order = np.argsort(key2, kind="mergesort")
        ks = key2[order]; cs = c_hi[order]
        diff = np.flatnonzero(ks[1:] != ks[:-1]) + 1
        bad2 = sum(1 for a, b in zip(np.r_[0, diff], np.r_[diff, len(ks)]) if cs[a:b].min() != cs[a:b].max())

        # Case B3: from t_new_lo (2) + t_lo (2) + top k bits of M (NO s)
        key3 = ((m_leg >> (13 - kbits)) << 4) | (t_lo << 2) | t_new_lo
        order = np.argsort(key3, kind="mergesort")
        ks = key3[order]; cs = c_hi[order]
        diff = np.flatnonzero(ks[1:] != ks[:-1]) + 1
        bad3 = sum(1 for a, b in zip(np.r_[0, diff], np.r_[diff, len(ks)]) if cs[a:b].min() != cs[a:b].max())

        # Case B4: from (t_new_lo - t_lo) mod 4 (= q_mod4) + ... wait, C_hi = ((t_lo + q_carry) >> 2)
        # Note: t_lo + q_carry = 4*C_hi + t_new_lo => 4*C_hi = t_lo + q_carry - t_new_lo.
        # Since C_hi = (q_carry >> 2) + ((t_lo + q_mod4) >= 4)!
        print(f"  top {kbits} M: (s,M_hi,U78) amb={bad1} | (s,M_hi,t_lo,U78) amb={bad2} | (M_hi,t_lo,U78) amb={bad3}")

    print("\n=== CHECKING T_new TOP BITS vs T_old TOP BITS (CRITICAL FOR REVERSE & RECOVER!) ===")
    m_new = np.where(t_new < 0, ~t_new, t_new)
    s_new = (t_new < 0).astype(np.int64)
    print(f"sign(T_new) != sign(T_old) count: {np.sum(s_new != s_leg)}")
    for kbits in range(1, 8):
        diff_cnt = np.sum((m_new >> (13 - kbits)) != (m_leg >> (13 - kbits)))
        print(f"  top {kbits} bits of M changed by LIFT: {diff_cnt}")

    print("\n=== RECOVER: DETERMINING q_carry (or carry[1] / T_old[1]) FROM U ALONE! ===")
    # On exit we have U = 2*P + F_even(T) + (T&1), so we know:
    #   U[0] = T_old[0]
    #   U[1..6] = L_out
    #   U[7..20] = T_new (14 bits signed!)
    # What is the minimum set of bits of U needed to recover:
    #   (a) q_mod4[1] (= carry[1], i.e. ((L+H)>>7)&1), OR
    #   (b) T_old[1] (= T_new[1] ^ carry[1] ^ (T_old[0] & carry[0]) ... wait, carry[0] = T_old[0] ^ T_new[0]!),
    #   (c) q_carry (full value!),
    #   (d) C_hi (full value!)
    # Wait: notice that T_old[0] and T_new[0] give carry[0] = T_old[0] ^ T_new[0] FOR FREE!
    # Let's check for each kbits of M_new, plus (s_new, L_out_top, U0, T_new[0], T_new[1]), whether carry[1] and T_old[1] and q_carry are uniquely determined!
    c0_leg = q_carry & 1
    c1_leg = (q_carry >> 1) & 1
    t1_leg = (t_leg >> 1) & 1
    # Check what bits of L_out and T_new are needed!
    for lbits in (0, 1, 2, 3):
        l_top = l_leg_out = ((l_leg + h_leg) & 63) >> (6 - lbits) if lbits > 0 else np.zeros_like(l_leg)
        for kbits in range(3, 9):
            # Inputs: s_new (1), M_new top kbits, c0 (1) [= U0 ^ T_new[0]], L_out top lbits
            # Wait: also check WITH U0 and T_new[0] separately vs just c0, and with/without T_new[1]!
            for extra_name, extra_val, extra_bits in [
                ("c0", c0_leg, 1),
                ("U0,Tnew0", (t_leg & 1) | ((t_new & 1) << 1), 2),
                ("c0,Tnew1", c0_leg | (((t_new >> 1) & 1) << 1), 2),
                ("U0,Tnew01", (t_leg & 1) | ((t_new & 3) << 1), 3),
            ]:
                # Check recovery of c1 (equivalently T_old[1]) AND recovery of full q_carry
                key = (s_new << (kbits + lbits + extra_bits)) | ((m_new >> (13 - kbits)) << (lbits + extra_bits)) | (l_top << extra_bits) | extra_val
                order = np.argsort(key, kind="mergesort")
                ks = key[order]; c1s = c1_leg[order]; qs = q_carry[order]
                diff = np.flatnonzero(ks[1:] != ks[:-1]) + 1
                starts = np.r_[0, diff]; ends = np.r_[diff, len(ks)]
                bad_c1 = sum(1 for a, b in zip(starts, ends) if c1s[a:b].min() != c1s[a:b].max())
                bad_q = sum(1 for a, b in zip(starts, ends) if qs[a:b].min() != qs[a:b].max())
                if bad_c1 == 0 or bad_q == 0:
                    print(f"  RECOVER OK: lbits={lbits} kbits={kbits} ({extra_name}) -> total_vars={1+kbits+lbits+extra_bits} | bad_c1={bad_c1}, bad_q={bad_q}")

    # Also check WITHOUT s_new!
    print("\n=== CHECKING RECOVER WITHOUT s_new (folded M_new only) ===")
    for lbits in (0, 1, 2):
        l_top = ((l_leg + h_leg) & 63) >> (6 - lbits) if lbits > 0 else np.zeros_like(l_leg)
        for kbits in range(3, 9):
            for extra_name, extra_val, extra_bits in [
                ("c0", c0_leg, 1),
                ("U0,Tnew0", (t_leg & 1) | ((t_new & 1) << 1), 2),
                ("c0,Tnew1", c0_leg | (((t_new >> 1) & 1) << 1), 2),
            ]:
                key = ((m_new >> (13 - kbits)) << (lbits + extra_bits)) | (l_top << extra_bits) | extra_val
                order = np.argsort(key, kind="mergesort")
                ks = key[order]; c1s = c1_leg[order]; qs = q_carry[order]
                diff = np.flatnonzero(ks[1:] != ks[:-1]) + 1
                starts = np.r_[0, diff]; ends = np.r_[diff, len(ks)]
                bad_c1 = sum(1 for a, b in zip(starts, ends) if c1s[a:b].min() != c1s[a:b].max())
                bad_q = sum(1 for a, b in zip(starts, ends) if qs[a:b].min() != qs[a:b].max())
                if bad_c1 == 0 or bad_q == 0:
                    print(f"  RECOVER(no s) OK: lbits={lbits} kbits={kbits} ({extra_name}) -> total_vars={kbits+lbits+extra_bits} | bad_c1={bad_c1}, bad_q={bad_q}")

if __name__ == "__main__":
    main()
