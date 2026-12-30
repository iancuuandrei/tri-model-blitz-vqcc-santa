# SPDX-License-Identifier: Apache-2.0
"""Probe breakthrough shortcuts for L=7 (7+2, 7+3) and L=6 (6+2, 6+3):
  1. Check L=7 C[1] ALONE on (s, A7_new, L[6], c0): bipolar & sparse delta structure!
  2. Check L=7 q_hi on (s, A5_new, c0, c1) AND (A6_new, c0, c1): conflicts + bipolar AND count!
  3. Check L=7 & L=6 exact bipolar formula for C[1] ALONE (only mod 4 / mod 2 needed -> fewer cols!)
  4. Check L=7 7+3 q>>3 exact minimum AND DAG (6 vars, 39 care pts, 2 outputs q0, q1!)
  5. Check L=6 6+2 C[1] ALONE on (s, A8_new, L[5], c0) AND q_hi on (s, A6_new, c0, c1) / (A7_new, c0, c1)!
  6. Profile exact stage-by-stage Toffoli breakdown of build_l7_7_2.py v1!
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json
from pathlib import Path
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


def check_conflicts(keys, vals, label):
    order = np.argsort(keys, kind="mergesort")
    ks, vs = keys[order], vals[order]
    # Count unique keys with >1 distinct value
    splits = np.flatnonzero(ks[1:] != ks[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(ks)]
    n_conf = 0
    bad_keys = []
    for a, b in zip(starts, ends):
        if np.any(vs[a:b] != vs[a]):
            n_conf += 1
            if len(bad_keys) < 8:
                bad_keys.append((int(ks[a]), sorted(set(int(x) for x in vs[a:b]))))
    print(f"  {label}: total_keys={len(starts)}, conflicts={n_conf} {bad_keys[:5]}")
    return n_conf


def main():
    # --- L = 7 ---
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
    h = H7_pos[T + 4096]; C = (L + h) >> 7; L_out = (L + h) & 127; T_new = T + C
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    c0 = C & 1; c1 = (C >> 1) & 1; q_hi = C >> 2

    print("=== L=7 (H7_pos) CONFLICTS FOR q_hi AND C[1] ===")
    A5o, A5n = M >> 7, Mn >> 7
    A6o, A6n = M >> 6, Mn >> 6
    A7n = Mn >> 5
    check_conflicts((s << 7) | (A5o << 2) | (C & 3), q_hi, "L7 q_hi on (s, A5_old, c0, c1)")
    check_conflicts((s << 7) | (A5n << 2) | (C & 3), q_hi, "L7 q_hi on (s, A5_new, c0, c1)")
    check_conflicts((A5n << 2) | (C & 3), q_hi, "L7 q_hi on (A5_new, c0, c1) [NO s]")
    check_conflicts((A6n << 2) | (C & 3), q_hi, "L7 q_hi on (A6_new, c0, c1) [NO s]")
    check_conflicts((s << 8) | (A6n << 2) | (C & 3), q_hi, "L7 q_hi on (s, A6_new, c0, c1)")
    check_conflicts(np.r_[(s<<7)|(A5o<<2)|(C&3), (s<<7)|(A5n<<2)|(C&3)], np.r_[q_hi, q_hi], "L7 q_hi BOTH-SIDES (s, A5, c0, c1)")
    check_conflicts(np.r_[(A6o<<2)|(C&3), (A6n<<2)|(C&3)], np.r_[q_hi, q_hi], "L7 q_hi BOTH-SIDES (A6, c0, c1)")

    # Check L=7 C[1] on (s, A6_new, L_out, c0) vs (s, A7_new, L_out, c0)!
    for lb in (0, 1, 2, 3, 4):
        ltop = L_out >> (7 - lb) if lb > 0 else np.zeros_like(L_out)
        check_conflicts((s << (8 + lb)) | (A7n << (1 + lb)) | (ltop << 1) | c0, c1, f"L7 C[1] on (s, A7_new, Ltop{lb}, c0)")
        check_conflicts((s << (8 + lb)) | (A7n << (1 + lb)) | (ltop << 1) | c0, C >> 1, f"L7 C>>1 on (s, A7_new, Ltop{lb}, c0)")
    for lb in (1, 2, 3, 4):
        ltop = L_out >> (7 - lb)
        check_conflicts((s << (7 + lb)) | (A6n << (1 + lb)) | (ltop << 1) | c0, c1, f"L7 C[1] on (s, A6_new, Ltop{lb}, c0)")
        check_conflicts((A7n << (1 + lb)) | (ltop << 1) | c0, c1, f"L7 C[1] on (A7_new, Ltop{lb}, c0) [NO s]")

    # Check L=7 BOTH-SIDES bipolar for (s, A5_new, c0, c1) -> wait: if A5_new has conflicts, WHICH ones?
    # Also check: does (s, A5_old, c0, c1) formula fail on T_new? HOW MANY inputs P fail if we run A5_fwd formula on T_new?!
    b5 = [(A5n >> i) & 1 for i in range(5)]
    # Forward A5 formula: m16=3, m8=0, -16*s, c0=-48
    # Actually compute exact S_fwd on (s, A5, c0, c1) for BOTH A5o and A5n!
    def eval_l7_fwd_A5(Av, sv, c0v, c1v):
        a = [(Av >> i) & 1 for i in range(5)]
        # A5^2 + 3*16*? Let's just evaluate the exact bipolar sum used in build_l7_c128_fwd_opt!
        # Wait: exact S = A5^2 - A5 + 48 - 16*s? Let's use the exact column weights!
        col4 = (1-(a[0]^a[4])) + (1-(a[1]^a[3])) + (1-sv)
        col5 = a[0] + (1-(a[1]^a[4])) + (1-(a[2]^a[3])) + (1-c0v)
        col6 = a[1] + (1-(a[2]^a[4])) + (1-c1v)
        c128 = (16*col4 + 32*col5 + 64*col6) >> 7
        hi_A5 = ((Av >> 2) & 7) + (1 - (a[3] ^ a[4]))
        return hi_A5 + c128 - 3

    q_old_eval = eval_l7_fwd_A5(A5o, s, c0, c1)
    q_new_eval = eval_l7_fwd_A5(A5n, s, c0, c1)
    print(f"\n  L7 A5_fwd formula on T_old errors: {int(np.sum(q_old_eval != q_hi))}")
    print(f"  L7 A5_fwd formula on T_new errors: {int(np.sum(q_new_eval != q_hi))} / {len(p7)} "
          f"(diff range: [{int((q_new_eval - q_hi).min())}, {int((q_new_eval - q_hi).max())}])")
    # Wait: what about shifting A5_new by +1 or -1? Or checking a bipolar formula for (A6, c0, c1) BOTH-SIDES!
    # Check bipolar search for L=7 (A6, c0, c1) BOTH-SIDES!
    print("\n=== L=7 BOTH-SIDES BIPOLAR SEARCH ON (A6, c0, c1) [NO s!] AND (s, A6, c0, c1) ===")
    A6_both = np.r_[A6o, A6n]
    s_both = np.r_[s, s]
    c0_both = np.r_[c0, c0]
    c1_both = np.r_[c1, c1]
    qh_both = np.r_[q_hi, q_hi]
    # For A6 in 0..63: A6^2 ~ 4096, q_hi = C>>2 in 0..8 -> ratio = 512!
    # S = A6^2 + d1*A6 + ds*s + d0 - 128*c0 - 256*c1, want (S >> 9) == q_hi!
    # Wait: 4*q_hi = C - c0 - 2*c1, so 512*q_hi = 128*C - 128*c0 - 256*c1!
    hits_a6 = []
    for s_coef in (0, -32, -64, 32, 64):
        for lin_a in range(-64, 65, 8):
            base = A6_both * A6_both + lin_a * A6_both + s_coef * s_both - 128 * c0_both - 256 * c1_both
            diff = 512 * qh_both - base
            lo = int(diff.max())
            hi = int((diff + 511).min())
            if lo <= hi:
                hits_a6.append((s_coef, lin_a, lo, hi))
    print(f"  L7 BOTH-SIDES A6 bipolar hits: {len(hits_a6)}, examples: {hits_a6[:10]}")

    # Also check L=7 C[1] ALONE with lbits=1 on (s, A7_new, L[6], c0): does bipolar work for C>>1 or C[1] with lbits=1?!
    print("\n=== L=7 REVERSE BIPOLAR SEARCH WITH lbits=1 (ONLY L[6], NO L[5]!!) ===")
    # C = (L + h) >> 7, 256*(C>>1) = 128*C - 128*c0 ~ (A7^2)/?
    # A7 in 0..127 -> A7^2 in 0..16129. C>>1 in 0..16 -> ratio = 1024! Wait: C>>1 in 0..16 -> 16*256 = 4096!
    # Earlier A7 formula had divisor 256 (wait: A7^2/4 = 4096 -> 1024? No, A7 = Mn>>5 -> 2^7=128, Mn=4096,
    # M^2 / 2^19 = (32*A7)^2 / 2^19 = A7^2 / 512 -> C = H/128 = M^2 / 2^19 * ... -> 512*(C>>1) = A7^2!
    # Wait: earlier we had 256*(C>>1) with A7^2/2? Let's check exact scale of A7^2 vs (C>>1)!
    # A7 max = 127 -> A7^2 max = 16129, C>>1 max = 16 -> ratio = 1024!! Wait: why did we divide by 256 earlier?!
    # Because bipolar sum had pairs weight 2^(i+j) = 2*b_i*b_j -> A7^2 is 1024*(C>>1), wait: (2*A7+1)^2?
    # Let's check scale = 512 and 1024 (in our earlier script we dropped low terms so effective divisor was 256 = 1024/4)!
    l6 = (L_out >> 6) & 1
    for div in (256, 512, 1024):
        scale = div * 4 // 1024 if div == 256 else 1
        # S ~ (A7^2) / (1024/div) - (div/2)*c0 - (div/4)*l6?
        # Wait: C = (L + H) >> 7, L = 64*l6 + L_lo (0..63), H_new = H(T_new - C) = H(T_new) - C*H'(T_new)!
        # Let's just search A7n^2 + lin*A7n + cs*s - 256*c0 - cl*l6 + const in [0, 511] + 512*(C>>1) (NO! ratio is 512 or 1024)!
        # Exact ratio: H(T) ~ T^2 / 4096 (max T=4064 -> H=4032). C = H/128 ~ T^2 / 524288.
        # T = 32*A7 -> T^2 / 524288 = 1024*A7^2 / 524288 = A7^2 / 512!
        # So C ~ A7^2 / 512 -> C>>1 ~ A7^2 / 1024!!
        pass
    hits_l1 = []
    for lin_a in range(-128, 33, 8):
        for cs in range(-256, 257, 32):
            for cl in (0, 128, 256, 384, 512):
                base = A7n * A7n + lin_a * A7n + cs * s - 512 * c0 - cl * l6
                diff = 1024 * (C >> 1) - base
                lo = int(diff.max()); hi = int((diff + 1023).min())
                if lo <= hi:
                    hits_l1.append((lin_a, cs, cl, lo, hi))
    print(f"  L7 C>>1 on (s, A7_new, L[6], c0) [lbits=1!] bipolar hits: {len(hits_l1)}, examples: {hits_l1[:8]}")

    # --- L = 6 (council58 p0.npy) ---
    print("\n=== L=6 (council58 p0.npy) CONFLICTS FOR q_hi AND C[1] ===")
    t_all, sq, c3 = formula(0)
    H6 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db6 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p6 = np.unique(db6["p"].astype(np.int64))
    T6 = p6 >> 6; L6 = p6 & 63
    h6 = H6[T6 + 8192]; q6 = (L6 + h6) >> 6; L6_out = (L6 + h6) & 63; T6n = T6 + q6
    s6 = (T6 < 0).astype(np.int64)
    M6 = np.where(T6 < 0, ~T6, T6); M6n = np.where(T6n < 0, ~T6n, T6n)
    c0_6 = q6 & 1; c1_6 = (q6 >> 1) & 1; qhi_6 = q6 >> 2
    A6o, A6n = M6 >> 7, M6n >> 7
    A7o, A7n = M6 >> 6, M6n >> 6
    A8n = M6n >> 5
    check_conflicts((s6 << 8) | (A6o << 2) | (q6 & 3), qhi_6, "L6 q_hi on (s, A6_old, c0, c1)")
    check_conflicts((s6 << 8) | (A6n << 2) | (q6 & 3), qhi_6, "L6 q_hi on (s, A6_new, c0, c1)")
    check_conflicts(np.r_[(A7o<<2)|(q6&3), (A7n<<2)|(q6&3)], np.r_[qhi_6, qhi_6], "L6 q_hi BOTH-SIDES (A7, c0, c1)")
    for lb in (0, 1, 2, 3):
        ltop = L6_out >> (6 - lb) if lb > 0 else np.zeros_like(L6_out)
        check_conflicts((s6 << (9 + lb)) | (A8n << (1 + lb)) | (ltop << 1) | c0_6, c1_6, f"L6 q[1] on (s, A8_new, Ltop{lb}, c0)")
        check_conflicts((s6 << (9 + lb)) | (A8n << (1 + lb)) | (ltop << 1) | c0_6, q6 >> 1, f"L6 q>>1 on (s, A8_new, Ltop{lb}, c0)")
        check_conflicts((s6 << (8 + lb)) | (A7n << (1 + lb)) | (ltop << 1) | c0_6, c1_6, f"L6 q[1] on (s, A7_new, Ltop{lb}, c0)")

    # Check L=6 BOTH-SIDES A7 bipolar!
    A7_both = np.r_[A7o, A7n]; s6_b = np.r_[s6, s6]; c0_6b = np.r_[c0_6, c0_6]; c1_6b = np.r_[c1_6, c1_6]; qh6_b = np.r_[qhi_6, qhi_6]
    # T6 max = 8128, H6 max = 4064, q6 max = 64 -> qhi_6 max = 16!
    # A7 max = 127 -> A7^2 max = 16129 -> 1024 * qhi_6 ~ A7^2!
    hits_6a7 = []
    for cs in (0, -64, -128, 64, 128):
        for lin_a in range(-128, 129, 16):
            base = A7_both * A7_both + lin_a * A7_both + cs * s6_b - 256 * c0_6b - 512 * c1_6b
            diff = 1024 * qh6_b - base
            lo = int(diff.max()); hi = int((diff + 1023).min())
            if lo <= hi:
                hits_6a7.append((cs, lin_a, lo, hi))
    print(f"  L6 BOTH-SIDES A7 bipolar hits: {len(hits_6a7)}, examples: {hits_6a7[:8]}")

if __name__ == "__main__":
    main()
