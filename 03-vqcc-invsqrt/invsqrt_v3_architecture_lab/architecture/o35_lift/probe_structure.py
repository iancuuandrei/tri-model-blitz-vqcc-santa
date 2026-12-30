# SPDX-License-Identifier: Apache-2.0
"""Fast algebraic structure probe of H(T), q_carry, LIFT, and RECOVER on all legal P in p0.npy."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(ROOT / "neon58_short"))

from short_audit import formula

def check_unique(keys, vals):
    """Return count of keys that map to >1 distinct value in vals."""
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    vs = vals[order]
    # Adjacent elements with same key but different value:
    same_k = ks[1:] == ks[:-1]
    diff_v = vs[1:] != vs[:-1]
    # Count unique keys that have any conflict
    bad_idx = np.flatnonzero(same_k & diff_v)
    if len(bad_idx) == 0:
        return 0
    return len(np.unique(ks[bad_idx]))

def main():
    t0 = time.perf_counter()
    t_all, sq, c3 = formula(0)
    c_cap = np.minimum(c3, 60)
    H = ((sq + c_cap + 1) & ~1) >> 1

    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    print(f"Loaded {len(p_u)} unique legal P values in {time.perf_counter()-t0:.2f}s")

    T = p_u >> 6
    L = p_u & 63
    h = H[T + 8192]
    q = (L + h) >> 6
    L_out = (L + h) & 63
    T_new = T + q
    U = 2 * p_u + 2 * h + (T & 1)
    assert np.array_equal(U >> 1, 64 * T_new + L_out)

    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)
    M_new = np.where(T_new < 0, ~T_new, T_new)
    assert np.array_equal((T_new < 0).astype(np.int64), s)

    q_mod4 = q & 3
    q_mod8 = q & 7
    q_hi = q >> 2  # 0..16!
    print(f"q range: [{q.min()}, {q.max()}], q==64 count: {np.sum(q==64)}")
    if np.any(q == 64):
        idx = np.flatnonzero(q == 64)
        print("  q==64 examples: T=", T[idx[:5]], "L=", L[idx[:5]], "h=", h[idx[:5]], "T_new=", T_new[idx[:5]])
    print(f"q_hi = q>>2 range: [{q_hi.min()}, {q_hi.max()}]")

    # 1. Check algebraic approximation of H(T) >> 6 and q!
    print("\n=== ALGEBRAIC APPROXIMATION OF q FROM TOP BITS OF M ===")
    for k in (4, 5, 6, 7):
        A = M >> (13 - k)  # k-bit unsigned top of folded magnitude M
        # Exact M ≈ (A + 0.5) * 2^(13-k)
        # H ≈ M^2 / 16384 = (A+0.5)^2 * 2^(26-2k-14) = (A+0.5)^2 * 2^(12-2k)
        # q = (L+H)>>6 ≈ (A+0.5)^2 * 2^(6-2k)
        # Test exact integer formula: (A^2 + c1*A + c0) >> (2k - 6)
        sh = 2 * k - 6
        best = (999, None)
        for c1 in range(-2, 4):
            for c0 in range(-32, 64):
                g = (A * A + c1 * A + c0) >> sh
                diff = q - g
                span = int(diff.max() - diff.min())
                if span < best[0]:
                    best = (span, (c1, c0, int(diff.min()), int(diff.max())))
        print(f"  k={k} bits of M: (A^2 + {best[1][0]}*A + {best[1][1]})>>{sh}: diff in [{best[1][2]}, {best[1][3]}], span={best[0]} (<=3 means mod-4 unique!)")

    # Check INCLUDING sign s! Because C(T) = sgn * c3_mag + c4_mag is ~ +/- 60/2 = +/- 30 in H, which is +/- 0.5 in q!
    print("\n=== ALGEBRAIC APPROXIMATION OF q WITH SIGN s ===")
    for k in (4, 5, 6):
        A = M >> (13 - k)
        sh = 2 * k - 6
        # Try g(A, s) = (A^2 + c1*A + c0 + cs*s*A^3? or simple table per (s, A)!)
        # Actually, what is the MIN and MAX of q for each (s, A) bucket?!
        max_span_s = 0
        max_span_nos = 0
        for sv in (0, 1):
            for av in range(1 << k):
                mask = (s == sv) & (A == av)
                if np.any(mask):
                    sp = int(q[mask].max() - q[mask].min())
                    if sp > max_span_s:
                        max_span_s = sp
        for av in range(1 << k):
            mask = (A == av)
            if np.any(mask):
                sp = int(q[mask].max() - q[mask].min())
                if sp > max_span_nos:
                    max_span_nos = sp
        print(f"  k={k} top bits of M: max_span(q | A) = {max_span_nos}, max_span(q | s, A) = {max_span_s}  (need <=3 for mod-4, <=7 for mod-8!)")

    # 2. Check if q is ALSO determined by T_new top bits + q_mod4!
    print("\n=== CAN q BE DETERMINED FROM T_new TOP BITS + q_mod4 (FOR REVERSE/UNCOMPUTE)? ===")
    for k in range(4, 9):
        A_new = M_new >> (13 - k)
        key_s = (s << (k + 2)) | (A_new << 2) | q_mod4
        key_nos = (A_new << 2) | q_mod4
        print(f"  T_new top {k} bits of M_new + q_mod4: with_s amb={check_unique(key_s, q)}, without_s amb={check_unique(key_nos, q)}")

    # Check if the SAME function f(s, top k bits of M, q_mod4) works on BOTH T_old AND T_new!!
    print("\n=== DOES ONE SINGLE FUNCTION f(s, M_top, q_mod4) WORK ON BOTH T_old AND T_new?! ===")
    for k in range(4, 9):
        k_old = (s << (k + 2)) | ((M >> (13 - k)) << 2) | q_mod4
        k_new = (s << (k + 2)) | ((M_new >> (13 - k)) << 2) | q_mod4
        keys_both = np.concatenate([k_old, k_new])
        vals_both = np.concatenate([q, q])
        amb_s = check_unique(keys_both, vals_both)

        k_old0 = ((M >> (13 - k)) << 2) | q_mod4
        k_new0 = ((M_new >> (13 - k)) << 2) | q_mod4
        amb_0 = check_unique(np.concatenate([k_old0, k_new0]), vals_both)
        print(f"  BOTH sides k={k}: with_s amb={amb_s}, without_s amb={amb_0}")

    # 3. What if we use 3 carry bits (q_mod8) instead of 2 (q_mod4)?!
    print("\n=== WHAT IF LOW BLOCK EMITS 3 CARRY BITS (q_mod8, i.e. 6+3 wires)? ===")
    for k in range(3, 8):
        k_old = (s << (k + 3)) | ((M >> (13 - k)) << 3) | q_mod8
        k_new = (s << (k + 3)) | ((M_new >> (13 - k)) << 3) | q_mod8
        amb_old = check_unique(k_old, q)
        amb_new = check_unique(k_new, q)
        amb_both = check_unique(np.concatenate([k_old, k_new]), np.concatenate([q, q]))
        amb_old0 = check_unique(((M >> (13 - k)) << 3) | q_mod8, q)
        amb_both0 = check_unique(np.concatenate([((M >> (13 - k)) << 3) | q_mod8, ((M_new >> (13 - k)) << 3) | q_mod8]), np.concatenate([q, q]))
        print(f"  q_mod8, k={k}: old(s)={amb_old} new(s)={amb_new} BOTH(s)={amb_both} | old(no s)={amb_old0} BOTH(no s)={amb_both0}")

    # 4. Check RECOVER: how to compute q_mod4[1] (or q) from U alone!
    # Wait: U has U[0]=T[0], U[1..6]=L_out, U[7..20]=T_new!
    # Notice: T_new = T + q, L_out = (L + H(T)) mod 64, and c0 = q & 1 = T[0] ^ T_new[0]!
    # So from U we ALREADY know:
    #   T_new (14 bits), L_out (6 bits), c0 = U[0] ^ T_new[0] (1 bit)!
    # Can we compute q directly from (T_new, L_out, c0) by algebra?
    # WAIT A SECOND!
    # Think algebraically about RECOVER:
    #   We know T_new and L_out and c0 = q & 1!
    #   What is (64 * T_new + L_out) - H(T_new)?!
    #   64 * T_new + L_out = 64 * T + L + H(T) = P + H(T)!
    #   Wait: H(T) ≈ H(T_new) - q * H'(T_new)!!
    #   Let's check how close H(T_new) is to H(T), and how close (L_out - H(T_new)) is to L!!
    print("\n=== ALGEBRAIC RECOVER ANALYSIS: HOW CLOSE IS H(T_new) TO H(T)? ===")
    h_new = H[T_new + 8192]
    dh = h_new - h
    print(f"  H(T_new) - H(T) range: [{dh.min()}, {dh.max()}]")
    # Wait: L = (64*q + L_out) - H(T) in [0, 63]!
    # So 64*q + L_out - H(T) in [0, 63]
    # => 64*q in [H(T) - L_out, H(T) - L_out + 63]
    # => q = floor((H(T) - L_out + 63) / 64) = ceil((H(T) - L_out) / 64)!!
    assert np.array_equal(q, (h - L_out + 63) >> 6)
    print("  EXACT IDENTITY VERIFIED: q == (H(T) - L_out + 63) >> 6 !")

    # Now what if we approximate H(T) from T_new?!
    # Since T = T_new - q ≈ T_new - H(T_new)/64:
    t_est = T_new - (h_new >> 6)
    h_est = H[np.clip(t_est, -8192, 8191) + 8192]
    err_h = h - h_est
    print(f"  H(T) - H(T_new - H(T_new)>>6) range: [{err_h.min()}, {err_h.max()}]")
    q_est = (h_est - L_out + 63) >> 6
    print(f"  q - q_est(1-step Newton) range: [{(q - q_est).min()}, {(q - q_est).max()}]")
    # WAIT A SECOND! Look at q - q_est with c0 = q & 1!!
    # If q - q_est is in {-1, 0, +1}, or {0, 1}, then knowing c0 = q & 1 UNIQUELY FIXES q!!
    # Let's check!
    print(f"  q - q_est histogram: {dict(zip(*np.unique(q - q_est, return_counts=True)))}")
    # Check using JUST H(T_new) (no Newton step!):
    q_est0 = (h_new - L_out + 63) >> 6
    print(f"  q - q_est0(H(T_new)) histogram: {dict(zip(*np.unique(q - q_est0, return_counts=True)))}")

    # WAIT A SECOND! What is the MINIMUM number of bits of T_new + L_out + c0 to recover c1 = (q>>1)&1?!
    # Wait: earlier we only checked top kbits of M_new (symmetric) WITHOUT T_new[0..4]!
    # What about (s, M_new >> sh, L_out >> lsh, c0)?
    print("\n=== MINIMAL SUPPORT FOR RECOVERING c1 = (q>>1)&1 (AND FULL q) FROM (T_new, L_out, c0) ===")
    c0 = q & 1
    c1 = (q >> 1) & 1
    for lbits in (0, 1, 2, 3, 4, 5, 6):
        ltop = L_out >> (6 - lbits) if lbits > 0 else np.zeros_like(L_out)
        for k in range(4, 11):
            mtop = M_new >> (13 - k)
            # With s and c0
            key = (s << (k + lbits + 1)) | (mtop << (lbits + 1)) | (ltop << 1) | c0
            bc1 = check_unique(key, c1)
            bq = check_unique(key, q)
            if bc1 == 0:
                print(f"  s + M_new_top[{k}] + L_out_top[{lbits}] + c0 ({1+k+lbits+1} bits): bad_c1={bc1}, bad_q={bq}")
                break

if __name__ == "__main__":
    main()
