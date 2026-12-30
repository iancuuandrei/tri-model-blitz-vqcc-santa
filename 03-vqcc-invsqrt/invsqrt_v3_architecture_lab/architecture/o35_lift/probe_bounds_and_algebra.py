# SPDX-License-Identifier: Apache-2.0
"""Check GF(2) rank bounds, narrow adder costs, algebraic LIFT formulas, and algebraic RECOVER formulas."""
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
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "neon58_short"))

from short_audit import formula
import invsqrt_fc_narrow as NW

def gf2_rank(rows):
    basis = {}
    for x in rows:
        x = int(x)
        while x:
            b = x.bit_length() - 1
            if b not in basis:
                basis[b] = x
                break
            x ^= basis[b]
    return len(basis)

def main():
    # 1. Narrow adder costs for n = 10..14 and C = 2..5
    print("=== NARROW ADDER COSTS: NW.fwd (n-1) + NW.plan(L=n-2, C) ===")
    for n in (10, 11, 12, 13, 14):
        L = n - 2
        row = f"  n={n:2d} (fwd={n-1:2d}, L={L:2d}):"
        for C in (2, 3, 4, 5):
            mv, cost = NW.plan(L, C)
            s = f"{cost:5.2f} (tot={n-1+cost:5.2f})" if mv is not None else "  None       "
            row += f"  C={C}:{s}"
        print(row)

    # Load legal unique P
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

    # 2. GF(2) rank bounds between Cut 1 and Cut 2 (on sample of 2000 legal P, plus check full!)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(p_u), size=2000, replace=False)
    # Include extreme points
    idx = np.unique(np.r_[idx, 0, len(p_u)-1, np.flatnonzero(q==64)])
    Ts = T[idx] & ((1<<14)-1)
    Tns = T_new[idx] & ((1<<14)-1)
    Ls = L_out[idx]
    qs = q[idx] & 3
    U0 = Ts & 1

    # Cut 2: const (1) + U0 (1) + L_out (6) + T_new (14) = 22 bits
    cut2 = 1 | (U0 << 1) | (Ls << 2) | (Tns << 8)
    # Cut 1A (carry = q mod 4): const (1) + L_out (6) + q_mod4 (2) + T_old (14) = 23 bits
    cut1A = 1 | (Ls << 1) | (qs << 7) | (Ts << 9)
    unionA = cut1A | (Tns << 23)
    # Cut 1B (carry = T_new[0..1], i.e. (U>>1) mod 256): const (1) + L_out (6) + T_new[0..1] (2) + T_old (14)
    cut1B = 1 | (Ls << 1) | ((Tns & 3) << 7) | (Ts << 9)
    unionB = cut1B | (Tns << 23)
    # Cut 1C (carry = q mod 8, 3 carry bits):
    cut1C = 1 | (Ls << 1) | ((q[idx] & 7) << 7) | (Ts << 10)
    unionC = cut1C | (Tns << 24)

    r2 = gf2_rank(cut2)
    r1A, ruA = gf2_rank(cut1A), gf2_rank(unionA)
    r1B, ruB = gf2_rank(cut1B), gf2_rank(unionB)
    r1C, ruC = gf2_rank(cut1C), gf2_rank(unionC)
    print("\n=== GF(2) RANK LOWER BOUNDS (HIGH HALF ONLY, IGNORING v/k WHICH ARE INVARIANT) ===")
    print(f"  Interface A (carry=q mod 4):       r1={r1A}, r2={r2}, ru={ruA} => fwd>={ruA-r1A}, rev>={ruA-r2}, SUM>={2*ruA-r1A-r2}")
    print(f"  Interface B (carry=T_new[0..1]):   r1={r1B}, r2={r2}, ru={ruB} => fwd>={ruB-r1B}, rev>={ruB-r2}, SUM>={2*ruB-r1B-r2}")
    print(f"  Interface C (carry=q mod 8):       r1={r1C}, r2={r2}, ru={ruC} => fwd>={ruC-r1C}, rev>={ruC-r2}, SUM>={2*ruC-r1C-r2}")

    # 3. Check sign-conditioned error of q_est0(H(T_new)) AND simple algebraic H_approx(T_new)!
    print("\n=== RECOVER ALGEBRA: q - q_est0 BY SIGN s ===")
    h_new = H[T_new + 8192]
    q_est0 = (h_new - L_out + 63) >> 6
    for sv in (0, 1):
        d = q[s == sv] - q_est0[s == sv]
        print(f"  s={sv}: q - ((H(T_new) - L_out + 63)>>6) histogram = {dict(zip(*np.unique(d, return_counts=True)))}")

    # Now test: what if we approximate H(T_new) by a COARSE function of M_new and s?!
    # Recall: H(T) ≈ (2T+1)^2 / 2^16 + C(T)/2 = (M + 0.5)^2 / 2^14 + C(T)/2!
    # Wait: T_old = T_new - q ≈ T_new - M_new^2 / 2^20!
    # So:
    #   If s == 0 (T >= 0): M_old = M_new - q ≈ M_new - M_new^2 / 2^20
    #   If s == 1 (T < 0):  M_old = M_new + q ≈ M_new + M_new^2 / 2^20
    # Let's check H(T) as a function of M_new and s!
    # Notice:
    #   H(T) ≈ M_old^2 / 2^14 + (1-2s)*M_old^3 / 2^34
    #        ≈ (M_new - (1-2s)*M_new^2/2^20)^2 / 2^14 + (1-2s)*M_new^3 / 2^34
    #        = M_new^2 / 2^14 - 2*(1-2s)*M_new^3 / 2^34 + (1-2s)*M_new^3 / 2^34
    #        = M_new^2 / 2^14 - (1-2s)*M_new^3 / 2^34 !!
    # WAIT A SECOND!! LOOK AT THAT CANCELLATION!!
    # The cubic term in H(T_old) is +(1-2s)*M^3 / 2^34, and the Taylor shift from T_new to T_old is -2*(1-2s)*M^3 / 2^34!
    # So H(T_old) as a function of M_new is M_new^2/2^14 - (1-2s)*M_new^3/2^34 (which is JUST -C(T_new)/2 instead of +C(T_new)/2!!)!
    # LET'S TEST THAT!
    print("\n=== TESTING TAYLOR-SHIFTED APPROXIMATION OF H(T_old) FROM M_new AND s ===")
    for k in (5, 6, 7, 8, 9):
        A = M_new >> (13 - k)
        # Approximate H(T_old) using ONLY top k bits of M_new (and s)!
        # Exact target is h = H(T_old).
        # Wait: what is the span of (h - L_out) per (s, A, L_out>>lsh) or how accurate can h_approx(s, A) be?
        # Compute optimal midpoint h_approx(s, A) = (min(h) + max(h)) // 2 for each (s, A)!
        err_min, err_max = 10**9, -10**9
        max_span_h = 0
        for sv in (0, 1):
            for av in range(1 << k):
                mask = (s == sv) & (A == av)
                if np.any(mask):
                    lo, hi = int(h[mask].min()), int(h[mask].max())
                    sp = hi - lo
                    if sp > max_span_h:
                        max_span_h = sp
        # Also test WITHOUT s!
        max_span_h_nos = 0
        for av in range(1 << k):
            mask = (A == av)
            if np.any(mask):
                sp = int(h[mask].max() - h[mask].min())
                if sp > max_span_h_nos:
                    max_span_h_nos = sp
        print(f"  k={k} top bits of M_new: max_span(H(T_old) | s, A) = {max_span_h:4d}, without s = {max_span_h_nos:4d}  (need <= 64 for q-q_est in {{0,1}}!)")

    # Check exact error of M_new^2/2^14 - (1-2s)*M_new^3/2^34!
    h_taylor = ((M_new.astype(np.float64) + 0.5)**2) / 16384.0 - (1 - 2*s) * ((M_new.astype(np.float64) + 0.5)**3) / (2.0**34)
    dh_t = h - np.rint(h_taylor).astype(np.int64)
    print(f"  H(T_old) - [M_new^2/2^14 - (1-2s)M_new^3/2^34]: range = [{dh_t.min()}, {dh_t.max()}] (width={dh_t.max()-dh_t.min()})")
    # Check using ONLY M_new^2 / 2^14 (NO cubic, NO s!!):
    h_quad = (M_new * M_new) >> 14
    dh_q = h - h_quad
    print(f"  H(T_old) - (M_new^2 >> 14) [NO s, NO cubic]: range = [{dh_q.min()}, {dh_q.max()}] (width={dh_q.max()-dh_q.min()})")
    # Wait: if width <= 64, then q - ((h_quad - L_out + bias) >> 6) is in {0, 1}!!
    # Let's check for BOTH h_quad and h_taylor!!
    for name, ha in [("M_new^2>>14 (NO s)", h_quad), ("Taylor (with s)", np.rint(h_taylor).astype(np.int64))]:
        best = (999, None)
        for bias in range(-128, 128):
            qe = (ha - L_out + bias) >> 6
            d = q - qe
            sp = int(d.max() - d.min())
            if sp < best[0]:
                best = (sp, (bias, int(d.min()), int(d.max()), dict(zip(*np.unique(d, return_counts=True)))))
        print(f"  {name}: best bias={best[1][0]} -> q - q_est in [{best[1][1]}, {best[1][2]}], span={best[0]}, hist={best[1][3]}")

    # 4. WAIT A SECOND! Check truncated M_new (top k bits!) with Taylor/quad formula for RECOVER!!
    print("\n=== TRUNCATED M_new FORMULA FOR RECOVER (q - q_est span <= 1 means c0 FIXES ALL OF q!!) ===")
    for k in (6, 7, 8):
        A = M_new >> (13 - k)  # k bits
        # h_approx = ((2*A + 1)^2 >> (2*k - 12)) ... wait (A+0.5)^2 * 2^(12-2k)
        # Try with s:
        # First compute exact per-(s, A) optimal h_approx to see if span<=1 is EVEN POSSIBLE at k=6,7,8!
        # For a given h_approx(s, A), we want q - ((h_approx - L_out + 63) >> 6) in {0, 1} for ALL (L_out, q) in bucket (s, A)!
        # Wait: q = (h - L_out + 63) >> 6.
        # If h_approx <= h <= h_approx + 64, then:
        #   (h_approx - L_out + 63) >> 6 <= (h - L_out + 63) >> 6 <= (h_approx + 64 - L_out + 63) >> 6 = ((h_approx - L_out + 63) >> 6) + 1 !!
        # SO q - q_est in {0, 1} IS GUARANTEED WHENEVER max(h) - min(h) <= 64 IN EVERY BUCKET!!
        # Wait: even better, check exact condition on q directly:
        # For each (s, A), is there an integer H0 such that for all points in bucket (s, A),
        #   q - ((H0 - L_out + 63) >> 6) in {0, 1}?
        # Equivalently: 64*q - 63 + L_out <= H0 + 64? Wait:
        #   q_est = floor((H0 - L_out + 63) / 64).
        #   We need q_est <= q <= q_est + 1, i.e., q - 1 <= floor((H0 - L_out + 63) / 64) <= q
        #   <=> 64*(q - 1) <= H0 - L_out + 63 <= 64*q + 63
        #   <=> 64*q + L_out - 127 <= H0 <= 64*q + L_out!
        # Notice 64*q + L_out == L + h! So we need max(L + h) - 127 <= min(L + h), i.e., max(L + h) - min(L + h) <= 127!
        ok_s = True; max_w_s = 0
        for sv in (0, 1):
            for av in range(1 << k):
                mask = (s == sv) & (A == av)
                if np.any(mask):
                    lo = int((64 * q[mask] + L_out[mask] - 127).max())
                    hi = int((64 * q[mask] + L_out[mask]).min())
                    w = int((64 * q[mask] + L_out[mask]).max() - (64 * q[mask] + L_out[mask]).min())
                    max_w_s = max(max_w_s, w)
                    if lo > hi:
                        ok_s = False
        ok_nos = True; max_w_nos = 0
        for av in range(1 << k):
            mask = (A == av)
            if np.any(mask):
                lo = int((64 * q[mask] + L_out[mask] - 127).max())
                hi = int((64 * q[mask] + L_out[mask]).min())
                w = int((64 * q[mask] + L_out[mask]).max() - (64 * q[mask] + L_out[mask]).min())
                max_w_nos = max(max_w_nos, w)
                if lo > hi:
                    ok_nos = False
        print(f"  k={k} top bits of M_new: H0 exists (q-q_est in {{0,1}})? with_s={ok_s} (max_w={max_w_s}/127), no_s={ok_nos} (max_w={max_w_nos}/127)")

if __name__ == "__main__":
    main()
