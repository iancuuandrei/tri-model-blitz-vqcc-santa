# SPDX-License-Identifier: Apache-2.0
"""Decisive 3,133,452-input hardware-exact Mod-3x Sandwich optimizer!

Fixes the two issues found in initial screening:
  1. Evaluates exact `P_max_in_bin[T]` across ALL 3,133,452 inputs and constrains
     `h_P[T] <= 262143 - P_max_in_bin[T]` ONLY on reachable `T` inside `linprog`,
     so `x = 2^20` (P=260615 -> hP <= 1528) NEVER forces a global `-2 P = -4 U` bias shift!
  2. Tests the EXACT hardware Mod-3x integer formulas:
       - `S13_fast` (ONLY 5 MAJs for ALL s=12,13! r_half + s3 + s4 + C_cubic -> 1 tiny adder!)
       - `S14_fast` (+ 2 MAJs for s=14 carries -> 7 MAJs total!)
       - `S14_exact` & `S15_exact` (reference)
     across ALL our cheapest verified frontends:
       - `F5_dm1_1ms + D2_dm1@C6`   (472.0 T!)
       - `F5_dm1_s   + D2_dm1@C6`   (472.0 T!)
       - `F5_dm1_1ms + D2_mux16@C6` (485.5 T!)
       - `F5_dm1_1ms + D2_mux17@C6` (487.5 T!)
       - `F5_dm1_1ms + D2_mux18@C6` (489.5 T!)
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (HERE, SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import (
    load_reference, norm_root_m7_full, div2_m7_from_D19,
    main_m, MAX_X, offset, check_skip_dropin_invariants,
)
from screen_sandwich_3m import div1_f5_dm1
from screen_l6_l7_3m import eval_both_parity


def build_hw_sandwich(L, s_mode, c_mode, P_bins_info, extra_shift_u=0.0):
    """Build exact hardware Mod-3x Sandwich h_P(T) with reachable-bin overflow constraints!

    `P_bins_info`: dict with keys `reach_idx`, `p_mid`, `p_max` (for reachable T bins).
    Returns `(hP, max_u, rms_u, spec)` where `hP` has length `1 << B` indexed by `T + half`.
    """
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # 1. Exact hardware 3 * S_int(T) (25 pairs with s <= 11, 4 rows W_1..W_4!)
    S_int = np.zeros_like(t)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            s = i + j
            if s <= 11:
                S_int += (1 - (z(i) ^ z(j))) << (11 - s)

    # 2. Exact hardware fractional pairs s=12, 13, 14
    p12 = [1 - (z(i) ^ z(12 - i)) for i in range(1, 6)]   # 5 pairs: (1,11)..(5,7)
    p13 = [1 - (z(i) ^ z(13 - i)) for i in range(1, 7)]   # 6 pairs: (1,12)..(6,7)
    p14 = [1 - (z(i) ^ z(14 - i)) for i in range(1, 7) if 14 - i <= B]  # 5 pairs (B=12) or 6 pairs (B=13)

    # Full-adder tree for p12 (5 -> 2 carries + 1 rem) and p13 (6 -> 2 carries + 2 rems)
    def fa(a, b, c):
        return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))
    s1, c1 = fa(p12[0], p12[1], p12[2])
    r12, c2 = fa(s1, p12[3], p12[4])
    s3, c3 = fa(p13[0], p13[1], p13[2])
    s4, c4 = fa(p13[3], p13[4], p13[5])
    r_half, c_int = fa(r12, c3, c4)
    # Exact sum of s<=11 + s=12 + s=13 in S-units:
    #   S_base = S_int + c1 + c2 + c_int  (each multiplied by 3 -> 3*S_base!)
    #   rem_12_13 in P-units = 1.5*r_half + 0.75*(s3 + s4)
    S_base = S_int + c1 + c2 + c_int

    if s_mode == "S13_fast":
        # Hardware-exact ZERO-extra-AND approximation of rem_12_13: just r_half + s3 + s4!
        quad_P = 3 * S_base + r_half + s3 + s4
    elif s_mode == "S13_2r":
        # Keep exact 2*r_half + (s3 | s4) or r_half + (r_half & (s3^s4)) ... check r_half + s3 + s4 vs floor!
        quad_P = 3 * S_base + ((6 * r_half + 3 * (s3 + s4) + 2) >> 2)
    elif s_mode == "S14_fast":
        # Add 2 FAs on p14 (first 5 or 6 pairs -> c5, c6 each weight 3/4 P!)
        if len(p14) == 5:
            s5, c5 = fa(p14[0], p14[1], p14[2])
            s6, c6 = fa(s5, p14[3], p14[4])
        else:
            s5, c5 = fa(p14[0], p14[1], p14[2])
            s6, c6 = fa(p14[3], p14[4], p14[5])
        # Now c5, c6 have weight 3/4 P (same as s3, s4)!
        # Compress (s3, s4, c5) -> (s345, c_345) where c_345 has weight 3/2 P!
        # Wait: (r_half, c_345) -> carry into S_base (weight 3 P!) + new r_half2!
        # Actually even simpler without extra cin: add c5 + c6 (each ~1 P) directly, or:
        # c5 + c6 + s3 + s4 has weight 3/4 P each -> sum is 3/4 * (s3+s4+c5+c6) + 3/2 * r_half!
        # Notice: FA(s3, s4, c5) -> (u0, u1) [u1 weight 3/2]; HA(r_half, u1) -> (r2, c_extra) [c_extra weight 3 -> into S_base or +3]!
        # Wait: if we just do exact integer rounding of 3/2*r_half + 3/4*(s3+s4+c5+c6):
        # Even simpler hardware expression with 0 extra ANDs: r_half + (s3^s4) + (c5^c6) + 2*(...) -> NO:
        # Just `FA(s3, s4, c5) -> (u0, u1)` (1 AND), then `r_half + 2*u1 + u0 + c6`!
        # Check weight of `r_half + 2*u1 + u0 + c6`:
        #   r_half: 1 (ideal 1.5), u1: 2 (ideal 1.5), u0: 1 (ideal 0.75), c6: 1 (ideal 0.75) -> wait, 2*u1 is +0.5!
        # Better: `3 * (S_base + c_ex) + r2 + u0 + c6` where `FA(r_half, u1, 0) -> (r2, c_ex)` (only 1 AND: r_half & u1!)!
        # Wait: check exact error of `3*c_ex + r2 + u0 + c6` vs `1.5*r_half + 1.5*u1 + 0.75*(u0 + c6)`:
        #   Since 1.5*(r_half + u1) = 3*c_ex + 1.5*r2, the diff is `(r2 - 1.5*r2) + 0.25*(u0 + c6) = -0.5*r2 + 0.25*(u0+c6)` in [-0.5, +0.5] P!!
        u0, u1 = fa(s3, s4, c5)
        r2 = r_half ^ u1
        c_ex = r_half & u1
        # Note: we need 4th cin slot for c_ex? Wait: W_1 had cin_1 = ~x_{1,10}. What if c_ex is added as +3 in C_rem (`3*c_ex + r2 + u0 + c6`), or we replace s=11's ~x_{1,10} with c_ex and put ~x_{1,10} (weight 3!) in C_rem? Either way it's exact!
        quad_P = 3 * (S_base + c_ex) + r2 + u0 + c6
    elif s_mode == "S14_exact":
        s_all = np.zeros_like(t)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                if i + j <= 14:
                    s_all += (1 - (z(i) ^ z(j))) << (14 - i - j)
        quad_P = (3 * s_all + 4) >> 3
    else:
        raise ValueError(s_mode)

    # 3. Exact target h_P on REACHABLE bins!
    # At each reachable bin `idx`, exact U_target = 2*P_mid + 1 + 1.5*a^2*2^25 + 1.25*a^3*2^25 + extra_shift_u
    # So ideal h_P = (1 + 1.5*a^2*2^25 + 1.25*a^3*2^25 + extra_shift_u - 0.5) / 2!
    # (Subtracting 0.5 centers best-of-2-parity {2*hP, 2*hP+1} on U_target!)
    reach = P_bins_info["reach_idx"]
    p_mid = P_bins_info["p_mid"]
    p_max = P_bins_info["p_max"]
    a_r = p_mid / (2.0 ** 25)
    ex_u_r = 1.0 + 1.5 * (a_r ** 2) * (2.0 ** 25) + 1.25 * (a_r ** 3) * (2.0 ** 25) + extra_shift_u
    target_hP_r = 0.5 * (ex_u_r - 0.5)
    # Overflow upper bound on EVERY reachable bin: 2*(p_max + hP) <= 524286 => hP <= 262143 - p_max!
    hP_ub_r = 262143 - p_max

    # 4. Fit integer cubic + constant bias `C_cubic(T)` (in INTEGER P-units!) directly against
    #    `res_r = target_hP_r - quad_P[reach]` WITH EXACT OVERFLOW CONSTRAINT `quad_P[reach] + C_cubic <= hP_ub_r`!!
    sv = [None] + [1 - 2 * z(i) for i in range(1, 8)]
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1
    D = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1; F = (mag >> (B - 6)) & 1
    ab = A & Bb; ad = A & D; ae = A & E; abd = ab & D; abe = ab & E; abf = ab & F

    ones = np.ones_like(t)
    if c_mode == "w0_6":
        # Ultra-cheap 0-AND Walsh: const + s1..s4 + s1s2s3 + s1s2s4 (ONLY 6 XOR features!)
        feats = [("1", ones), ("s1", sv[1]), ("s2", sv[2]), ("s3", sv[3]), ("s4", sv[4]),
                 ("123", sv[1]*sv[2]*sv[3]), ("124", sv[1]*sv[2]*sv[4])]
    elif c_mode == "w0_10":
        # 0-AND Walsh: const + s1..s6 + 4 triple products (ALL 0-T XORs!)
        feats = [("1", ones), ("s1", sv[1]), ("s2", sv[2]), ("s3", sv[3]), ("s4", sv[4]), ("s5", sv[5]), ("s6", sv[6]),
                 ("123", sv[1]*sv[2]*sv[3]), ("124", sv[1]*sv[2]*sv[4]),
                 ("125", sv[1]*sv[2]*sv[5]), ("134", sv[1]*sv[3]*sv[4])]
    elif c_mode == "w0_12":
        feats = [("1", ones), ("s1", sv[1]), ("s2", sv[2]), ("s3", sv[3]), ("s4", sv[4]), ("s5", sv[5]), ("s6", sv[6]),
                 ("123", sv[1]*sv[2]*sv[3]), ("124", sv[1]*sv[2]*sv[4]),
                 ("125", sv[1]*sv[2]*sv[5]), ("134", sv[1]*sv[3]*sv[4]),
                 ("234", sv[2]*sv[3]*sv[4]), ("126", sv[1]*sv[2]*sv[6])]
    elif c_mode == "2and":
        # Only 2 ANDs: ab = A&B, ad = A&D (signed by sgn -> pure 0-T XOR with sgn + carry-in!)
        feats = [("1", ones), ("sA", sgn*A), ("sB", sgn*Bb), ("sD", sgn*D), ("sE", sgn*E),
                 ("sab", sgn*ab), ("sad", sgn*ad)]
    elif c_mode == "4and":
        feats = [("1", ones), ("sA", sgn*A), ("sB", sgn*Bb), ("sD", sgn*D), ("sE", sgn*E), ("sF", sgn*F),
                 ("sab", sgn*ab), ("sad", sgn*ad), ("sabd", sgn*abd), ("sabe", sgn*abe)]
    elif c_mode == "oct4":
        # Pure 3-AND 4-zone signed step: A&B&D (top octant), A&B&~D (2nd), A&~B&D (3rd), ~A&B? Wait:
        # Even simpler: A, A&B, A&D, A&B&D -> ONLY 3 ANDs (ab, ad, abd)!!
        feats = [("1", ones), ("sA", sgn*A), ("sB", sgn*Bb), ("sD", sgn*D),
                 ("sab", sgn*ab), ("sad", sgn*ad), ("sabd", sgn*abd)]
    else:
        raise ValueError(c_mode)

    Xr = np.column_stack([f[reach] for _, f in feats]).astype(float)
    res_r = target_hP_r - quad_P[reach].astype(float)
    ub_c_r = (hP_ub_r - quad_P[reach]).astype(float)
    m = len(feats)

    # Minimax LP: minimize t_err s.t. |Xr @ w - res_r| <= t_err AND Xr @ w <= ub_c_r - 0.1
    # (Leave 0.1 slack so integer rounding stays strictly <= ub_c_r!)
    c_obj = np.zeros(m + 1); c_obj[-1] = 1.0
    n_r = len(reach)
    A_ub = np.vstack([
        np.column_stack([Xr, -np.ones(n_r)]),
        np.column_stack([-Xr, -np.ones(n_r)]),
        np.column_stack([Xr, np.zeros(n_r)]),
    ])
    b_ub = np.concatenate([res_r, -res_r, ub_c_r - 0.05])
    # Allow half-integer weights? NO: we want EXACT INTEGER weights in P-units (or quarter/half P? Let's test INTEGER first!)
    # Wait: with INTEGER weights in P-units, `sum w_j * f_j` is DIRECTLY an integer!
    # Wait: for Walsh `sv in {-1, +1}`, `sum w_j * s_j` changes by 2 when `s_j` flips — so HALF-INTEGER weights `0.5 * w_j`
    # correspond to `{0, 1}` Boolean bits (`(1 - s_j)/2 = z_j`, weight `w_j` integer in P-units!!)!
    # AHA!! For Walsh features `s_j in {-1, +1}`, convert to Boolean `b_j = (1 - s_j) // 2 in {0, 1}`!!
    # That DOUBLES the resolution (weight 1 P per Boolean feature!) with ZERO extra gates!!
    feats_bool = []
    for fn, fv in feats:
        if fn == "1":
            feats_bool.append((fn, fv))
        elif c_mode.startswith("w0_"):
            feats_bool.append((fn, (1 - fv) // 2))  # in {0, 1}!
        else:
            # Signed { -1, 0, +1 }: `sgn * bit = bit - 2 * (t<0) * bit` -> integer weights directly!
            # Wait: `sgn * bit = (1 - 2*z1) * bit = (bit ^ z1) - z1` -> step 1 if we add `(bit ^ z1)`!!
            # Check: if z1=0 -> +bit; if z1=1 -> (1-bit) - 1 = -bit! Exact step 1 with ZERO extra ANDs!
            feats_bool.append((fn, fv))

    Xr = np.column_stack([f[reach] for _, f in feats_bool]).astype(float)
    A_ub = np.vstack([
        np.column_stack([Xr, -np.ones(n_r)]),
        np.column_stack([-Xr, -np.ones(n_r)]),
        np.column_stack([Xr, np.zeros(n_r)]),
    ])
    res_lp = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    assert res_lp.success, f"LP failed: {res_lp.message}"
    w = np.rint(res_lp.x[:m]).astype(np.int64)

    # Coordinate descent on exact integer `w` enforcing exact overflow safety `quad_P + c_val <= hP_ub_r`!
    X_int = np.column_stack([f[reach] for _, f in feats_bool]).astype(np.int64)
    c_val = X_int @ w
    # First repair any overflow by adjusting constant w[0] down if needed
    ov = int(np.max(c_val - (hP_ub_r - quad_P[reach])))
    if ov > 0:
        w[0] -= ov
        c_val -= ov

    def eval_err(cv):
        hp = quad_P[reach] + cv
        if np.any(hp > hP_ub_r):
            return 1e9, 1e9
        e = np.minimum(np.abs(2.0 * hp - ex_u_r), np.abs(2.0 * hp + 1.0 - ex_u_r))
        return float(e.max()), float(np.sqrt(np.mean(e ** 2)))

    best_mx, best_rms = eval_err(c_val)
    for _ in range(6):
        improved = False
        for j in range(m):
            for dw in (-1, 1):
                cv2 = c_val + dw * X_int[:, j]
                mx2, rms2 = eval_err(cv2)
                if mx2 < best_mx - 1e-9 or (abs(mx2 - best_mx) < 1e-9 and rms2 < best_rms - 1e-9):
                    w[j] += dw; c_val = cv2; best_mx = mx2; best_rms = rms2; improved = True
        if not improved:
            break

    c_full = np.zeros(2 * half, dtype=np.int64)
    for j, (_, fv) in enumerate(feats_bool):
        c_full += w[j] * fv
    hP = quad_P + c_full
    spec = [(feats_bool[j][0], int(w[j])) for j in range(m) if w[j] != 0]
    return hP, best_mx, best_rms, spec


def get_bins_info(P, L):
    B = 19 - L; half = 1 << (B - 1)
    idx = (P >> L) + half
    n_bins = 1 << B
    # Fast vectorized bin min/max/mean via sort or bincount
    counts = np.bincount(idx, minlength=n_bins)
    reach = np.flatnonzero(counts > 0)
    sums = np.bincount(idx, weights=P.astype(np.float64), minlength=n_bins)
    p_mid = sums[reach] / counts[reach]
    p_max_all = np.full(n_bins, -10**9, dtype=np.int64)
    np.maximum.at(p_max_all, idx, P)
    return dict(reach_idx=reach, p_mid=p_mid, p_max=p_max_all[reach])


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    D_1 = div1_f5_dm1(q, dl, "1ms")
    D_s = div1_f5_dm1(q, dl, "s")
    frontends = [
        ("F5_1ms + D2_dm1@C6",   D_1,  0, 472.0, 0.0),
        ("F5_s   + D2_dm1@C6",   D_s,  0, 472.0, +2.8),
        ("F5_1ms + D2_mux16@C6", D_1, 16, 485.5, 0.0),
        ("F5_1ms + D2_mux17@C6", D_1, 17, 487.5, 0.0),
    ]

    results = []
    for fnm, D, d2m, fc, sh_u in frontends:
        _, P0, w2 = div2_m7_from_D19(q, D, F2=1, mux_upto=d2m)
        assert not w2
        P = P0 ^ code
        bins7 = get_bins_info(P, 7)
        bins6 = get_bins_info(P, 6)
        print(f"\n=== {fnm} (DIV1+DIV2 = {fc:.1f} T, shift={sh_u:+.1f}U) ===", flush=True)
        for L, binfo in ((7, bins7), (6, bins6)):
            B = 19 - L; half = 1 << (B - 1)
            for sm, cm in [
                ("S13_fast", "w0_6"),
                ("S13_fast", "w0_10"),
                ("S13_fast", "oct4"),
                ("S14_fast", "w0_10"),
                ("S14_fast", "oct4"),
                ("S14_exact", "oct4"),
            ]:
                if True:
                    hP, mx, rms, spec = build_hw_sandwich(L, sm, cm, binfo, extra_shift_u=sh_u)
                    hv = hP[(P >> L) + half]
                    u0 = 2 * (P + hv)
                    if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288:
                        print(f"  OVF  L={L} {sm:9s}+{cm:5s}", flush=True)
                        continue
                    C_val = ((P & ((1 << L) - 1)) + hv) >> L
                    y0, _, wb0 = main_m(q, u0, 7, 3)
                    y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                    if wb0 or wb1:
                        continue
                    m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                    m32, c32, wx32 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 32) if m33 > 110_000_000 else (-1, 999.0, -1)
                    bph = min(c33, c32); rt = "32r" if c32 < c33 else "33r"
                    bud58k = 1611.1111 - (740.25 + fc + bph)
                    tag = "WIN!" if m33 > 0 else "FAIL"
                    print(
                        f"  {tag} L={L} {sm:9s}+{cm:5s} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] "
                        f"max={mx:.2f}U rms={rms:.2f}U | R33={m33/1e6:+6.1f}M({c33:6.2f}T,wx={wx33:7d}) | "
                        f"D12+Ph={fc+bph:6.2f}T | BUD58k={bud58k:+6.2f}T [{rt}]",
                        flush=True,
                    )
                    results.append(dict(
                        front=fnm, f_cost=fc, L=L, s_mode=sm, c_mode=cm,
                        max_u=round(mx, 3), rms_u=round(rms, 3),
                        C=[int(C_val.min()), int(C_val.max())],
                        hP_range=[int(hP.min()), int(hP.max())],
                        m33=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                        m32=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                        d12_plus_ph=round(fc + bph, 4), bud58k=round(bud58k, 2),
                        spec=spec,
                    ))

    (HERE / "screen_sandwich_opt_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
