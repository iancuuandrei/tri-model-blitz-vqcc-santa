# SPDX-License-Identifier: Apache-2.0
"""Fast 3-part hunt:
  Part 1: Zero-T DIV2 (ext/j12/j13) + Zero-T SCALE_fwd (a8,b9) + 1-wire conditioned SCALE_fwd
          for unlocking D2_dm1 (-16.5 T in DIV2!) across all 63 small inputs x=1..63!
  Part 2: Exact full-3.13M drop63=True sweep over ub in {-2,-1,0,+1,+2} for L=6 and L=7
          on cached D2_dm1 / F2=0 / a13 DBs (seeing true x>63 feasibility!).
  Part 3: Exact FULL-3.13M per-bin L=8 (B=12) ORACLE margin on j6_1, aall, aall_f22, aall_d2dm1!
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import time
import warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"neon58_short", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T
import full_domain_verify as FD
from short_parity import apply, N
from round_lp import fit as round_lp_fit
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, batches, SN0, BASE_CFG

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")


def div1_mask(Q, delta, adapt_js):
    """F1=5, j6=1, j7=s, j=8..18 uses adapt(s7) if j in adapt_js else dm1."""
    U = delta.astype(np.int64) << 5
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    wraps = 0
    for j in range(1, 19):
        sj = s[j]; bj = 1 - sj
        sq_pos = 6 - 2 * j
        if sq_pos >= -5:
            T_val = (B_acc << (14 - 2 * j)) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 7)
            if rsh == -1:
                T_val = B_full << 1; cin = 1
            elif rsh == 1:
                T_val = B_full >> 1; cin = sj
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = (B_full >> (rsh - 2)) & 1
                cin = np.where(sj == s[7], d_m2, d_m1) if j in adapt_js else d_m1
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        U_w = E._wrap(U_next, 21 - j)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, wraps


def div2_dm1_tweak(Q, V_in, j12="s", j13="v0", ext_mode="s13_v0"):
    """F2=1 D2_dm1 with configurable 0-T j12, j13, and ext (all telescope -> 0-T D2_LOW, 42 T j14..19!)."""
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << 1
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, 20):
        sj = s[j]; sh = 11 - j
        if sh >= 0:
            T_val = d << (sh + 1); cin = 0; ext = 0
        elif sh == -1:  # j=12
            T_val = (d >> 1) << 1
            if j12 == "s": cin = sj << 1
            elif j12 == "1ms": cin = (1 - sj) << 1
            elif j12 == "1": cin = 2
            elif j12 == "0": cin = 0
            ext = 0
        elif sh == -2:  # j=13
            T_val = (d >> 2) << 1
            v0 = Q & 1
            if j13 == "v0": cin = v0 << 1
            elif j13 == "nv0": cin = (1 - v0) << 1
            elif j13 == "s": cin = sj << 1
            elif j13 == "1ms": cin = (1 - sj) << 1
            elif j13 == "1": cin = 2
            elif j13 == "0": cin = 0
            ext = 0
        else:
            rsh = -(sh + 1)
            T_val = d >> rsh
            cin = (d >> (rsh - 1)) & 1
            if sh == -3:
                s13 = s[13]; v0 = Q & 1
                if ext_mode == "s13_v0": ext = s13 ^ v0
                elif ext_mode == "1_s13_v0": ext = 1 ^ s13 ^ v0
                elif ext_mode == "0": ext = 0
                elif ext_mode == "1": ext = 1
                elif ext_mode == "s13": ext = s13
                elif ext_mode == "1_s13": ext = 1 ^ s13
                elif ext_mode == "v0": ext = v0
                elif ext_mode == "nv0": ext = 1 ^ v0
            else:
                ext = 0
        V_next = V + ext - (1 - 2 * sj) * (T_val + cin)
        V_w = E._wrap(V_next, max(1, 10 + sh))
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    return s, wraps


def p_raw_from_z2(z2):
    P = -(z2[1] << 19)
    for jj in range(2, 21):
        P += (1 - z2[jj]) << (20 - jj)
    return P


def check_x63(P, q, k, L=6, ub=1, cmode="4q_2and"):
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    T_bin = P >> L; Z = z_bits(T_bin, B)
    sq, _, _ = folded_square_trunc(Z, B, so, 16, keep_half=True)
    c3 = np.minimum(eval_cubic_unclamped(Z, cmode), 60)
    fe = (sq + c3 + ub) & ~1
    u0 = 2 * P + fe; u1 = u0 | 1
    y0, _ = E.main_m(q, u0, 6); w0 = T.obs_standard(y0, k)
    y1, _ = E.main_m(q, u1, 6); w1 = T.obs_standard(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"][:63]).view(np.int64) + apply(w0, BASE_CFG["delta"])
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"][:63]).view(np.int64) + apply(w1, BASE_CFG["delta"])
    tol63 = ref["tol"][:63]
    sb = np.maximum(tol63 - np.abs(e0), tol63 - np.abs(e1))
    min_rat = float(np.max(np.minimum(np.abs(e0), np.abs(e1)) / tol63))
    n_bad = int(np.sum(sb < 0))
    return n_bad, int(sb.min()), min_rat


print("=" * 95)
print("PART 1: x=1..63 CHECK FOR ZERO-T SCALE_FWD (a8,b9) + ZERO-T DIV2_DM1 TWEAKS")
print("=" * 95, flush=True)
xs63 = np.arange(1, 64, dtype=np.int64)
k63, n63, q63, dr63 = FD.norm_root_full_m(xs63, 6, small_n=SN0)

# First: pure 0-T SCALE_fwd (a8, b9) on baseline D2_dm1 (j12=s, j13=v0, ext=s13_v0)
for d1_name, ajs in [
    ("aall", set(range(8, 19))),
    ("a17",  set(range(8, 18))),
    ("j61",  set(range(8, 17))),
    ("a15",  set(range(8, 16))),
    ("a14",  set(range(8, 15))),
    ("k9_17", set(range(9, 18))),
    ("k10_17", set(range(10, 18))),
]:
    s1, w1 = div1_mask(q63, dr63, ajs)
    D63 = E.div2_dividend_m(s1, 18)
    z2, w2 = div2_dm1_tweak(q63, D63, "s", "v0", "s13_v0")
    Praw = p_raw_from_z2(z2)
    hits = []
    for a8, b9 in [(1,2),(1,3),(2,1),(2,3),(3,1),(3,2)]:
        P = Praw ^ np.where(k63 == 8, a8, np.where(k63 == 9, b9, 0))
        for ub in (0, 1):
            nb6, m6, r6 = check_x63(P, q63, k63, L=6, ub=ub)
            nb7, m7, r7 = check_x63(P, q63, k63, L=7, ub=ub)
            if nb6 == 0 or nb7 == 0:
                hits.append(f"({a8},{b9})ub{ub}:L6={nb6}({r6:.3f}),L7={nb7}({r7:.3f})")
    print(f"  {d1_name:7s} + D2_dm1(base): {len(hits)} hits -> {hits[:6]}", flush=True)

# Second: scan ALL 0-T DIV2_dm1 tweaks (j12 x j13 x ext) x (a8,b9) on aall & j61!
print("\n--- Zero-T DIV2_dm1 (j12, j13, ext) x (a8, b9) scan on aall (x=1..63, L=6 & L=7) ---", flush=True)
s1_aall, _ = div1_mask(q63, dr63, set(range(8, 19)))
D_aall = E.div2_dividend_m(s1_aall, 18)
best_tweaks = []
for j12 in ("s", "1ms", "1", "0"):
    for j13 in ("v0", "nv0", "s", "1ms", "1", "0"):
        for extm in ("s13_v0", "1_s13_v0", "0", "1", "s13", "1_s13", "v0", "nv0"):
            z2, w2 = div2_dm1_tweak(q63, D_aall, j12, j13, extm)
            if w2 > 0:
                continue
            Praw = p_raw_from_z2(z2)
            for a8, b9 in [(1,2),(1,3),(2,1),(2,3),(3,1),(3,2)]:
                P = Praw ^ np.where(k63 == 8, a8, np.where(k63 == 9, b9, 0))
                nb6, m6, r6 = check_x63(P, q63, k63, L=6, ub=1)
                nb6_0, m6_0, r6_0 = check_x63(P, q63, k63, L=6, ub=0)
                nb7, m7, r7 = check_x63(P, q63, k63, L=7, ub=1)
                nb7_0, m7_0, r7_0 = check_x63(P, q63, k63, L=7, ub=0)
                if min(nb6, nb6_0) == 0 and min(nb7, nb7_0) == 0:
                    best_tweaks.append((min(r6, r6_0) + min(r7, r7_0), j12, j13, extm, a8, b9,
                                        r6, r6_0, r7, r7_0))
best_tweaks.sort()
print(f"  Found {len(best_tweaks)} ZERO-T (j12, j13, ext, a8, b9) combos passing BOTH L=6 AND L=7 on x=1..63!", flush=True)
for row in best_tweaks[:15]:
    _, j12, j13, extm, a8, b9, r6, r6_0, r7, r7_0 = row
    print(f"    j12={j12:3s} j13={j13:3s} ext={extm:8s} enc=({a8},{b9}) | rL6(ub1/0)={r6:.3f}/{r6_0:.3f} rL7(ub1/0)={r7:.3f}/{r7_0:.3f}", flush=True)

# Third: check 1-bit conditioned SCALE_fwd on baseline D2_dm1 (aall):
# For k=8: xor 1; for k=9: xor (2 ^ bit) (0 extra wire, +2 T total fwd+rev if needed, ALWAYS bijective!)
print("\n--- 1-bit conditioned SCALE_fwd on baseline aall + D2_dm1 ---", flush=True)
z2_b, _ = div2_dm1_tweak(q63, D_aall, "s", "v0", "s13_v0")
Praw_b = p_raw_from_z2(z2_b)
# Print exact x=15 (k=9) and x=30 (k=8) details
for x_bad in (15, 30, 31, 14, 16):
    idx = x_bad - 1
    print(f"  x={x_bad:2d} k={k63[idx]} q={q63[idx]:3d} v={q63[idx]-64:06b} Praw={Praw_b[idx]:8d} (mod4={Praw_b[idx]&3})", flush=True)


print("\n" + "=" * 95)
print("PART 2: FULL-3.13M drop63=True SWEEP OVER ub in {-2,-1,0,+1,+2} FOR L=6 AND L=7")
print("=" * 95, flush=True)

def full_ub_sweep(tag, L, ubs, drop63=True):
    db = np.load(HERE / f"p_{tag}.npy", mmap_mode="r")
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = eval_cubic_unclamped(Zg, "4q_2and")
    p_max = int(p.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
    sl_use = slice(63, N) if drop63 else slice(0, N)
    res_str = []
    for ub in ubs:
        c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - ub)
        fg = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
        u_even = 2 * p + fg[(p >> L) + half_n]
        w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
        for sl in batches():
            qs = q[sl]; ks = k[sl]; us = u_even[sl]
            y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
            y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
        e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
        sol, _ = round_lp_fit([w0[sl_use], w1[sl_use]], [e0[sl_use], e1[sl_use]], ref["tol"][sl_use], BASE_CFG, allow=True, mask=0)
        res_str.append(f"ub={ub:+d}:{sol['margin']/1e6:+.2f}M")
    print(f"  {tag:16s} L={L} drop63={str(drop63):5s} | " + "  ".join(res_str), flush=True)

for tag in ("f5_aall_d2dm1", "f5_a17_d2dm1", "f5_j61_d2dm1", "f5_a14_d2dm1", "f5_aall_f20", "f5_a13_d2base"):
    full_ub_sweep(tag, 6, [-1, 0, +1, +2], drop63=True)
    full_ub_sweep(tag, 7, [-2, -1, 0, +1, +2], drop63=True)


print("\n" + "=" * 95)
print("PART 3: EXACT FULL-3.13M PER-BIN L=8 (B=12) ORACLE MARGIN")
print("=" * 95, flush=True)

def l8_full_oracle(label, path, drop63=False):
    t0 = time.time()
    db = np.load(path, mmap_mode="r")
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    # Compute exact continuous u_ex for ALL N inputs:
    # From main_m: y = 2^28 * (q + u/2^21) -> invsqrt = (2^14 / sqrt(x)) -> u_ex:
    # Even simpler & exact: use ref["ref"]!
    # obs = round(y >> shift), ref = exact 2^52 / sqrt(x) (scaled by 2^28 vs obs!).
    # Wait: compute exact u_ex directly via float64 (accurate to < 1e-9 U-units!):
    xs = np.arange(1, N + 1, dtype=np.float64)
    # y_ex = 2^(28 + k) / sqrt(x)? Let's check using q & main_m formula:
    # Actually: for a fixed P, delta_y / delta_u = d(main_m)/du = 1 (exact!) in U-units?
    # Let's check directly using two evaluations u=2*p and u=2*p+2!
    # Wait: main_m(q, u, 6) is strictly monotonic linear in u (step 1 in u -> ~1/2^k in obs)!
    # Even simpler: run 2 evaluations uA = 2*p + sq_center, uB = uA + 2 to get exact linear slope,
    # compute exact optimal continuous f*(x) for every x, then for each T8 bin take exact midpoint!
    B = 12; half_n = 1 << 11; L = 8
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, 27 - 16, 16, keep_half=True)
    c3_g = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
    f_init = (sq_g + c3_g) & ~1
    uA = np.clip(2 * p + f_init[(p >> L) + half_n], -(1 << 20), (1 << 20) - 4)
    wA = np.empty(N, np.int64); wB = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = uA[sl]
        yA, _ = E.main_m(qs, us, 6); wA[sl] = T.obs_standard(yA, ks)
        yB, _ = E.main_m(qs, us + 16, 6); wB[sl] = T.obs_standard(yB, ks)
    eA = ((wA.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(wA, BASE_CFG["delta"])
    eB = ((wB.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(wB, BASE_CFG["delta"])
    slope = (eB - eA).astype(np.float64) / 16.0  # signed change in e per +1 in u!
    # Desired continuous u*(x) satisfies eA + slope * (u* - uA) = 0 -> u* = uA - eA / slope
    # And feasible u interval is [u* - tol/|slope|, u* + tol/|slope|] -> f*(x) = u*(x) - 2*p
    tol = ref["tol"].astype(np.float64)
    u_star = uA.astype(np.float64) - eA.astype(np.float64) / slope
    rad = tol / np.abs(slope)  # half-width in U-units (with U[0] free, even u gets extra +-0.5 on one side)
    # Specifically, for even u_e, we can choose u_e or u_e+1, so u_e must satisfy:
    # u_e <= u_star + rad  AND  u_e + 1 >= u_star - rad  <=>  u_star - rad - 1 <= u_e <= u_star + rad
    # Equivalently, f_even in [f_lo(x), f_hi(x)] where:
    f_lo = u_star - 2.0 * p - rad - 1.0
    f_hi = u_star - 2.0 * p + rad
    # Per bin T8 = (p >> 8) + 2048:
    sl_use = slice(63, N) if drop63 else slice(0, N)
    T8 = (p[sl_use] >> L) + half_n
    bin_lo = np.full(1 << B, -1e18)
    bin_hi = np.full(1 << B, +1e18)
    np.maximum.at(bin_lo, T8, f_lo[sl_use])
    np.minimum.at(bin_hi, T8, f_hi[sl_use])
    valid = bin_lo > -1e17
    # Best even integer f_even per bin maximizing slack = min(f_even - bin_lo, bin_hi - f_even)
    mid = 0.5 * (bin_lo + bin_hi)
    f_opt = (np.round(mid / 2.0) * 2.0).astype(np.int64)
    f_opt = np.where(valid, f_opt, 0)
    # Clip so 2*p + f_opt stays in [-2^20, 2^20 - 2]
    # Check exact U-margin per bin (bin_hi - bin_lo)
    gap = np.where(valid, bin_hi - bin_lo, 1e9)
    n_infeas_bins = int(np.sum(gap < 0))
    # Now evaluate EXACT round_lp on ALL 3.13M inputs using f_opt!
    u_even = np.clip(2 * p + f_opt[(p >> L) + half_n], -(1 << 20), (1 << 20) - 2)
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    sol, both = round_lp_fit([w0[sl_use], w1[sl_use]], [e0[sl_use], e1[sl_use]], ref["tol"][sl_use], BASE_CFG, allow=True, mask=0)
    best = both.max(0)
    print(f"  L=8 ORACLE {label:18s} drop63={str(drop63):5s} | min_bin_gap={gap.min():+.3f} U (infeas_bins={n_infeas_bins:3d}) | exact_LP_M={sol['margin']:+13,d} (neg={int(np.sum(best<0)):4d}) [{time.time()-t0:.1f}s]", flush=True)

l8_full_oracle("j6_1",       ARCH / "o35_curve/p_j6_1.npy",      drop63=False)
l8_full_oracle("f5_aall",    HERE / "p_f5_aall_d2base.npy",      drop63=False)
l8_full_oracle("f5_aall_f22",HERE / "p_f5_aall_f22.npy",         drop63=False)
l8_full_oracle("f5_aall_dm1",HERE / "p_f5_aall_d2dm1.npy",       drop63=True)
