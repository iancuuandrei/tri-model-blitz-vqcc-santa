# SPDX-License-Identifier: Apache-2.0
"""Phase 1B: Screen Split-Square (exact & truncated-slope & arithmetic 3*A^2) across ALL 3.13M inputs
AND benchmark exact Tape(36) Toffoli costs for FIVE + LIFT + RECOVER!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
PAIRCOST = ARCH / "paircost"
DIRECT = ARCH / "direct"
for _p in (HERE, SKIP, SKIP / "vendor", PAIRCOST, DIRECT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import phase1_curve_screen as pcs
import pairroute


def build_split_curve(a_bits, b_bits, slope_bits, drop_b_low=0, frac_bits=1, cap_top=0, cubic_bits=4):
    """Build hardware-realizable Split-Square h_P(T) on 12-bit signed T in [-2048, +2047].
    T_abs = ~T if T < 0 else T (11 bits: A = top a_bits, B = next b_bits, drop_b_low LSBs dropped).
    h_P(T) = F0(A, s) + sum_{pairs r of B} (1 - 2*hi_r) * f_r(A_top_r, hi_r ^ lo_r)
    where:
      - F0(A, s) = q0(A) + c0(A_top_c, s) (with optional cap_top at A=max, s=0)
      - pair r uses ONLY top slope_bits[r] bits of A!
      - frac_bits = 1 means F0 and pair terms are evaluated at 0.5-P resolution then >> 1
        (or frac_bits = 0 means pure integer P-unit addends -> ZERO extra fractional bit!).
    """
    assert a_bits + b_bits + drop_b_low == 11
    t = np.arange(-2048, 2048, dtype=np.int64)
    s = (t < 0).astype(np.int64)  # 1 if negative, 0 if >= 0
    tabs = np.where(t < 0, ~t, t)  # 0..2047 (11 bits)
    A = tabs >> (11 - a_bits)  # 0 .. (1<<a_bits)-1
    B_all = (tabs >> drop_b_low) & ((1 << b_bits) - 1)

    # Exact midpoint value of T_abs for fixed A: A * 2^(11-a) + 2^(10-a) - 0.5 -> in a = (t+0.5)*128 / 2^25
    # Note: for t >= 0, t + 0.5 = tabs + 0.5; for t < 0, t + 0.5 = -(tabs + 0.5)!
    # So |p_mid| = (tabs + 0.5) / 2^18;  p_mid = (1 - 2*s) * (tabs + 0.5) / 2^18
    # Exact h_P = (3/4) * p_mid^2 * 2^25 + (5/8) * p_mid^3 * 2^25  (wait: check exact factor!)
    # Recall: u_ideal = 2^27 * (4*d/sqrt(n) - 1), and p_mid = (t+0.5)*128 / 2^25 = (t+0.5) / 2^18!
    # Wait: in phase1_curve_screen: a = p_mid / 2^25 where p_mid = (t+0.5)*128 + 0.5 -> |a| <= 2^-7
    # Wait: (3/2)*a^2 * 2^27 in U-units -> in P-units (/2): (3/2)*a^2 * 2^26 = 0.75 * a^2 * 2^27?
    # Let's match exact formula from phase1_deep:
    #   u_id = 2^27 * (1 + 2*x_lin + 3/2 * x_lin^2 + 5/4 * x_lin^3 + ...) - 2^27
    #   Since P = 2^25 * (2*x_lin) / 2? Let's check exact coeff at tabs = 2047:
    #   a = (2047.5 * 128) / 2^25 = 2047.5 / 2^18 = 0.00781059... (~ 2^-7)
    #   2^26 * 0.375 * (2^-7)^2 = 2^26 * 3/8 * 2^-14 = 3 * 2^9 = 1536! YES!!
    #   2^26 * 0.3125 * (2^-7)^3 = 2^26 * 5/16 * 2^-21 = 5 * 2^1 = 10! YES!!
    sc = 1 << frac_bits

    # Center of A bin in tabs units:
    stepA = 1 << (11 - a_bits)
    tabs_A = A.astype(float) * stepA + 0.5 * stepA
    a_A = tabs_A / float(1 << 18)
    q0_f = (2.0**26) * 0.375 * a_A * a_A
    # Cubic uses only top (cubic_bits - 1) bits of A plus sign s!
    c_shift = max(0, a_bits - (cubic_bits - 1))
    A_c = (A >> c_shift).astype(float) * (1 << c_shift) + 0.5 * (1 << c_shift)
    a_c = (1.0 - 2.0 * s) * (A_c * stepA) / float(1 << 18)
    c0_f = (2.0**26) * 0.3125 * a_c * a_c * a_c

    # Separate q0(A) and c0(A_c, s) (both scaled by sc), OR combined F0(A, s):
    q0 = np.rint(q0_f * sc).astype(np.int64)
    c0 = np.rint(c0_f * sc).astype(np.int64)
    F0 = q0 + c0
    if cap_top:
        top_mask = (s == 0) & (A == (1 << a_bits) - 1)
        F0[top_mask] -= cap_top * sc

    # Build paired signed-digit terms for B (pairs from MSB down; if odd b_bits, lowest is 1 signed bit!)
    # Offset of tabs from bin center tabs_A:
    #   tabs + 0.5 - tabs_A = (B_all * 2^drop + 0.5*2^drop) - 0.5*stepA
    #   = sum_{k=0}^{b_bits-1} (2*B_all[k] - 1) * 2^(drop + k - 1)
    # Wait: derivative d(h_P)/d(tabs) = 2^26 * 0.75 * a_A / 2^18 = 2^8 * 0.75 * a_A = 192 * a_A!
    # At tabs_A = 2048 (a_A = 2^-7): derivative = 192 / 128 = 1.5 P-units per tabs!
    total = F0.copy()
    pair_info = []
    pos = b_bits
    r_idx = 0
    while pos > 0:
        sb = slope_bits[r_idx] if r_idx < len(slope_bits) else a_bits
        sh_a = max(0, a_bits - sb)
        A_sl = (A >> sh_a).astype(float) * (1 << sh_a) + 0.5 * (1 << sh_a)
        deriv = 192.0 * (A_sl * stepA / float(1 << 18))  # P-units per tabs
        if pos >= 2:
            hi = (B_all >> (pos - 1)) & 1
            lo = (B_all >> (pos - 2)) & 1
            d_bit = hi ^ lo
            # Value of (2*hi-1)*2^(drop+pos-2) + (2*lo-1)*2^(drop+pos-3)
            # = (2*hi - 1) * (3 - 2*d_bit) * 2^(drop + pos - 3)
            mag_tabs = (3 - 2 * d_bit) * (2.0 ** (drop_b_low + pos - 3))
            mag_sc = np.rint(deriv * mag_tabs * sc).astype(np.int64)
            signed = np.where(hi == 1, mag_sc, -mag_sc)
            total += signed
            pair_info.append((sb + 1, int(mag_sc.max())))
            pos -= 2
        else:
            b0 = B_all & 1
            mag_tabs = 0.5 * (1 << drop_b_low)
            mag_sc = np.rint(deriv * mag_tabs * sc).astype(np.int64)
            signed = np.where(b0 == 1, mag_sc, -mag_sc)
            total += signed
            pair_info.append((sb, int(mag_sc.max())))
            pos -= 1
        r_idx += 1

    # Round back from frac_bits to integer P-units:
    h_p = (total + (sc >> 1)) >> frac_bits if frac_bits > 0 else total
    return t, h_p, dict(q0_max=int(q0.max()), c0_rng=[int(c0.min()), int(c0.max())], pairs=pair_info)


def eval_curve(name, h_p, fronts_data, target, tol, off, k, q, code_k, u_id):
    out = []
    for fn, (P, fcost) in fronts_data.items():
        T = P >> 7
        T0 = T & 1
        # Check overflow at max P + h_p
        ov = int((P + h_p[T + 2048]).max()) - 262143
        # Try small integer shifts (0, -1, -2, +1) that don't overflow!
        best = None
        for sh in range(-3, 3):
            hp2 = h_p + sh
            H = P + hp2[T + 2048]
            if int(H.max()) > 262143 or int(H.min()) < -262144:
                continue
            sf = int(np.sum((H ^ P) < 0))
            if sf > 0:
                continue
            eU = (2 * H + T0) - u_id
            sp = float(eU.max() - eU.min())
            cen = float(max(abs(eU.min()), abs(eU.max())))
            if best is None or cen < best[0]:
                best = (cen, sp, sh, hp2, H)
        if best is None:
            print(f"  [{fn}] {name:30s}: NO VALID SHIFT (ov={ov})", flush=True)
            continue
        cen, sp, sh, hp2, H = best
        if sp > 16.5:
            print(f"  [{fn}] {name:30s}: SKIP sh={sh:+d} span={sp:5.2f}", flush=True)
            continue
        U = (2 * H + T0) ^ code_k
        y0, _ = ps.skip_main(q, U)
        if int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26)))):
            continue
        w0 = pairroute.observable(y0, k)
        m33, ch33, _ = ps.solve_lp_exact(w0, off, target, tol, 33)
        y1, _ = ps.skip_main(q, U ^ 1)
        w1 = pairroute.observable(y1, k)
        e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        med = int(np.median(e0))
        wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
        mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
        m32, ch32 = (-1, 999.0)
        if mr33 > 90_000_000:
            m32, ch32, _ = ps.solve_lp_exact(wb, off, target, tol, 32)
        props = pcs.check_lift_recover_props(hp2, L=7) if (m33 > 0 or mr33 > 0) else {}
        tag = "WIN!" if (m33 > 0 or mr33 > 0) else "FAIL"
        print(
            f"  [{fn:18s}] {tag} {name:28s} sh={sh:+d} sp={sp:5.2f} | "
            f"33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T) R32={m32/1e6:+5.1f}M | {props}",
            flush=True,
        )
        out.append(dict(
            front=fn, fcost=fcost, name=name, sh=sh, span=round(sp, 3),
            m33=int(m33), ch33=round(ch33, 4), mr33=int(mr33), chr33=round(chr33, 4),
            m32=int(m32), ch32=round(ch32, 4), props=props,
        ))
    return out


def main():
    t0 = time.time()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)

    fronts = [
        ("F5_dm1+D2_m18", 5, "dm1", 18, 482.5),
        ("F6_dm1+D2_m15", 6, "dm1", 15, 488.0),
        ("F6_dm1+D2_m16", 6, "dm1", 16, 490.0),
        ("F5_mux+D2_m17", 5, "mux", 17, 502.0),
    ]
    fronts_data = {}
    for fn, F1, m1, mu2, fcost in fronts:
        D, w1 = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        assert not w1
        P, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        assert not w2
        fronts_data[fn] = (P, fcost)

    configs = [
        # (label, a_bits, b_bits, slope_bits, drop_b_low, frac_bits, cap_top, cubic_bits)
        # Pure integer (frac=0) vs half-bit (frac=1), with SMALL slope_bits!
        ("A5_B6_s543_fr0",     5, 6, [5, 4, 3], 0, 0, 0, 4),
        ("A5_B6_s543_fr1",     5, 6, [5, 4, 3], 0, 1, 0, 4),
        ("A5_B6_s432_fr0",     5, 6, [4, 3, 2], 0, 0, 0, 4),
        ("A5_B5d1_s542_fr0",   5, 5, [5, 4, 2], 1, 0, 0, 4),
        ("A5_B5d1_s542_fr1",   5, 5, [5, 4, 2], 1, 1, 0, 4),
        ("A5_B4d2_s53_fr0",    5, 4, [5, 3],    2, 0, 0, 4),
        ("A6_B5_s542_fr0",     6, 5, [5, 4, 2], 0, 0, 0, 4),
        ("A6_B5_s432_fr0",     6, 5, [4, 3, 2], 0, 0, 0, 4),
        ("A6_B5_s432_fr1",     6, 5, [4, 3, 2], 0, 1, 0, 4),
        ("A6_B4d1_s53_fr0",    6, 4, [5, 3],    1, 0, 0, 4),
        ("A6_B4d1_s43_fr0",    6, 4, [4, 3],    1, 0, 0, 4),
        ("A6_B4d1_s43_fr1",    6, 4, [4, 3],    1, 1, 0, 4),
        ("A7_B4_s43_fr0",      7, 4, [4, 3],    0, 0, 0, 4),
        ("A7_B4_s42_fr0",      7, 4, [4, 2],    0, 0, 0, 4),
        ("A7_B4_s43_fr1",      7, 4, [4, 3],    0, 1, 0, 4),
        ("A7_B4_s42_fr1",      7, 4, [4, 2],    0, 1, 0, 4),
        ("A7_B4_s32_fr0",      7, 4, [3, 2],    0, 0, 0, 4),
        ("A7_B4_s32_fr1",      7, 4, [3, 2],    0, 1, 0, 4),
        ("A7_B3d1_s42_fr0",    7, 3, [4, 2],    1, 0, 0, 4),
        ("A7_B2d2_s4_fr0",     7, 2, [4],       2, 0, 0, 4),
        ("A7_B2d2_s4_fr1",     7, 2, [4],       2, 1, 0, 4),
    ]

    all_res = []
    for label, ab, bb, sb, db, fr, cap, cb in configs:
        _, hp, info = build_split_curve(ab, bb, sb, db, fr, cap, cb)
        print(f"\n--- {label} (info={info}) ---", flush=True)
        res = eval_curve(label, hp, fronts_data, target, tol, off, k, q, code_k, u_id)
        all_res.extend(res)

    (HERE / "screen_split_results.json").write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
