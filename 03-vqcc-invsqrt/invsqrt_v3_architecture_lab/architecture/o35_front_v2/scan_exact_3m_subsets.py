# SPDX-License-Identifier: Apache-2.0
"""Test ALL 64 subsets of DIV2 j=14..19 (mux vs dm1) + DIV1 early/late dm1 subsets on ALL 3,133,452 inputs!
Finds the EXACT minimum-span & maximum-Toffoli-saving bitmasks across ALL 3,133,452 inputs!
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35_CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35_CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E, full_domain_verify as FD
from short_parity import N
from verify_full_domain_taps import SN0, batches
from screen_winners import div1_ext
from screen_track_ab import p_from_z2


def div2_mask(Q, V_in, mux_mask, use_ext=True):
    """mux_mask: 6-bit int for j=14..19 (bit j-14 = 1 -> mux(sj==1, d_m1, d_m2), 0 -> d_m1)."""
    m = 6; K = 11; rows = 19; F2 = 1
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << 1
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]; sh = K - j
        if sh >= 0:
            T_val = d << (sh + 1); cin = 0; ext = 0
        elif sh == -1:
            T_val = (d >> 1) << 1; cin = sj << 1; ext = 0
        elif sh == -2:
            T_val = (d >> 2) << 1; cin = ((d >> 1) & 1) << 1; ext = 0
        else:
            rsh = -(sh + 1)
            T_val = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            if (mux_mask >> (j - 14)) & 1:
                cin = np.where(sj == 1, d_m1, d_m2)
            else:
                cin = d_m1
            ext = ((s[j - 1] ^ (Q & 1)) if sh == -3 else 0) if use_ext else 0
        V_next = V + ext - (1 - 2 * sj) * (T_val + cin)
        w_bits = max(1, m + 3 + sh + 1)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    return s, V, wraps


def div1_mask(Q, delta, mux_mask, j6_mode="1", j7_mode="s", rows=18):
    """mux_mask: 11-bit int for j=8..18 (bit j-8 = 1 -> adapt(sj==s7, dm2, dm1), 0 -> dm1)."""
    m = 6; F1 = 5
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]; bj = 1 - sj
        sq_pos = 6 - 2 * j; sh_lin = 9 - 2 * j + F1
        if sq_pos >= -F1:
            T_val = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 2 + F1)
            if rsh == -1:
                T_val = B_full << 1; cin = 1 if j6_mode == "1" else sj
            elif rsh == 1:
                T_val = B_full >> 1; cin = sj
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1; d_m2 = (B_full >> (rsh - 2)) & 1
                if (mux_mask >> (j - 8)) & 1:
                    cin = np.where(sj == s[7], d_m2, d_m1)
                else:
                    cin = d_m1
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        w_bits = (22 - m - j) + F1
        U_w = E._wrap(U_next, w_bits)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, U, wraps


def main():
    t0 = time.perf_counter()
    q_all = np.empty(N, np.int64); k_all = np.empty(N, np.int64); dr_all = np.empty(N, np.int64)
    p_ex_all = np.empty(N, np.float64); tol_u_all = np.empty(N, np.float64)
    for sl in batches(N, 524288):
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        q_all[sl] = q; k_all[sl] = k; dr_all[sl] = dr
        c = (2 * q + 1) * 8.0; sqn = np.sqrt(n.astype(np.float64))
        p_ex_all[sl] = (1 << 26) * (c - sqn) / c
        tol_u_all[sl] = 8.0 * c / sqn

    # Precompute D_j61 for ALL 3,133,452 inputs ONCE! (Saves 50% time for DIV2 sweep!)
    D_j61 = np.empty(N, np.int64)
    for sl in batches(N, 524288):
        s1, _, w1 = div1_mask(q_all[sl], dr_all[sl], 0x1FF)  # j=8..16 adapt (exact j6_1)
        assert w1 == 0
        D_j61[sl] = E.div2_dividend_m(s1, 18)
    print(f"Precomputed D_j61 in {time.perf_counter()-t0:.1f}s!\n", flush=True)

    # 1. EXHAUSTIVE ALL 64 DIV2 j=14..19 MUX/DM1 MASKS on ALL 3,133,452 inputs!
    print("=== 1. EXHAUSTIVE ALL 64 DIV2 (j=14..19) MUX/DM1 BITMASKS ON ALL 3,133,452 INPUTS (j6_1 D) ===", flush=True)
    d2_rows = []
    for mask in range(64):
        w2_tot = 0; emin = 1e9; emax = -1e9; rn = 1e9; rp = -1e9
        for sl in batches(N, 524288):
            z2, _, w2 = div2_mask(q_all[sl], D_j61[sl], mask)
            w2_tot += w2
            P = p_from_z2(z2, k_all[sl])
            st = 3 if sl.start == 0 else 0
            e = 2.0 * (P[st:] - p_ex_all[sl][st:])
            tu = tol_u_all[sl][st:]
            emin = min(emin, float(e.min())); emax = max(emax, float(e.max()))
            rn = min(rn, float((e / tu).min())); rp = max(rp, float((e / tu).max()))
        n_mux = mask.bit_count()
        bits_str = "".join("M" if (mask >> i) & 1 else "." for i in range(6))
        d2_rows.append((n_mux, rp - rn, emax - emin, mask, bits_str, w2_tot, emin, emax, rn, rp))

    # Print best masks for each n_mux = 0..6!
    for nm in range(7):
        sub = sorted([r for r in d2_rows if r[0] == nm and r[5] == 0], key=lambda r: r[1])
        print(f"  --- n_mux={nm} (dropping {6-nm} DIV2 muxes!) ---", flush=True)
        for r in sub[:4]:
            _, rsp, sp, msk, bstr, w2, emin, emax, rn, rp = r
            print(f"    mask={msk:2d} [{bstr}] (j14..19) | 2(P-Pex)=[{emin:+6.2f},{emax:+6.2f}] sp={sp:5.2f} | rspan={rsp:5.3f}", flush=True)

    # 2. Key DIV1 j=8..18 prefix/suffix/early-drop masks on ALL 3,133,452 inputs (with D2_base=0x3F)!
    print("\n=== 2. DIV1 (j=8..18) EARLY-DROP & LATE-DROP MASKS ON ALL 3,133,452 INPUTS (D2=0x3F) ===", flush=True)
    d1_tests = []
    # Drop early j=8..k-1, keep k..16 (and also k..18!)
    for k_start in (8, 9, 10, 11, 12, 13, 14):
        for k_end in (16, 17, 18):
            m = sum(1 << (j - 8) for j in range(k_start, k_end + 1))
            d1_tests.append((f"keep_j{k_start}..{k_end}", m))
    # Also drop single rows or prefix j=8..k!
    for k_end in (11, 12, 13, 14, 15):
        m = sum(1 << (j - 8) for j in range(8, k_end + 1))
        d1_tests.append((f"keep_j8..{k_end}", m))
    # Also keep ONLY j=14..18 or 15..18 or 16..18 (Wait: early rows have BIGGER weight, OR smaller?!)
    for lbl, msk in d1_tests:
        w1_tot = w2_tot = 0; emin = 1e9; emax = -1e9; rn = 1e9; rp = -1e9
        for sl in batches(N, 524288):
            s1, _, w1 = div1_mask(q_all[sl], dr_all[sl], msk)
            D = E.div2_dividend_m(s1, 18)
            z2, _, w2 = div2_mask(q_all[sl], D, 0x3F)
            w1_tot += w1; w2_tot += w2
            P = p_from_z2(z2, k_all[sl])
            st = 3 if sl.start == 0 else 0
            e = 2.0 * (P[st:] - p_ex_all[sl][st:])
            tu = tol_u_all[sl][st:]
            emin = min(emin, float(e.min())); emax = max(emax, float(e.max()))
            rn = min(rn, float((e / tu).min())); rp = max(rp, float((e / tu).max()))
        bstr = "".join("M" if (msk >> i) & 1 else "." for i in range(11))
        print(f"  {lbl:14s} [{bstr}] (n={msk.bit_count():2d}) | w={w1_tot:2d},{w2_tot:2d} | [{emin:+6.2f},{emax:+6.2f}] sp={emax-emin:5.2f} | rspan={rp-rn:5.3f}", flush=True)

    print(f"\nDone in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
