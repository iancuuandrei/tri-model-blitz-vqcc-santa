# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Deep Screen:
1. Matched bin-width Coarse-17 (L=5,6), Coarse-18 (L=5,6), and Linear-19 (L=6,7,8).
2. 0-T DIV1_lin & DIV2 centering tweaks (`d_bias` / `cin` sign flips) to eliminate `1/d` drift!
3. Both `pairroute.observable` (U[0]=~[k>=8], END=127.5 T) AND `skip` `r160` relaxed-parity LP!
4. Full 33-rot AND TRUE 32-rot (`w & ~1`) evaluation across ALL 3,133,452 inputs!
"""
from __future__ import annotations

import json
import math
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
for _p in (HERE, SKIP, SKIP / "vendor", PAIRCOST):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import pairroute


def div1_lin_tuned(q, delta, rows, F1, mode="dm1", j_cut_mode="s", d_add=0):
    """Exact DIV1_lin with tunable 0-T centering (`j_cut_mode` in {'s','1ms','0','1'} and/or d_add)."""
    d_bits = 15
    t0 = 6
    d = 2 * q + 1
    p_cut = -(F1 - 1)
    V = ps.wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps = {}

    for j in range(1, rows + 1):
        t = t0 - j
        if t >= p_cut:
            p = t
            cin = 0
            ext = 0
        elif t == p_cut - 1:
            p = p_cut
            if j_cut_mode == "s":
                cin = s[j]
            elif j_cut_mode == "1ms":
                cin = 1 - s[j]
            elif j_cut_mode == "0":
                cin = 0
            elif j_cut_mode == "1":
                cin = 1
            else:
                raise ValueError(j_cut_mode)
            ext = 0
        elif t == p_cut - 2:
            p = p_cut
            cin = (d >> 1) & 1
            ext = 0
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            if mode == "mux":
                cin = np.where(s[j] == 1, dig_d(p - 1), dig_d(p - 2))
            elif mode == "dm1":
                cin = dig_d(p - 1)
            elif mode == "dm1_inv":
                cin = 1 - dig_d(p - 1)
            else:
                raise ValueError(mode)
            ext = (s[j - 1] ^ (q & 1)) if (t == p_cut - 3) else 0

        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = (d_bits + 1 - j) + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w:
            wraps[j] = w
        V = ps.wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)

    W1 = rows + 1
    D = (1 - s[1]) << (W1 - 1)
    for j in range(2, W1 + 1):
        D = D + (s[j] << (W1 - j))
    D = ps.wrap(D, W1)
    if d_add:
        D = D + d_add
    return D, wraps


def div2_lin_tuned(q, D, W1, rows2, F2=1, mode="dm1", j10_mode="s", mux_upto=99, j_cin_flip=()):
    """Exact DIV2 with tunable `j10_mode` ('s' vs '1ms' at t=-1) and `mux_upto` (e.g. 17 or 16)."""
    t0 = W1 - 10
    d = 2 * q + 1
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = {}

    for j in range(1, rows2 + 1):
        t = t0 - j
        if F2 == 0:
            p = t if t >= 0 else 0
        else:
            p = t if t >= 0 else (0 if t >= -2 else -1)
        shift_d = p - t
        T = (d >> shift_d) << (p + F2)

        def dig_d(pos):
            idx = pos - t
            return (d >> idx) & 1 if idx >= 0 else 0

        if t >= 0:
            cin = 0
        elif t == -1:
            cin = z[j] if j10_mode == "s" else (1 - z[j])
        elif F2 == 0:
            cin = np.where(z[j] == 1, dig_d(-1), dig_d(-2)) if (mode == "mux" and j <= mux_upto) else dig_d(-1)
        else:
            if t == -2:
                cin = dig_d(-1)
            elif mode == "mux" and j <= mux_upto:
                cin = np.where(z[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)

        if j in j_cin_flip:
            cin = 1 - cin

        ext = (z[j - 1] ^ (q & 1)) if (F2 == 1 and t == -3) else 0
        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        wbits = (W1 - j) + F2
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w:
            wraps[j] = w
        V = ps.wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)

    W2 = rows2 + 1
    P = -(z[1] << (W2 - 1))
    for j in range(2, W2 + 1):
        P = P + ((1 - z[j]) << (W2 - j))
    return P, wraps


def eval_u(label, q, k, U, P_ref, h_val, C_val, u_id, off, target, tol, check_relaxed=False):
    err_u = U - u_id
    e_min, e_max = float(err_u.min()), float(err_u.max())
    span_u = e_max - e_min
    u_ov = int(np.sum((U < -524288) | (U >= 524288)))
    sf = int(np.sum((U ^ P_ref) < 0))
    rec = dict(
        label=label, spanU=round(span_u, 2), eU=[round(e_min, 2), round(e_max, 2)],
        h=[int(h_val.min()), int(h_val.max())], C=[int(C_val.min()), int(C_val.max())],
        u_ov=u_ov, sf=sf, m33=-1, ch33=999.0, wx33=-1, m32=-1, ch32=999.0, wx32=-1,
        m33_rel=-1, ch33_rel=999.0,
    )
    if u_ov > 0 or span_u > 18.5:
        return rec
    y0, _ = ps.skip_main(q, U)
    if int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26)))):
        return rec
    w0 = pairroute.observable(y0, k)
    m33, ch33, wx33 = ps.solve_lp_exact(w0, off, target, tol, 33)
    rec.update(m33=int(m33), ch33=round(ch33, 4), wx33=int(wx33))
    if m33 > 25_000_000:
        m32, ch32, wx32 = ps.solve_lp_exact(w0, off, target, tol, 32)
        rec.update(m32=int(m32), ch32=round(ch32, 4), wx32=int(wx32))
    if check_relaxed:
        # Check relaxed parity on U[0] (for skip-style r160 taps!)
        y1, _ = ps.skip_main(q, U ^ 1)
        w1 = pairroute.observable(y1, k)
        # 2-round relaxed LP
        e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        med = int(np.median(e0))
        wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
        mr, chr_, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
        rec.update(m33_rel=int(mr), ch33_rel=round(chr_, 4))
    return rec


def make_U_from_P(P, W2, L, enc, u_id, tag_k, k8p, k9, use_cub=True):
    B = W2 - L
    T = P >> L
    T0 = T & 1
    scale_lin = 1 << (20 - W2)
    t_grid = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L) + 0.5
    a = p_mid / float(1 << (W2 + 6))
    nl_u = (2.0**27) * (0.375 * a * a + (0.3125 * a * a * a if use_cub else 0.0))

    if enc == "17A":
        avg_low = 6.0; step = 8.0; hi_lim = 65535
    elif enc == "17Z":
        avg_low = 5.0; step = 8.0; hi_lim = 65535
    elif enc == "18A":
        avg_low = 2.0; step = 4.0; hi_lim = 131071
    elif enc == "18Z":
        avg_low = 1.0; step = 4.0; hi_lim = 131071
    elif enc == "18B":
        # U[0] = T0 (for skip-style r160 taps!), U[1] = 0 (or 1), U[2..19] = P18 + H_add(T)
        avg_low = 0.5; step = 4.0; hi_lim = 131071
    elif enc == "19A":
        # U[0] = T0, U[1..19] = P19 + H_add(T) (skip-style pre-DIV2 CODE=(0,1,2) on D!)
        avg_low = 0.5; step = 2.0; hi_lim = 262143
    elif enc == "19U0":
        # U = 2*(P19 + H_add) + (1 ^ k8p)? Wait: needs T0 -> cannot have both P19 and k8p in 20 bits!
        raise ValueError(enc)
    else:
        raise ValueError(enc)

    s_ix = np.linspace(0, len(P) - 1, 80000, dtype=np.int64)
    diff_s = scale_lin * P[s_ix].astype(np.float64) + nl_u[T[s_ix] + (1 << (B - 1))] + avg_low - u_id[s_ix]
    bias_opt = -0.5 * (float(diff_s.min()) + float(diff_s.max()))
    h_tab = np.rint((nl_u + bias_opt) / step).astype(np.int64)
    h_val = h_tab[T + (1 << (B - 1))]
    ov = int((P + h_val).max()) - hi_lim
    if ov > 0:
        h_tab = h_tab - ov
        h_val = h_tab[T + (1 << (B - 1))]
    H = P + h_val
    C = ((P & ((1 << L) - 1)) + h_val) >> L
    if enc == "17A":
        U = 8 * H + 4 + 2 * (T0 ^ k9) + (1 ^ k8p)
    elif enc == "17Z":
        U = (8 * H + 5) ^ tag_k
    elif enc == "18A":
        U = 4 * H + 2 * (T0 ^ k9) + (1 ^ k8p)
    elif enc == "18Z":
        U = (4 * H + 1) ^ tag_k
    elif enc == "18B":
        U = 4 * H + T0
    elif enc == "19A":
        U = 2 * H + T0
    return U, h_val, C


def main():
    t0 = time.time()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    tag_k = np.array([0, 1, 3], dtype=np.int64)[np.maximum(0, k - 7)]
    k8p = (k >= 8).astype(np.int64)
    k9 = (k == 9).astype(np.int64)
    code_D = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(np.float64)) - 1.0)

    # First check 0-T centering of DIV1_lin!
    print("=== 0. CHECK 0-T DIV1_lin CENTERING (j_cut_mode = s vs 1ms) ===", flush=True)
    for r1, F1, mode, jm in [
        (17, 5, "dm1", "s"), (17, 5, "dm1", "1ms"), (17, 5, "mux", "s"), (17, 5, "mux", "1ms"),
        (17, 6, "dm1", "s"), (17, 6, "dm1", "1ms"),
        (18, 4, "dm1", "s"), (18, 4, "dm1", "1ms"), (18, 4, "mux", "s"), (18, 4, "mux", "1ms"),
        (18, 5, "dm1", "s"), (18, 5, "dm1", "1ms"), (18, 5, "mux", "s"), (18, 5, "mux", "1ms"),
        (18, 6, "dm1", "s"), (18, 6, "dm1", "1ms"),
    ]:
        W1 = r1 + 1
        D, w1 = div1_lin_tuned(q, delta, r1, F1, mode, jm)
        if w1:
            print(f"  WRAP D{W1}_F{F1}_{mode}_{jm}: {w1}")
            continue
        D_ex = -delta * (2.0**(W1 - 7)) / d
        eD = D - D_ex
        eU = eD * ((2.0**(20 - W1)) * 512.0 / d)
        print(f"  D{W1}_F{F1}_{mode:3s}_{jm:3s}: eD=[{eD.min():+.2f},{eD.max():+.2f}] span={eD.max()-eD.min():.2f} | eU=[{eU.min():+.2f},{eU.max():+.2f}] spanU={eU.max()-eU.min():.2f}", flush=True)

    results = []

    print("\n=== 1. COARSE-17 (L=5) & COARSE-18 (L=5,6) WITH MATCHED BIN WIDTH ===", flush=True)
    # Test accurate DIV1 + DIV2 feeding W2=17 (L=5) and W2=18 (L=6, L=5)!
    cands_17_18 = [
        ("D18_F5_mux_1ms", 17, 5, "mux", "1ms"),
        ("D18_F6_dm1_1ms", 17, 6, "dm1", "1ms"),
        ("D19_F5_dm1_1ms", 18, 5, "dm1", "1ms"),
        ("D19_F5_mux_1ms", 18, 5, "mux", "1ms"),
        ("D19_F6_dm1_1ms", 18, 6, "dm1", "1ms"),
        ("D19_F5_mux_s",   18, 5, "mux", "s"),
    ]
    for d1_name, r1, F1, m1, jm in cands_17_18:
        W1 = r1 + 1
        D, w1 = div1_lin_tuned(q, delta, r1, F1, m1, jm)
        if w1:
            continue
        for W2, d2_name, F2, m2, mu, j10m in [
            (17, "D2_17_F1_mux",  1, "mux", 99, "1ms"),
            (17, "D2_17_F1_dm1",  1, "dm1",  0, "1ms"),
            (18, "D2_18_F1_mux",  1, "mux", 99, "1ms"),
            (18, "D2_18_F1_mux_s",1, "mux", 99, "s"),
            (18, "D2_18_F1_dm1",  1, "dm1",  0, "1ms"),
            (18, "D2_18_F1_dm1_s",1, "dm1",  0, "s"),
        ]:
            P, w2 = div2_lin_tuned(q, D, W1, W2 - 1, F2, m2, j10m, mu)
            if w2:
                continue
            specs = [(5, "17A"), (5, "17Z")] if W2 == 17 else [(6, "18A"), (6, "18Z"), (5, "18A"), (6, "18B")]
            for L, enc in specs:
                U, hv, cv = make_U_from_P(P, W2, L, enc, u_id, tag_k, k8p, k9, use_cub=True)
                rec = eval_u(f"{d1_name}+{d2_name}_L{L}_{enc}", q, k, U, P, hv, cv, u_id, off, target, tol, check_relaxed=(enc == "18B"))
                results.append(rec)
                if rec["m33"] > 0 or rec["spanU"] <= 18.0:
                    st = "WIN!" if rec["m33"] > 0 else "FAIL"
                    print(
                        f"  {st} {rec['label']:40s} | spanU={rec['spanU']:5.2f} {rec['eU']} h={rec['h']} C={rec['C']} | "
                        f"M33={rec['m33']/1e6:+6.2f}M({rec['ch33']:6.2f}T) M32={rec['m32']/1e6:+6.2f}M({rec['ch32']:6.2f}T) "
                        f"REL={rec['m33_rel']/1e6:+6.2f}M",
                        flush=True,
                    )

    print("\n=== 2. LINEAR-19 (W1=19, W2=19, L=7) WITH 0-T CENTERING + PRE-DIV2 CODE=(0,1,2) ===", flush=True)
    cands_19 = [
        ("D19_F4_mux_1ms", 18, 4, "mux", "1ms"),
        ("D19_F4_dm1_1ms", 18, 4, "dm1", "1ms"),
        ("D19_F5_dm1_s",   18, 5, "dm1", "s"),
        ("D19_F5_dm1_1ms", 18, 5, "dm1", "1ms"),
        ("D19_F5_mux_s",   18, 5, "mux", "s"),
        ("D19_F5_mux_1ms", 18, 5, "mux", "1ms"),
        ("D19_F6_dm1_1ms", 18, 6, "dm1", "1ms"),
    ]
    for d1_name, r1, F1, m1, jm in cands_19:
        D_raw, w1 = div1_lin_tuned(q, delta, r1, F1, m1, jm)
        if w1:
            continue
        D_coded = D_raw ^ code_D  # Exact skip-style pre-DIV2 CODE=(0,1,2)!
        for d2_name, F2, m2, mu, j10m in [
            ("D2_19_dm1_s",    1, "dm1",  0, "s"),
            ("D2_19_dm1_1ms",  1, "dm1",  0, "1ms"),
            ("D2_19_mux17_s",  1, "mux", 17, "s"),
            ("D2_19_mux17_1ms",1, "mux", 17, "1ms"),
            ("D2_19_mux18_s",  1, "mux", 18, "s"),
            ("D2_19_mux18_1ms",1, "mux", 18, "1ms"),
        ]:
            P, w2 = div2_lin_tuned(q, D_coded, 19, 18, F2, m2, j10m, mu)
            if w2:
                continue
            for L in (7, 8):
                U, hv, cv = make_U_from_P(P, 19, L, "19A", u_id, tag_k, k8p, k9, use_cub=True)
                rec = eval_u(f"{d1_name}+{d2_name}_L{L}_19A", q, k, U, P, hv, cv, u_id, off, target, tol, check_relaxed=True)
                results.append(rec)
                if rec["m33"] > 0 or rec["m33_rel"] > 0 or rec["spanU"] <= 16.5:
                    st = "WIN!" if (rec["m33"] > 0 or rec["m33_rel"] > 0) else "FAIL"
                    print(
                        f"  {st} {rec['label']:42s} | spanU={rec['spanU']:5.2f} {rec['eU']} h={rec['h']} C={rec['C']} | "
                        f"M33={rec['m33']/1e6:+6.2f}M({rec['ch33']:6.2f}T) REL={rec['m33_rel']/1e6:+6.2f}M({rec['ch33_rel']:6.2f}T) "
                        f"M32={rec['m32']/1e6:+6.2f}M({rec['ch32']:6.2f}T)",
                        flush=True,
                    )

    (HERE / "phase1_deep_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
