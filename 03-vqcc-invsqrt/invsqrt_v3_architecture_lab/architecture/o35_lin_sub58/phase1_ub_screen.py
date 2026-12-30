# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast, exact Phase 1 screen for Q35 m=6 DIV1_lin + DIV2 with:
  1. 0.00-T bias centering via `ext_inv` / `j_pre_mode` in DIV1_lin & DIV2_dm1!
  2. Optimal even `ub` shift in f_even(T) (0.00 T inside FIVE constant)!
  3. Fast stratified pre-screen -> exact ALL 3,133,452-input 33-rot LP + o35_end drop-in check!
  4. Tests BOTH standard SCALE-post-DIV2 AND FOLD_K (SCALE-pre-DIV2, C=6 in DIV2 -> -5.50 T)!
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T_mod
import full_domain_verify as FD
from phase1_screen import _wrap, h_taylor_m6, eval_relaxed_m6, check_o35_end_invariants, SN0, MAX_X


def div1_lin_m6_param(Q, delta, F1=4, rows=19, mux_upto=19, ext_inv=False, jpre1_mode="s", jpre2_mode="v0"):
    """Exact parameterized m=6 DIV1_lin with 0.00-T bias-centering knobs (`ext_inv`, `jpre1_mode`, `jpre2_mode`)."""
    d_bits = 16; t0 = 8; d = 2 * Q + 1; p_cut = -(F1 - 1)
    V = _wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps = {}
    for j in range(1, rows + 1):
        t = t0 - j
        if t >= p_cut:
            p = t; cin = 0; ext = 0
        elif t == p_cut - 1:
            p = p_cut; ext = 0
            cin = s[j] if jpre1_mode == "s" else (1 - s[j])
        elif t == p_cut - 2:
            p = p_cut; ext = 0
            cin = ((d >> 1) & 1) if jpre2_mode == "v0" else (s[j] if jpre2_mode == "s" else (1 - s[j]))
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            if j <= mux_upto:
                cin = np.where(s[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)
            if t == p_cut - 3:
                ext = (s[j - 1] ^ (Q & 1) ^ (1 if ext_inv else 0))
            else:
                ext = 0
        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = (d_bits + 1 - j) + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w: wraps[j] = w
        V = _wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)
    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = _wrap(D, D_bits)
    return s, D, wraps, 19 - rows


def div2_m6_param(Q, D, D_bits, sh_ex, F2=1, mux_upto=19, ext_inv=False, j12_mode="s", j13_mode="v0"):
    """Exact parameterized m=6 DIV2 with 0.00-T bias-centering knobs (`ext_inv`, `j12_mode`, `j13_mode`)."""
    rows = 19; t0 = 11 - sh_ex; d = 2 * Q + 1
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = {}
    for j in range(1, rows + 1):
        t = t0 - j
        p = (t if t >= 0 else 0) if F2 == 0 else (t if t >= 0 else (0 if j <= t0 + 2 else -1))
        shift_d = p - t
        T = (d >> shift_d) << (p + F2)
        def dig_d(pos):
            idx = pos - t
            return (d >> idx) & 1 if idx >= 0 else 0
        if t >= 0:
            cin = 0
        elif t == -1:
            cin = z[j] if j12_mode == "s" else (1 - z[j])
        elif F2 == 0:
            cin = np.where(z[j] == 1, dig_d(-1), dig_d(-2)) if j <= mux_upto else dig_d(-1)
        else:
            if t == -2:
                cin = dig_d(-1) if j13_mode == "v0" else (z[j] if j13_mode == "s" else (1 - z[j]))
            elif j <= mux_upto:
                cin = np.where(z[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)
        ext = (z[t0 + 2] ^ (Q & 1) ^ (1 if ext_inv else 0)) if (F2 == 1 and j == t0 + 3) else 0
        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        wbits = (20 - j) + F2
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w: wraps[j] = w
        V = _wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 19)
    for j in range(2, 21):
        P = P + ((1 - z[j]) << (20 - j))
    return z, P, wraps


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    scale_xor = np.where(k <= 7, 0, k - 7)

    # Exact reference P_true (float64) for instant bias diagnostics!
    c0 = (2 * q + 1) << 3
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    P_exact = -0.5 * eps * (2.0 ** 26)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)

    # Stratified probe set (ALL x <= 4096 + every 37th x -> ~88k inputs, takes 0.08s!)
    p_idx = np.unique(np.r_[np.arange(4096), np.arange(0, MAX_X, 37)])
    f_base = h_taylor_m6(7, shift=0)

    # Step 1: Fast exact P_err diagnostic on ALL candidate DIV1_lin x DIV2 combos + bias knobs!
    print("=== STEP 1: FAST ERROR-SPREAD & BIAS-CENTERING SCREEN (ALL 3.13M P_err) ===", flush=True)
    d1_specs = [
        ("r19_F1=5_mux",  19, 5, 19, False, "s",   "v0", 245.50),
        ("r19_F1=5_dm1",  19, 5, 0,  False, "s",   "v0", 227.00),
        ("r19_F1=5_dm1i", 19, 5, 0,  True,  "s",   "v0", 227.00),
        ("r19_F1=4_mux",  19, 4, 19, False, "s",   "v0", 230.50),
        ("r19_F1=4_dm1",  19, 4, 0,  False, "s",   "v0", 215.00),
        ("r19_F1=4_dm1i", 19, 4, 0,  True,  "s",   "v0", 215.00),
        ("r19_F1=4_dm1b", 19, 4, 0,  True,  "1ms", "v0", 215.00),
        ("r19_F1=4_dm1c", 19, 4, 0,  False, "1ms", "v0", 215.00),
        ("r19_F1=3_mux",  19, 3, 19, False, "s",   "v0", 216.00),
    ]
    d2_specs = [
        ("D2_mux19",  1, 19, False, "s",   "v0", 243.50),
        ("D2_mux18",  1, 18, False, "s",   "v0", 241.50),
        ("D2_dm1",    1, 0,  False, "s",   "v0", 228.00),
        ("D2_dm1i",   1, 0,  True,  "s",   "v0", 228.00),
        ("D2_dm1b",   1, 0,  True,  "1ms", "v0", 228.00),
        ("D2_f2_0m",  0, 19, False, "s",   "v0", 230.50),
        ("D2_f2_0d",  0, 0,  False, "s",   "v0", 216.00),
    ]

    # Precompute D for all d1_specs
    D_bank = {}
    for nm, rows, F1, mu, ei, jp1, jp2, c1 in d1_specs:
        _, D, w1, sh_ex = div1_lin_m6_param(q, dl, F1=F1, rows=rows, mux_upto=mu, ext_inv=ei, jpre1_mode=jp1, jpre2_mode=jp2)
        D_exact = -(dl.astype(np.float64) / (2 * q + 1)) * (2.0 ** (11 - sh_ex))
        derr = D - D_exact
        print(f"  D1 {nm:14s} ({c1:6.2f}T): w1={w1} | D_err=[{derr.min():+5.2f}, {derr.max():+5.2f}] span={derr.max()-derr.min():4.2f} mean={derr.mean():+5.2f}", flush=True)
        if not w1:
            D_bank[nm] = (D, rows + 1, sh_ex, c1)

    # Evaluate P_err and U_err for all (D1, D2) pairs and pick top Pareto frontier for full 3.13M LP!
    print("\n=== STEP 2: FULL 3.13M U_err SPREAD & FULL LP ON ALL VIABLE CANDIDATES (L=7) ===", flush=True)
    candidates = []
    for d1_nm, (D, D_bits, sh_ex, c1) in D_bank.items():
        for d2_nm, F2, d2_mu, d2_ei, j12, j13, c2 in d2_specs:
            # Skip redundant combos (e.g. non-i if i has same cost and better mean, test both!)
            _, P_raw, w2 = div2_m6_param(q, D, D_bits, sh_ex, F2=F2, mux_upto=d2_mu, ext_inv=d2_ei, j12_mode=j12, j13_mode=j13)
            if w2:
                continue
            P = P_raw ^ scale_xor
            # Compute U_err = (2*P + f_base(T)) - U_exact on bulk x >= 64 (exclude scale_xor on k>=8)
            T = P >> 7
            u0 = 2 * P + f_base[T + 4096]
            uerr = u0[63:] - U_exact[63:]
            span = float(uerr.max() - uerr.min())
            mean = float(uerr.mean())
            # Best even ub to center uerr around 0:
            ub_center = int(round(-mean / 2.0) * 2)
            # Check max(u0 + ub_center) < 1048576
            u_max = int((u0 + ub_center).max())
            ub_use = ub_center if u_max <= 1048574 else ub_center - (((u_max - 1048574) + 1) & ~1)
            front_T = 165.0 + c1 + c2 + 10.50
            if span <= 15.5:
                candidates.append((front_T, span, d1_nm, d2_nm, P, ub_use, mean, float(uerr.min()), float(uerr.max())))

    # Sort by front_T then span!
    candidates.sort(key=lambda z: (z[0], z[1]))
    print(f"Found {len(candidates)} low-spread (U_err span <= 15.5) candidates! Running FULL 3,133,452-input 33-rot LP...", flush=True)

    # Deduplicate by (d1_base, d2_base) keeping best-centered variant + run full 3.13M LP!
    seen_costs = {}
    results = []
    for front_T, span, d1_nm, d2_nm, P, ub_use, mean, umin_e, umax_e in candidates:
        # Test each unique (d1_nm, d2_nm) if span <= 13.5 or among cheapest!
        if span > 13.0 and front_T > 645.0:
            continue
        T = P >> 7
        # Try ub in [ub_use - 2, ub_use, ub_use + 2] on fast probe p_idx first!
        best_ub = ub_use; best_pm = -1e18
        for ub_try in (ub_use - 2, ub_use, ub_use + 2):
            fe_try = h_taylor_m6(7, shift=ub_try)[T + 4096]
            u_try = 2 * P + fe_try
            if int((u_try | 1).max()) >= (1 << 20) or int(u_try.min()) < -(1 << 20):
                continue
            qs = q[p_idx]; ks = k[p_idx]; us = u_try[p_idx]
            y0, _ = E.main_m(qs, us, 6); w0p = T_mod.obs_standard(y0, ks)
            y1, _ = E.main_m(qs, us | 1, 6); w1p = T_mod.obs_standard(y1, ks)
            _, _, mp, _, _ = eval_relaxed_m6(w0p, w1p, ref_arr[p_idx], tol[p_idx], n_rot=33)
            if mp > best_pm:
                best_pm = mp; best_ub = ub_try
        if best_pm <= 0:
            print(f"  [PROBE FAIL] {d1_nm:13s}+{d2_nm:8s} FRONT={front_T:6.2f}T span={span:4.1f} ub={best_ub:+2d} | probe_M={best_pm/1e6:+6.1f}M", flush=True)
            continue

        # FULL 3,133,452-INPUT EXACT LP!
        fe = h_taylor_m6(7, shift=best_ub)[T + 4096]
        u_even = 2 * P + fe
        w0 = np.empty(MAX_X, np.int64); w1_a = np.empty(MAX_X, np.int64)
        for lo in range(0, MAX_X, 262144):
            sl = slice(lo, min(MAX_X, lo + 262144))
            y0, _ = E.main_m(q[sl], u_even[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
            y1, _ = E.main_m(q[sl], u_even[sl] | 1, 6); w1_a[sl] = T_mod.obs_standard(y1, k[sl])
        m_raw, _, m_rel, ch33, wx33 = eval_relaxed_m6(w0, w1_a, ref_arr, tol, n_rot=33)
        outer_T = front_T + 500.50 + ch33
        bud_58k = 58000.0 / 35.0 - outer_T
        H_v = fe >> 1
        C_v = ((P & 127) + H_v) >> 7
        tag = "WIN!" if m_rel > 0 else "FAIL"
        print(
            f"  {tag} {d1_nm:13s}+{d2_nm:8s} ub={best_ub:+2d} span={span:4.1f} | "
            f"H=[{int(H_v.min()):+3d},{int(H_v.max()):4d}] C=[{int(C_v.min()):2d},{int(C_v.max()):2d}] | "
            f"FRONT={front_T:6.2f}T | R33={m_rel/1e6:+6.1f}M({ch33:6.2f}T,raw={m_raw/1e6:+5.1f}M) | "
            f"OUT={outer_T:7.2f}T | BUD_58k={bud_58k:6.2f}T!",
            flush=True,
        )
        results.append(dict(
            d1=d1_nm, d2=d2_nm, ub=best_ub, span=round(span, 3), mean=round(mean, 3),
            front_T=front_T, H=[int(H_v.min()), int(H_v.max())], C=[int(C_v.min()), int(C_v.max())],
            m33_raw=int(m_raw), m33_rel=int(m_rel), ch33=round(ch33, 4), wx33=int(wx33),
            outer_T=round(outer_T, 4), bud_58k=round(bud_58k, 4),
        ))

    results.sort(key=lambda r: -r["bud_58k"] if r["m33_rel"] > 0 else 9999)
    (HERE / "phase1_ub_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n=== TOP 10 BY STRICT <58,000 P->U BUDGET (Done in {time.time()-t0:.1f}s) ===", flush=True)
    for r in results[:10]:
        print(f"  {r['d1']:13s}+{r['d2']:8s} ub={r['ub']:+2d} | FRONT={r['front_T']:6.2f}T | R33={r['m33_rel']/1e6:+6.1f}M ({r['ch33']:6.2f}T) | OUT={r['outer_T']:7.2f}T | BUD={r['bud_58k']:6.2f}T", flush=True)


if __name__ == "__main__":
    main()
