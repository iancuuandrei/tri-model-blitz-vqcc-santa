# SPDX-License-Identifier: Apache-2.0
"""Complete Pareto-frontier 3,133,452-input Phase 1 screen for Q35 m=6 DIV1_lin + DIV2.
Includes 0.00-T jpre1/j12 `1ms` bias-centering (ZERO wraps!) and FOLD_K (SCALE before DIV2 -> -5.50 T!)."""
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
from phase1_screen import h_taylor_m6, eval_relaxed_m6, check_o35_end_invariants, SN0, MAX_X
from phase1_ub_screen import div1_lin_m6_param, div2_m6_param


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    scale_xor = np.where(k <= 7, 0, k - 7)

    c0 = (2 * q + 1) << 3
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)
    p_idx = np.unique(np.r_[np.arange(4096), np.arange(0, MAX_X, 37)])
    f_base = h_taylor_m6(7, shift=0)

    d1_specs = [
        ("F1=5_mux_s",   19, 5, 19, "s",   "v0", 245.50),
        ("F1=5_mux_1ms", 19, 5, 19, "1ms", "v0", 245.50),
        ("F1=5_dm1_s",   19, 5, 0,  "s",   "v0", 227.00),
        ("F1=5_dm1_1ms", 19, 5, 0,  "1ms", "v0", 227.00),
        ("F1=4_mux_s",   19, 4, 19, "s",   "v0", 230.50),
        ("F1=4_mux_1ms", 19, 4, 19, "1ms", "v0", 230.50),
        ("F1=4_dm1_s",   19, 4, 0,  "s",   "v0", 215.00),
        ("F1=4_dm1_1ms", 19, 4, 0,  "1ms", "v0", 215.00),
    ]
    d2_specs = [
        ("D2_mux19_s",   1, 19, "s",   "v0", 243.50),
        ("D2_mux18_s",   1, 18, "s",   "v0", 241.50),
        ("D2_dm1_s",     1, 0,  "s",   "v0", 228.00),
        ("D2_dm1_1ms",   1, 0,  "1ms", "v0", 228.00),
        ("D2_f2_0m_s",   0, 19, "s",   "v0", 230.50),
        ("D2_f2_0m_1ms", 0, 19, "1ms", "v0", 230.50),
        ("D2_f2_0d_s",   0, 0,  "s",   "v0", 216.00),
        ("D2_f2_0d_1ms", 0, 0,  "1ms", "v0", 216.00),
    ]

    print("=== STEP 1: D1 ACCURACY & WRAPS ===", flush=True)
    D_bank = {}
    D_exact = -(dl.astype(np.float64) / (2 * q + 1)) * (2.0 ** 11)
    for nm, rows, F1, mu, jp1, jp2, c1 in d1_specs:
        _, D, w1, sh_ex = div1_lin_m6_param(q, dl, F1=F1, rows=rows, mux_upto=mu, ext_inv=False, jpre1_mode=jp1, jpre2_mode=jp2)
        derr = D - D_exact
        print(f"  {nm:13s} ({c1:6.2f}T): w1={w1} | D_err=[{derr.min():+5.2f}, {derr.max():+5.2f}] span={derr.max()-derr.min():4.2f} mean={derr.mean():+5.2f}", flush=True)
        if not w1:
            D_bank[nm] = (D, c1)

    print("\n=== STEP 2: FAST PROBE SCREEN ON ALL (D1, D2) PAIRS ===", flush=True)
    passed_probe = []
    for d1_nm, (D, c1) in D_bank.items():
        for d2_nm, F2, d2_mu, j12, j13, c2 in d2_specs:
            _, P_raw, w2 = div2_m6_param(q, D, 20, 0, F2=F2, mux_upto=d2_mu, ext_inv=False, j12_mode=j12, j13_mode=j13)
            if w2:
                continue
            P = P_raw ^ scale_xor
            T = P >> 7
            u0 = 2 * P + f_base[T + 4096]
            uerr = u0[63:] - U_exact[63:]
            span = float(uerr.max() - uerr.min())
            mean = float(uerr.mean())
            ub_c = int(round(-mean / 2.0) * 2)
            # Probe ub in range [ub_c - 4, ub_c + 4] step 2
            best_ub = None; best_pm = -1e18
            for ub_try in range(ub_c - 4, ub_c + 5, 2):
                fe_try = h_taylor_m6(7, shift=ub_try)[T[p_idx] + 4096]
                u_try = 2 * P[p_idx] + fe_try
                # Note: check full-domain max U <= 1048574!
                u_full_max = int((2 * P + h_taylor_m6(7, shift=ub_try)[T + 4096]).max())
                if u_full_max > 1048574:
                    continue
                y0, _ = E.main_m(q[p_idx], u_try, 6); w0p = T_mod.obs_standard(y0, k[p_idx])
                y1, _ = E.main_m(q[p_idx], u_try | 1, 6); w1p = T_mod.obs_standard(y1, k[p_idx])
                _, _, mp, _, _ = eval_relaxed_m6(w0p, w1p, ref_arr[p_idx], tol[p_idx], n_rot=33)
                if mp > best_pm:
                    best_pm = mp; best_ub = ub_try
            front_T = 165.0 + c1 + c2 + 10.50
            if best_pm > 0:
                passed_probe.append((front_T, -best_pm, d1_nm, d2_nm, best_ub, span, mean, P, best_pm))
                print(f"  [PROBE PASS] {d1_nm:13s}+{d2_nm:12s} FRONT={front_T:6.2f}T ub={best_ub:+2d} span={span:5.2f} mean={mean:+5.2f} | probe_M={best_pm/1e6:+6.1f}M", flush=True)

    # Sort by front_T (cheapest first!) and run FULL 3,133,452-INPUT EXACT LP!
    passed_probe.sort(key=lambda z: (z[0], z[1]))
    print(f"\n=== STEP 3: FULL 3,133,452-INPUT EXACT 33-ROT LP ON ALL {len(passed_probe)} PROBE WINNERS ===", flush=True)
    # Keep best variant per (d1_family, d2_family) to avoid duplicate full-domain LP work!
    seen_fam = set()
    results = []
    for front_T, _, d1_nm, d2_nm, best_ub, span, mean, P, probe_m in passed_probe:
        fam = (d1_nm.rsplit("_", 1)[0], d2_nm.rsplit("_", 1)[0])
        if fam in seen_fam:
            continue
        seen_fam.add(fam)
        T = P >> 7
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
            f"  {tag} {d1_nm:13s}+{d2_nm:12s} ub={best_ub:+2d} | H=[{int(H_v.min()):+3d},{int(H_v.max()):4d}] C=[{int(C_v.min()):2d},{int(C_v.max()):2d}] | "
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

    # Also test FOLD_K (SCALE before DIV2 -> C=6 in DIV2 -> -5.50 T!) on the top 3 winners!
    print("\n=== STEP 4: TEST FOLD_K (SCALE BEFORE DIV2 -> -5.50 T ON DIV2!) ON TOP WINNERS ===", flush=True)
    results.sort(key=lambda r: -r["bud_58k"] if r["m33_rel"] > 0 else 9999)
    d2_map = {z[0]: z for z in d2_specs}
    for r in results[:4]:
        if r["m33_rel"] <= 0:
            continue
        D, c1 = D_bank[r["d1"]]
        _, F2, d2_mu, j12, j13, c2 = d2_map[r["d2"]]
        D_pre = D ^ scale_xor
        _, P_pre, w2 = div2_m6_param(q, D_pre, 20, 0, F2=F2, mux_upto=d2_mu, ext_inv=False, j12_mode=j12, j13_mode=j13)
        if w2:
            print(f"  [WRAP PRE] {r['d1']}+{r['d2']}: {w2}", flush=True)
            continue
        T = P_pre >> 7
        fe = h_taylor_m6(7, shift=r["ub"])[T + 4096]
        u_even = 2 * P_pre + fe
        if int((u_even | 1).max()) >= (1 << 20):
            print(f"  [OVF PRE] {r['d1']}+{r['d2']}", flush=True)
            continue
        w0 = np.empty(MAX_X, np.int64); w1_a = np.empty(MAX_X, np.int64)
        for lo in range(0, MAX_X, 262144):
            sl = slice(lo, min(MAX_X, lo + 262144))
            y0, _ = E.main_m(q[sl], u_even[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
            y1, _ = E.main_m(q[sl], u_even[sl] | 1, 6); w1_a[sl] = T_mod.obs_standard(y1, k[sl])
        m_raw, _, m_rel, ch33, wx33 = eval_relaxed_m6(w0, w1_a, ref_arr, tol, n_rot=33)
        # Note: moving SCALE before DIV2 gives C=6 in DIV2 -> -5.50 T on j=1..11 (and -6.00 T if j=12 also drops 1 ghost!)
        front_pre = r["front_T"] - 5.50
        outer_pre = front_pre + 500.50 + ch33
        bud_pre = 58000.0 / 35.0 - outer_pre
        bad = check_o35_end_invariants(q, u_even) if m_rel > 0 else {}
        print(
            f"  [FOLD_K PRE] {r['d1']:13s}+{r['d2']:12s} ub={r['ub']:+2d} | FRONT={front_pre:6.2f}T | "
            f"R33={m_rel/1e6:+6.1f}M({ch33:6.2f}T,raw={m_raw/1e6:+5.1f}M) | OUT={outer_pre:7.2f}T | BUD_58k={bud_pre:6.2f}T | inv_bad={bad}",
            flush=True,
        )
        r["fold_k_pre"] = dict(
            front_T=front_pre, m33_raw=int(m_raw), m33_rel=int(m_rel), ch33=round(ch33, 4),
            outer_T=round(outer_pre, 4), bud_58k=round(bud_pre, 4), inv_bad=bad,
        )

    (HERE / "phase1_pareto_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
