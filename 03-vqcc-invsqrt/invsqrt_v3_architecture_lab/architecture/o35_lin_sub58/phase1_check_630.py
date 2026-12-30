# SPDX-License-Identifier: Apache-2.0
"""Targeted 3,133,452-input check on:
  1. All skipped cheap (618..649 T) 1ms/s combos at L=7 AND L=6!
  2. Exact Mod-3x (`H = 3 * round(H_exact / 3)`) margin check at L=7 & L=6!
  3. Exact `F1=5_mux17` / `D2_mux17` intermediate frontends!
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
from phase1_screen import h_taylor_m6, eval_relaxed_m6, SN0, MAX_X
from phase1_ub_screen import div1_lin_m6_param, div2_m6_param


def h_taylor_mod3_m6(L, shift=0, rem_mod3=0):
    """Exact Mod-3x rounded H(T) = 3 * round((H_exact - rem_mod3) / 3) + rem_mod3 -> f_even = 2*H."""
    B = 20 - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    h_ex = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26) + (shift / 2.0)
    k_tilde = np.rint((h_ex - rem_mod3) / 3.0).astype(np.int64)
    H = 3 * k_tilde + rem_mod3
    return 2 * H


def run_3m(q, k, P, f_tab, L, ref_arr, tol):
    B = 20 - L; half_n = 1 << (B - 1)
    fe = f_tab[(P >> L) + half_n]
    u_even = 2 * P + fe
    if int((u_even | 1).max()) >= (1 << 20) or int(u_even.min()) < -(1 << 20):
        return None
    w0 = np.empty(MAX_X, np.int64); w1 = np.empty(MAX_X, np.int64)
    for lo in range(0, MAX_X, 262144):
        sl = slice(lo, min(MAX_X, lo + 262144))
        y0, _ = E.main_m(q[sl], u_even[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
        y1, _ = E.main_m(q[sl], u_even[sl] | 1, 6); w1[sl] = T_mod.obs_standard(y1, k[sl])
    m_raw, ch_raw, m_rel, ch_rel, wx = eval_relaxed_m6(w0, w1, ref_arr, tol, n_rot=33)
    H_v = fe >> 1; C_v = ((P & ((1 << L) - 1)) + H_v) >> L
    return dict(m_raw=int(m_raw), m_rel=int(m_rel), ch=round(ch_rel, 4), wx=int(wx),
                H=[int(H_v.min()), int(H_v.max())], C=[int(C_v.min()), int(C_v.max())])


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    scale_xor = np.where(k <= 7, 0, k - 7)

    # Precompute needed D arrays
    D_specs = {
        "F1=5_dm1_1ms": (5, 0,  "1ms", 227.00),
        "F1=5_dm1_s":   (5, 0,  "s",   227.00),
        "F1=5_mux_1ms": (5, 19, "1ms", 245.50),
        "F1=5_mux_s":   (5, 19, "s",   245.50),
        "F1=4_mux_1ms": (4, 19, "1ms", 230.50),
        "F1=4_dm1_1ms": (4, 0,  "1ms", 215.00),
    }
    Ds = {}
    for nm, (F1, mu, jp1, c1) in D_specs.items():
        _, D, w1, _ = div1_lin_m6_param(q, dl, F1=F1, rows=19, mux_upto=mu, jpre1_mode=jp1)
        assert not w1
        Ds[nm] = (D, c1)

    combos = [
        # (d1_nm, d2_nm, F2, d2_mu, j12, c2, ubs_L7, ubs_L6)
        ("F1=5_dm1_1ms", "D2_dm1_s",   1, 0,  "s",   228.00, [0, -2, +2], [0]),
        ("F1=5_dm1_s",   "D2_dm1_s",   1, 0,  "s",   228.00, [0, -2, +2], [0]),
        ("F1=5_dm1_1ms", "D2_mux17_s", 1, 17, "s",   237.50, [0],         [0]),
        ("F1=5_dm1_1ms", "D2_mux18_s", 1, 18, "s",   241.50, [0],         [0]),
        ("F1=5_dm1_1ms", "D2_mux19_s", 1, 19, "s",   243.50, [0],         []),
        ("F1=5_mux_1ms", "D2_dm1_s",   1, 0,  "s",   228.00, [0, -2],     [0]),
        ("F1=5_mux_s",   "D2_dm1_s",   1, 0,  "s",   228.00, [0],         [0]),
        ("F1=4_mux_1ms", "D2_dm1_s",   1, 0,  "s",   228.00, [0, -2],     [0]),
        ("F1=4_mux_1ms", "D2_mux18_s", 1, 18, "s",   241.50, [0],         [0]),
        ("F1=4_dm1_1ms", "D2_dm1_s",   1, 0,  "s",   228.00, [],          [0]),
        ("F1=5_mux_1ms", "D2_mux19_s", 1, 19, "s",   243.50, [0],         []),
    ]

    out = []
    for d1_nm, d2_nm, F2, d2_mu, j12, c2, ubs7, ubs6 in combos:
        D, c1 = Ds[d1_nm]
        _, P_raw, w2 = div2_m6_param(q, D, 20, 0, F2=F2, mux_upto=d2_mu, j12_mode=j12)
        assert not w2
        P = P_raw ^ scale_xor
        front_T = 165.0 + c1 + c2 + 10.50

        for L, ubs in [(7, ubs7), (6, ubs6)]:
            for ub in ubs:
                f_ex = h_taylor_m6(L, shift=ub)
                r = run_3m(q, k, P, f_ex, L, ref_arr, tol)
                if r is None:
                    print(f"  [OVF] {d1_nm:12s}+{d2_nm:10s} L={L} ub={ub:+d}", flush=True)
                    continue
                outer = front_T + 500.50 + r["ch"]
                bud = 58000.0 / 35.0 - outer
                tag = "WIN!" if r["m_rel"] > 0 else "FAIL"
                # If WIN at exact Taylor, ALSO immediately test Mod-3x (`H = 3 * K_tilde`)!
                mod3_str = ""
                r_m3 = None
                if r["m_rel"] > 15_000_000:
                    f_m3 = h_taylor_mod3_m6(L, shift=ub, rem_mod3=0)
                    r_m3 = run_3m(q, k, P, f_m3, L, ref_arr, tol)
                    if r_m3 is None:
                        f_m3 = h_taylor_mod3_m6(L, shift=ub - 2, rem_mod3=0)
                        r_m3 = run_3m(q, k, P, f_m3, L, ref_arr, tol)
                    if r_m3 is not None:
                        bud_m3 = 58000.0 / 35.0 - (front_T + 500.50 + r_m3["ch"])
                        mod3_str = f" || MOD3: {r_m3['m_rel']/1e6:+6.1f}M({r_m3['ch']:6.2f}T, BUD={bud_m3:6.2f}T)"
                print(
                    f"  {tag} {d1_nm:12s}+{d2_nm:10s} L={L} ub={ub:+d} FRONT={front_T:6.2f}T | "
                    f"EX: {r['m_rel']/1e6:+6.1f}M({r['ch']:6.2f}T,raw={r['m_raw']/1e6:+6.1f}M) BUD={bud:6.2f}T{mod3_str}",
                    flush=True,
                )
                out.append(dict(d1=d1_nm, d2=d2_nm, L=L, ub=ub, front_T=front_T, exact=r, mod3=r_m3))

    (HERE / "phase1_check_630_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
