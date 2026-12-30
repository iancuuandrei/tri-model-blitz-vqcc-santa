# SPDX-License-Identifier: Apache-2.0
"""Test Mod-3x with 1-bit residue `r in {0, 1}` (`3*K + r`) AND exact 2-bit residue `r in {0, 1, 2}`
on ALL 3,133,452 inputs across top Q35 m=6 DIV1_lin frontends (L=7 and L=6),
plus check OVF-fixed `F1=4_mux_1ms + D2_dm1_s` (634.00 T) and `F1=5_mux_1ms + D2_dm1_s` (649.00 T)."""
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
from phase1_screen import eval_relaxed_m6, SN0, MAX_X
from phase1_ub_screen import div1_lin_m6_param, div2_m6_param


def h_mod3_r1_m6(L, shift=0, allowed=(0, 1)):
    """Approximate H_exact by nearest integer congruent to `allowed` mod 3!
    - allowed=(0, 1): `3*K + r0` (1-bit residue! +2.00 T inside MUL3!)
    - allowed=(0, 1, 2): exact integer H (`3*K + r0 + 2*r1`, +2.00 T inside MUL3!)
    """
    B = 20 - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    h_ex = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26) + (shift / 2.0)
    best_h = None; best_err = None
    for rem in allowed:
        cand = 3 * np.rint((h_ex - rem) / 3.0).astype(np.int64) + rem
        err = np.abs(cand - h_ex)
        if best_h is None:
            best_h, best_err = cand, err
        else:
            take = err < best_err
            best_h = np.where(take, cand, best_h)
            best_err = np.where(take, err, best_err)
    return 2 * best_h


def run_test(label, q, k, P, L, front_T, ref_arr, tol, ubs=(0, -2, -4)):
    B = 20 - L; hn = 1 << (B - 1)
    T = P >> L
    for mode, allowed in [("EXACT(r0,r1)", (0, 1, 2)), ("MOD3+r0(0,1)", (0, 1))]:
        best_r = None
        for ub in ubs:
            f_tab = h_mod3_r1_m6(L, shift=ub, allowed=allowed)
            fe = f_tab[T + hn]
            u = 2 * P + fe
            if int((u | 1).max()) >= (1 << 20) or int(u.min()) < -(1 << 20):
                continue
            w0 = np.empty(MAX_X, np.int64); w1 = np.empty(MAX_X, np.int64)
            for lo in range(0, MAX_X, 262144):
                sl = slice(lo, min(MAX_X, lo + 262144))
                y0, _ = E.main_m(q[sl], u[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
                y1, _ = E.main_m(q[sl], u[sl] | 1, 6); w1[sl] = T_mod.obs_standard(y1, k[sl])
            m_raw, _, m_rel, ch, wx = eval_relaxed_m6(w0, w1, ref_arr, tol, n_rot=33)
            if best_r is None or m_rel > best_r[0]:
                best_r = (m_rel, ch, m_raw, wx, ub, int((fe >> 1).min()), int((fe >> 1).max()),
                          int((((P & ((1 << L) - 1)) + (fe >> 1)) >> L).max()))
            if m_rel > 40_000_000:
                break
        if best_r is None:
            print(f"  [OVF] {label:28s} L={L} {mode:12s}", flush=True)
        else:
            m_rel, ch, m_raw, wx, ub, hmin, hmax, cmax = best_r
            outer = front_T + 500.50 + ch
            bud = 58000.0 / 35.0 - outer
            tag = "WIN!" if m_rel > 0 else "FAIL"
            print(
                f"  {tag} {label:28s} L={L} {mode:12s} ub={ub:+2d} Cmax={cmax:2d} | "
                f"FRONT={front_T:6.2f}T | R33={m_rel/1e6:+6.1f}M({ch:6.2f}T,raw={m_raw/1e6:+6.1f}M) | OUT={outer:7.2f}T | BUD={bud:6.2f}T!",
                flush=True,
            )


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)
    sx = np.where(k <= 7, 0, k - 7)

    configs = [
        ("F1=5_dm1_s+D2_dm1_s",     5, 0,  "s",   0,  "s", 630.50, [6]),
        ("F1=4_mux_1ms+D2_dm1_s",   4, 19, "1ms", 0,  "s", 634.00, [6, 7]),
        ("F1=5_dm1_1ms+D2_mux17_s", 5, 0,  "1ms", 17, "s", 640.00, [6]),
        ("F1=5_dm1_1ms+D2_mux18_s", 5, 0,  "1ms", 18, "s", 644.00, [7, 6]),
        ("F1=5_dm1_1ms+D2_mux19_s", 5, 0,  "1ms", 19, "s", 646.00, [7]),
        ("F1=5_mux_s+D2_dm1_s",     5, 19, "s",   0,  "s", 649.00, [7, 6]),
        ("F1=5_mux_1ms+D2_dm1_s",   5, 19, "1ms", 0,  "s", 649.00, [7, 6]),
        ("F1=5_mux_s+D2_mux19_s",   5, 19, "s",   19, "s", 664.50, [7]),
    ]

    for lbl, F1, d1mu, jp1, d2mu, j12, fT, Ls in configs:
        _, D, w1, _ = div1_lin_m6_param(q, dl, F1=F1, rows=19, mux_upto=d1mu, jpre1_mode=jp1)
        _, Pr, w2 = div2_m6_param(q, D, 20, 0, F2=1, mux_upto=d2mu, j12_mode=j12)
        assert not w1 and not w2
        P = Pr ^ sx
        for L in Ls:
            run_test(lbl, q, k, P, L, fT, ref_arr, tol)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
