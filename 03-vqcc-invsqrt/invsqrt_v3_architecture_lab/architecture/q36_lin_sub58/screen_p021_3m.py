# SPDX-License-Identifier: Apache-2.0
"""Full 3,133,452-input screening with P ^ (0, 2, 1) (ZERO margin loss!) across:
  - DIV1_lin tapered f=5 (~239 T) and f=6 (~253 T) [virtual r[-f], 0-T bottom bits!]
  - DIV2_dm1@C6 (235 T) and DIV2_mux17@C6 (248 T)
  - 0-AND Walsh cubic + 4*S(<=13/14) - S(<=12) curves (L=7 and L=8!)
  - BOTH 33 rotations AND TRUE 32 rotations (w & ~1)!
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (HERE, SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import (
    load_reference, norm_root_m7_full, div2_m7_from_D19,
    main_m, obs_std, eval_relaxed, check_skip_dropin_invariants, MAX_X, offset, _wrap,
)
from screen_walsh_3m import build_h_walsh


def div1_tapered_m7(Q, delta, f=5):
    """Exact new_linear tapered('round') linear division of delta by d=2Q+1, m=7, rows=18 -> 19b D.
    - Exact for shifts i = 5 down to -f (virtual r[-f] for i <= -f-1, 0-T bottom bits at i=-1..-f!).
    - Returns D = ~out (centered at -floor(4096*delta/d) - 1, range [-131312, 130943], 0 wraps!).
    """
    d = 2 * Q + 1
    r = delta.astype(np.int64) << f
    out = -(r < 0).astype(np.int64)
    wraps = 0
    for i in range(5, -13, -1):
        s = (r < 0).astype(np.int64)
        j = -(i + f)
        if j <= 0:
            v = d << (-j)
        else:
            a = (d >> (j - 1)) & 1
            v = (d >> j) + a
        r_next = r + (2 * s - 1) * v
        wbits = i + 10 + f
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((r_next < -lim) | (r_next >= lim)))
        r = _wrap(r_next, wbits)
        out = 2 * out + (r >= 0)
    return ~out, wraps


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x)
    k, q, dl = norm_root_m7_full(x)
    code_021 = np.array([0, 2, 1], dtype=np.int64)[np.maximum(0, k - 7)]

    # Precompute frontends with P ^ (0, 2, 1) (after DIV2, c.rare released free -> C=6 in DIV2!)
    frontends = [
        ("t5_dm1 + D2_dm1@C6",   5, 0,  474.0),
        ("t5_dm1 + D2_mux17@C6", 5, 17, 487.0),
        ("t6_dm1 + D2_dm1@C6",   6, 0,  488.0),
        ("t6_dm1 + D2_mux17@C6", 6, 17, 501.0),
    ]
    d_cache = {}
    p_cache = {}
    print("=== PRECOMPUTING TAPERED DIV1_lin + DIV2 WITH P ^ (0, 2, 1) ===", flush=True)
    for name, f_d1, d2m, cost in frontends:
        if f_d1 not in d_cache:
            D, w1 = div1_tapered_m7(q, dl, f=f_d1)
            assert w1 == 0, (f_d1, w1)
            d_cache[f_d1] = D
        _, P0, w2 = div2_m7_from_D19(q, d_cache[f_d1], F2=1, mux_upto=d2m)
        assert not w2, (name, w2)
        P = P0 ^ code_021
        print(f"  {name:24s} (~{cost:.1f}T): D=[{d_cache[f_d1].min()},{d_cache[f_d1].max()}] P=[{P.min()},{P.max()}]", flush=True)
        p_cache[name] = (P, cost)

    # Note: exact midpoint is P + 0.5 -> u = 2*P + 1 + h(P+0.5).
    # For 4s13_s12, mean dropped s>=14 is ~-3.5 U and s=13 over-subtracts by +1.5 U -> net shift ~ -2 U!
    # We test sh in (-2, 0, +2) (clamping any rare u>=524288 check -> actually check uo==0!).
    curves = [
        # (L, qm, cm, sh)
        (7, "exact_q",  "exact_c",  +2),
        (7, "4s13_s12", "w8_even",   0),
        (7, "4s13_s12", "w8_even",  -2),
        (7, "4s13_s12", "w7_even",   0),
        (7, "4s13_s12", "w6_even",   0),
        (7, "4s13_s12", "w10_even",  0),
        (7, "4s13_s12", "3and_p",    0),
        (7, "4s14_s12", "w8_even",   0),
        (7, "4s14_s12", "w10_even",  0),
        (8, "exact_q",  "exact_c",  +2),
        (8, "4s13_s12", "w8_even",   0),
    ]

    results = []
    inv_checked = False
    for f_name, (P, f_cost) in p_cache.items():
        print(f"\n=== {f_name} (DIV1+DIV2 ~ {f_cost:.1f} T) ===", flush=True)
        for L, qm, cm, sh in curves:
            if L == 8 and "t5_dm1 + D2_dm1" in f_name:
                continue
            B = 19 - L
            half = 1 << (B - 1)
            T = P >> L
            h = build_h_walsh(qm, cm, shift=sh, L=L)
            hv = h[T + half]
            u = 2 * P + hv
            uo = int(np.sum((u < -524288) | (u >= 524288)))
            if uo > 0:
                # Try sh - 2 if overflow
                h = build_h_walsh(qm, cm, shift=sh - 2, L=L)
                hv = h[T + half]
                u = 2 * P + hv
                sh_eff = sh - 2
                uo = int(np.sum((u < -524288) | (u >= 524288)))
                if uo > 0:
                    print(f"  OVF L={L} {qm:8s} {cm:8s} sh={sh_eff:+2d}: uo={uo} umax={u.max()}", flush=True)
                    continue
            else:
                sh_eff = sh
            sf = int(np.sum((u ^ P) < 0))
            y0, _, w_bm = main_m(q, u, 7, mux_stop=3)
            yb = int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26))))
            if w_bm or yb:
                print(f"  BAD L={L} {qm:8s} {cm:8s} sh={sh_eff:+2d}: w_bm={w_bm} yb={yb}", flush=True)
                continue
            hP = hv >> 1
            C_val = ((P & ((1 << L) - 1)) + hP) >> L
            y1, _, _ = main_m(q, u ^ 1, 7, mux_stop=3)
            m33_r, c33_r, m33, c33, wx33 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=33)
            if m33 > 85_000_000:
                m32_r, c32_r, m32, c32, wx32 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=32)
            else:
                m32, c32, wx32 = -1, 999.0, -1
            best_ph = min(c33, c32)
            best_rt = "32r" if c32 < c33 else "33r"
            tag = "WIN!" if m33 > 0 else "FAIL"
            print(
                f"  {tag} L={L} {qm:8s} {cm:8s} sh={sh_eff:+2d} sf={sf:2d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] | "
                f"R33={m33/1e6:+6.1f}M({c33:6.2f}T,raw={m33_r/1e6:+6.1f}M,wx={wx33:7d}) | "
                f"T32={m32/1e6:+5.1f}M({c32:6.2f}T) | D12+Ph={f_cost+best_ph:6.2f}T [{best_rt}]",
                flush=True,
            )
            results.append(dict(
                front=f_name, f_cost=f_cost, L=L, q_mode=qm, c_mode=cm, sh=sh_eff, sf=sf,
                hP=[int(hP.min()), int(hP.max())], C=[int(C_val.min()), int(C_val.max())],
                m33_raw=int(m33_r), m33_rel=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                m32_rel=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                d12_plus_ph=round(f_cost + best_ph, 4),
            ))
            if not inv_checked and m33 > 50_000_000:
                bad = check_skip_dropin_invariants(q, u)
                print(f"    >>> DROP-IN BM_HEAD & END.recode CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                inv_checked = True

    (HERE / "screen_p021_3m_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
