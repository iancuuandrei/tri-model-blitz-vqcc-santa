# SPDX-License-Identifier: Apache-2.0
"""Fast, exact 3,133,452-input screening of 0-AND Walsh cubic + 4*S(<=13/14)-S(<=12) curves!
Tests:
  - Dcode (FOLD_K before DIV2, 0.00 T extra in DIV2) vs Pcode (FOLD_K after DIV2, +5.0 T in DIV2)
  - F1=5_dm1+D2_mux17 (480.5 T), F1=5_dm1+D2_mux16 (478.0 T), F1=5_mux18+D2_dm1 (488.5 T), F1=5_mux18+D2_mux17 (502.0 T)
  - BOTH 33 rotations AND TRUE 32 rotations (w & ~1)!
  - Checks BM_HEAD & END.recode drop-in invariants on all 3,133,452 x 2!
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
    load_reference, norm_root_m7_full, div1_lin_m7, div2_m7_from_D19,
    main_m, obs_std, eval_relaxed, check_skip_dropin_invariants, MAX_X, offset,
)


def build_h_walsh(q_mode="4s13_s12", c_mode="w8", shift=0, L=7):
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Quadratic in U-units: 3072 - sum (z_i^z_j) * w(i+j)
    w_u = np.full_like(t, 3072)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            s = i + j
            xij = z(i) ^ z(j)
            if s <= 11:
                w_u -= xij * (3 << (12 - s))
            elif s == 12:
                w_u -= xij * 3  # exact 1.5 P = 3 U (only 5 half-bits -> 2 MAJs!)
            elif s == 13:
                if q_mode in ("4s13_s12", "4s14_s12", "4s13_s13half"):
                    w_u -= xij * (1 if q_mode == "4s13_s13half" else 2)
                elif q_mode == "exact_q":
                    pass
            elif s == 14 and q_mode == "4s14_s12":
                w_u -= xij * 1
    if q_mode == "exact_q":
        p_mid = (t + 0.5) * (1 << L) / (2.0**26)
        w_u = np.rint(1.5 * (p_mid**2) * (2.0**27)).astype(np.int64)

    # Cubic in U-units (ZERO ANDs Walsh or 3-AND):
    s1, s2, s3, s4, s5 = [1 - 2 * z(i) for i in range(1, 6)]
    if c_mode == "w8":
        # 8 terms, ZERO ANDs, ALL integer P-units (17 - 2*(...)): max = +17 U -> parity gives +16/+18
        c_u = 5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 1 * s5 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4) + 1 * (s1 * s3 * s4)
    elif c_mode == "w8_even":
        # Exact even U-units (integer P-units, 0 half-bits!):
        # c_p = 3*s1 + 2*s2 + 1*s3 + 1*s4 + 1*(s1*s2*s3) + ... wait: 2*(5*s1+4*s2+...)/2 ->
        # Check: in P-units, (5*s1 + 4*s2 + 2*s3 + s4 + s5 + 2*s1s2s3 + s1s2s4 + s1s3s4) IS ALREADY
        # 17 - 2*(5*z1 + 4*z2 + 2*z3 + z4 + z5 + 2*(z1^z2^z3) + (z1^z2^z4) + (z1^z3^z4))!!
        # Subtract 1 so it is PURE EVEN U-units (exact integer P-units, 0 half-bits!!):
        c_u = (5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 1 * s5 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4) + 1 * (s1 * s3 * s4)) - 1
    elif c_mode == "w6_even":
        # Even fewer terms (6 terms, ZERO ANDs, exact integer P-units!):
        # 5*s1 + 4*s2 + 2*s3 + s4 + 2*s1s2s3 + s1s2s4 - 1 (range [-16, +14] U)
        c_u = (5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4)) - 1
    elif c_mode == "w7_even":
        # 7 terms, ZERO ANDs, exact integer P-units (max +16 U = +8 P):
        c_u = 5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4) + 1 * (s1 * s3 * s4)
    elif c_mode == "w10_even":
        # 10 terms, ZERO ANDs, max +18 U = +9 P (std < 0.7 U!!):
        c_u = (5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 1 * s5
               + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4) + 1 * (s1 * s3 * s4) + 1 * (s1 * s2 * s5) + 1 * (s2 * s3 * s4)) - 1
    elif c_mode == "3and_p":
        sgn = 1 - 2 * (t < 0).astype(np.int64)
        mag = np.where(t < 0, ~t, t)
        A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1; D = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1
        c_u = 2 * sgn * (A + 2 * (A & D) + 4 * (A & Bb) + 2 * (A & Bb & E))
    elif c_mode == "exact_c":
        p_mid = (t + 0.5) * (1 << L) / (2.0**26)
        c_u = np.rint(2.5 * (p_mid**3) * (2.0**27)).astype(np.int64)
    else:
        raise ValueError(c_mode)

    h = w_u + c_u + shift
    h = np.clip(h, 0, (1 << 19) - 2)
    h ^= (h ^ t) & 1
    return h


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x)
    k, q, dl = norm_root_m7_full(x)
    code_xor = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    frontends = [
        ("Dcode F1=5_dm1+D2_mux17",   5, 0,  17, "D", 480.5),
        ("Dcode F1=5_mux18+D2_dm1",   5, 18, 0,  "D", 488.5),
        ("Dcode F1=5_mux18+D2_mux17", 5, 18, 17, "D", 502.0),
        ("Pcode F1=5_dm1+D2_mux17",   5, 0,  17, "P", 485.5),
        ("Pcode F1=5_dm1+D2_mux16",   5, 0,  16, "P", 483.0),
        ("Pcode F1=5_mux18+D2_dm1",   5, 18, 0,  "P", 493.5),
        ("Pcode F1=5_mux18+D2_mux17", 5, 18, 17, "P", 507.0),
    ]
    d_cache = {}
    p_cache = {}
    for name, F1, d1m, d2m, cplace, f_cost in frontends:
        if (F1, d1m) not in d_cache:
            _, D, w1 = div1_lin_m7(q, dl, F1=F1, rows=18, mux_upto=d1m)
            assert not w1
            d_cache[(F1, d1m)] = D
        D_base = d_cache[(F1, d1m)]
        D_in = (D_base ^ code_xor) if cplace == "D" else D_base
        _, P, w2 = div2_m7_from_D19(q, D_in, F2=1, mux_upto=d2m)
        if cplace == "P":
            P = P ^ code_xor
        assert not w2
        p_cache[name] = (P, f_cost, cplace)

    curves = [
        ("4s13_s12", "w8_even"),
        ("4s13_s12", "w7_even"),
        ("4s13_s12", "w6_even"),
        ("4s13_s12", "w10_even"),
        ("4s13_s12", "3and_p"),
        ("4s14_s12", "w8_even"),
        ("4s14_s12", "w10_even"),
        ("4s13_s12", "exact_c"),
        ("exact_q",  "exact_c"),
    ]

    results = []
    inv_checked = False
    for f_name, (P, f_cost, cplace) in p_cache.items():
        print(f"\n=== {f_name} (DIV1+DIV2 = {f_cost:.1f} T) ===", flush=True)
        T = P >> 7
        for qm, cm in curves:
            if "mux16" in f_name and (qm, cm) not in (("4s13_s12", "w8_even"), ("4s14_s12", "w8_even"), ("exact_q", "exact_c")):
                continue
            h0 = build_h_walsh(qm, cm, shift=0, L=7)
            umax0 = int((2 * P + h0[T + 2048]).max())
            sh = 0 if umax0 <= 524286 else -(((umax0 - 524286) + 1) & ~1)
            h = build_h_walsh(qm, cm, shift=sh, L=7)
            hv = h[T + 2048]
            u = 2 * P + hv
            if int(u.max()) >= 524288:
                sh -= 2
                h = build_h_walsh(qm, cm, shift=sh, L=7)
                hv = h[T + 2048]
                u = 2 * P + hv
            if int(u.max()) >= 524288 or int(u.min()) < -524288:
                print(f"  OVF {qm:9s} {cm:8s} sh={sh:+3d}: u=[{u.min()},{u.max()}]", flush=True)
                continue
            # Quick 255-row pre-filter? No, run full 3.13M directly (only ~3s per curve!)
            y0, _, w_bm = main_m(q, u, 7, mux_stop=3)
            yb = int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26))))
            if w_bm or yb:
                print(f"  BAD {qm:9s} {cm:8s} sh={sh:+3d}: w_bm={w_bm} yb={yb}", flush=True)
                continue
            hP = hv >> 1
            C_val = ((P & 127) + hP) >> 7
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
                f"  {tag} {qm:9s} {cm:8s} sh={sh:+3d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] | "
                f"R33={m33/1e6:+6.1f}M({c33:6.2f}T,raw={m33_r/1e6:+6.1f}M,wx={wx33:7d}) | "
                f"T32={m32/1e6:+5.1f}M({c32:6.2f}T) | D12+Ph={f_cost+best_ph:6.2f}T [{best_rt}]",
                flush=True,
            )
            results.append(dict(
                front=f_name, f_cost=f_cost, cplace=cplace, q_mode=qm, c_mode=cm, sh=sh,
                hP=[int(hP.min()), int(hP.max())], C=[int(C_val.min()), int(C_val.max())],
                m33_raw=int(m33_r), m33_rel=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                m32_rel=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                d12_plus_ph=round(f_cost + best_ph, 4),
            ))
            if not inv_checked and m33 > 30_000_000:
                bad = check_skip_dropin_invariants(q, u)
                print(f"    >>> DROP-IN BM_HEAD & END.recode CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                inv_checked = True

    (HERE / "screen_walsh_3m_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
