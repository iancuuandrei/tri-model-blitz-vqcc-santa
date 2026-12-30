# SPDX-License-Identifier: Apache-2.0
"""Design & FULL 3,133,452-input physical-tap verify ULTRA-TIGHT (< 1.5 H max error!)
Mod-3x Sandwiched curves for Q=35 m=6 DIV1_lin + DIV2!

Decomposes H(T) = 3 * Q0(T) + ((D_frac + 4 * C_tight(T) + c0) >> 2), where:
  - Q0(T) = 2048 - sum_{i+j<=13} 2^{13-i-j}(Z_i^Z_j) - (s14 >> 1)  [ONLY 5 square rows!]
  - D_frac = -6*r_b - 3*s15 - (s16 + (s16>>1))  [exact weight -3/2, -3/4, -3/8!]
  - C_tight(T) = MILP-fitted ultra-tight cubic+quartic:
      * 4q_2and : 4 quarters (m1,m2) + 2 inner ANDs (m3&m4, m3&m5)
      * 4q_3and : 4 quarters (m1,m2) + 3 inner ANDs (m3&m4, m3&m5, m4&m5)
      * oct8    : 8 octants (m1,m2,m3), PURELY LINEAR in (m4..m7) (0 inner ANDs!)
      * exact_c : exact rounded cubic+quartic (ceiling benchmark!)
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_v2 import z_bits
from design_k_lin_l6 import (
    build_or_load_front_db, check_lift_decodability, full_physical_verify,
)


def fit_4q_cubic_lin_H(n_and=3, scale_mul=1):
    """Exact per-quarter MILP fitting `scale_mul * (2^26 * (5/2) p^3)` (in H-units, max = 80.0 H!)
    over p in [0, 1/128] using (m3, m4, m5, m6, m7) + `n_and` inner ANDs (m3&m4, m3&m5, m4&m5)!
    Also fits symmetric quartic `+(35/8)*2^26*p^4` (in H-units, 0..1.05 H) separately or jointly!"""
    fnames = ["1", "m3", "m4", "m5", "m6", "m7"]
    if n_and >= 1: fnames.append("p34")
    if n_and >= 2: fnames.append("p35")
    if n_and >= 3: fnames.append("p45")
    nf = len(fnames)
    out = {}
    worst = 0.0
    for q in (0, 1, 2, 3):
        rows, lo_t, hi_t = [], [], []
        for w in range(32):
            b = 32 * q + w
            # Normalized x = |p| / (1/128) in [b/128, (b+1)/128]
            x0 = b / 128.0
            x1 = min((b + 1) / 128.0, 520224.0 / 524288.0)
            if x0 > x1:
                continue
            m3 = (w >> 4) & 1; m4 = (w >> 3) & 1; m5 = (w >> 2) & 1; m6 = (w >> 1) & 1; m7 = w & 1
            feat = [1, m3, m4, m5, m6, m7]
            if n_and >= 1: feat.append(m3 & m4)
            if n_and >= 2: feat.append(m3 & m5)
            if n_and >= 3: feat.append(m4 & m5)
            rows.append(feat)
            # 2^26 * (5/2) * (x/128)^3 = 80.0 * x^3 (H-units!)
            lo_t.append(scale_mul * 80.0 * (x0 ** 3))
            hi_t.append(scale_mul * 80.0 * (x1 ** 3))
        X = np.array(rows, dtype=np.float64)
        lo_t = np.array(lo_t); hi_t = np.array(hi_t)
        nb = len(rows)
        A = np.vstack([
            np.column_stack([X, -np.ones(nb)]),
            np.column_stack([-X, -np.ones(nb)]),
        ])
        ub = np.concatenate([lo_t, -hi_t])
        lb = np.full(2 * nb, -np.inf)
        obj = np.zeros(nf + 1); obj[-1] = 1.0
        integ = np.ones(nf + 1); integ[-1] = 0
        vlo = np.full(nf + 1, -2.0 * scale_mul); vhi = np.full(nf + 1, 60.0 * scale_mul)
        vlo[-1] = 0.0; vhi[-1] = 10.0 * scale_mul
        res = milp(obj, integrality=integ, bounds=Bounds(vlo, vhi), constraints=LinearConstraint(A, lb, ub),
                   options=dict(time_limit=10.0, mip_rel_gap=1e-4))
        assert res.x is not None
        c_int = np.rint(res.x[:nf]).astype(int)
        worst = max(worst, float(res.x[-1]) / scale_mul)
        out[q] = {fnames[i]: int(c_int[i]) for i in range(nf)}
    return out, worst


def fit_oct8_cubic_lin_H():
    """Exact 8-octant (m1, m2, m3) PURELY PIECEWISE-LINEAR MILP (0 inner ANDs!)
    fitting `80.0 * x^3` in H-units using (1, m4, m5, m6, m7)!"""
    fnames = ["1", "m4", "m5", "m6", "m7"]
    nf = len(fnames)
    out = {}
    worst = 0.0
    for oc in range(8):
        rows, lo_t, hi_t = [], [], []
        for w in range(16):
            b = 16 * oc + w
            x0 = b / 128.0
            x1 = min((b + 1) / 128.0, 520224.0 / 524288.0)
            if x0 > x1:
                continue
            m4 = (w >> 3) & 1; m5 = (w >> 2) & 1; m6 = (w >> 1) & 1; m7 = w & 1
            rows.append([1, m4, m5, m6, m7])
            lo_t.append(80.0 * (x0 ** 3))
            hi_t.append(80.0 * (x1 ** 3))
        X = np.array(rows, dtype=np.float64)
        lo_t = np.array(lo_t); hi_t = np.array(hi_t)
        nb = len(rows)
        A = np.vstack([
            np.column_stack([X, -np.ones(nb)]),
            np.column_stack([-X, -np.ones(nb)]),
        ])
        ub = np.concatenate([lo_t, -hi_t])
        lb = np.full(2 * nb, -np.inf)
        obj = np.zeros(nf + 1); obj[-1] = 1.0
        integ = np.ones(nf + 1); integ[-1] = 0
        vlo = np.full(nf + 1, -2.0); vhi = np.full(nf + 1, 70.0)
        vlo[-1] = 0.0; vhi[-1] = 5.0
        res = milp(obj, integrality=integ, bounds=Bounds(vlo, vhi), constraints=LinearConstraint(A, lb, ub),
                   options=dict(time_limit=10.0, mip_rel_gap=1e-4))
        assert res.x is not None
        c_int = np.rint(res.x[:nf]).astype(int)
        worst = max(worst, float(res.x[-1]))
        out[oc] = {fnames[i]: int(c_int[i]) for i in range(nf)}
    return out, worst


def eval_cubic_tight(Z, ctype, spec, use_q4=True):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    q4 = ((m[1] & m[2] & m[3]) if use_q4 else 0)  # +1 H on top octant (|x| >= 7/8 -> quartic = 0.65..1.05 H!)
    if ctype.startswith("4q"):
        q_idx = 2 * m[1] + m[2]
        p34 = m[3] & m[4]; p35 = m[3] & m[5]; p45 = m[4] & m[5]
        mag = np.zeros_like(z1)
        for qv in (0, 1, 2, 3):
            d = spec[qv]
            expr = (d["1"] + d["m3"] * m[3] + d["m4"] * m[4] + d["m5"] * m[5] + d["m6"] * m[6] + d["m7"] * m[7]
                    + d.get("p34", 0) * p34 + d.get("p35", 0) * p35 + d.get("p45", 0) * p45)
            mag = np.where(q_idx == qv, expr, mag)
        return sgn * mag + q4
    elif ctype == "oct8":
        oc_idx = 4 * m[1] + 2 * m[2] + m[3]
        mag = np.zeros_like(z1)
        for oc in range(8):
            d = spec[oc]
            expr = d["1"] + d["m4"] * m[4] + d["m5"] * m[5] + d["m6"] * m[6] + d["m7"] * m[7]
            mag = np.where(oc_idx == oc, expr, mag)
        return sgn * mag + q4
    raise ValueError(ctype)


def build_tight_curve(L, keep_14, keep_15, keep_16, ctype, spec, off_shift=0, use_q4=True):
    B = 20 - L; hn = 1 << (B - 1)
    t_grid = np.arange(-hn, hn, dtype=np.int64)
    Z = z_bits(t_grid, B)

    q0_neg = np.zeros(len(t_grid), dtype=np.int64)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 13:
                q0_neg += (Z[i] ^ Z[j]) << (13 - i - j)

    p14 = [(i, 14 - i) for i in range(1, 7) if 14 - i <= B][:keep_14]
    s14 = sum((Z[i] ^ Z[j]) for i, j in p14) if p14 else np.zeros(len(t_grid), dtype=np.int64)
    p15 = [(i, 15 - i) for i in range(1, 8) if 15 - i <= B][:keep_15]
    s15 = sum((Z[i] ^ Z[j]) for i, j in p15) if p15 else np.zeros(len(t_grid), dtype=np.int64)
    p16 = [(i, 16 - i) for i in range(1, 8) if 16 - i <= B][:keep_16]
    s16 = sum((Z[i] ^ Z[j]) for i, j in p16) if p16 else np.zeros(len(t_grid), dtype=np.int64)

    # EXACT Mod-3x fractional split!
    #   S_frac = 4*s14 + 2*s15 + s16 (exact weight -3/8 each!)
    #   Wait: -(3/8) * S_frac = -3 * (S_frac >> 3) - ((3 * (S_frac & 7) + c) >> 3)!
    #   Or simpler: Q_frac = (2*s14 + s15) >> 2, rem_qH = -6*r_b - 3*s15 - (3*s16)/2!
    #   Wait: if we put Q_frac = (s14 >> 1) in Q0, and put (-6*r_b - 3*s15 - s16 - (s16>>1)) >> 2 in H_rem!
    q_b = s14 >> 1; r_b = s14 & 1
    Q0 = 2048 - q0_neg - q_b

    p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    H_exact = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26)

    if ctype == "exact_c":
        C_val = np.rint((2.5 * (pf**3) + (35.0/8.0) * (pf**4)) * (2.0**26)).astype(np.int64)
    else:
        C_val = eval_cubic_tight(Z, ctype, spec, use_q4=use_q4)

    raw_qH = -6 * r_b - 3 * s15 - (s16 + (s16 >> 1))
    leg = np.abs(t_grid) <= (520224 >> L)
    diff_qH = 4.0 * (H_exact[leg] - 3.0 * Q0[leg] - C_val[leg]) - raw_qH[leg]
    c0 = int(round(0.5 * (diff_qH.min() + diff_qH.max()) + 1.5)) + off_shift
    H_frac = (raw_qH + c0) >> 2
    H_tot = 3 * Q0 + H_frac + C_val
    err = H_tot[leg] - H_exact[leg]
    info = dict(
        c0=c0, k14=keep_14, k15=keep_15, k16=keep_16, ctype=ctype, use_q4=use_q4,
        max_abs_err=round(float(np.abs(err).max()), 4),
        err_range=[round(float(err.min()), 4), round(float(err.max()), 4)],
        rms=round(float(np.sqrt(np.mean(err**2))), 4),
    )
    return H_tot, info


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")

    print("=== STEP 1: FIT ULTRA-TIGHT ZERO-LUT CUBICS (4q_2and, 4q_3and, oct8) ===", flush=True)
    s_4q2, w_4q2 = fit_4q_cubic_lin_H(n_and=2)
    s_4q3, w_4q3 = fit_4q_cubic_lin_H(n_and=3)
    s_oct8, w_oct8 = fit_oct8_cubic_lin_H()
    print(f"  4q_2and: max_err={w_4q2:.3f} H | q1={s_4q2[1]} q2={s_4q2[2]} q3={s_4q2[3]}", flush=True)
    print(f"  4q_3and: max_err={w_4q3:.3f} H | q1={s_4q3[1]} q2={s_4q3[2]} q3={s_4q3[3]}", flush=True)
    print(f"  oct8   : max_err={w_oct8:.3f} H | oc4={s_oct8[4]} oc6={s_oct8[6]} oc7={s_oct8[7]}", flush=True)

    bank = {"4q_2and": s_4q2, "4q_3and": s_4q3, "oct8": s_oct8, "exact_c": None}

    print("\n=== STEP 2: APPROXIMATION ERROR TABLE (H-UNITS) ===", flush=True)
    for L in (7, 6):
        for k15, k16, ct in [
            (6 if L == 7 else 7, 0, "4q_2and"),
            (6 if L == 7 else 7, 0, "oct8"),
            (6 if L == 7 else 7, 5, "4q_2and"),
            (6 if L == 7 else 7, 5, "4q_3and"),
            (6 if L == 7 else 7, 5, "oct8"),
            (6 if L == 7 else 7, 6, "exact_c"),
        ]:
            _, info = build_tight_curve(L, 6, k15, k16, ct, bank[ct])
            print(f"  L={L} k15={k15} k16={k16} {ct:8s}: max|err|={info['max_abs_err']:.3f} H {info['err_range']} rms={info['rms']:.3f} H", flush=True)

    print("\n=== STEP 3: FULL 3,133,452-INPUT PHYSICAL CNOT TAP VERIFICATION ===", flush=True)
    db_630 = build_or_load_front_db("f5dm1s_d2dm1s",   5, 0,  "s",   0,  "s")
    db_641 = build_or_load_front_db("f5m17s_d2dm1s",   5, 17, "s",   0,  "s")
    db_646 = build_or_load_front_db("f5dm1_1ms_d2m19", 5, 0,  "1ms", 19, "s")
    db_649 = build_or_load_front_db("f5muxs_d2dm1s",   5, 19, "s",   0,  "s")
    db_664 = build_or_load_front_db("f5muxs_d2m19s",   5, 19, "s",   19, "s")

    tests = [
        # L=7 champions
        ("641T_L7", db_641, 641.50, 7, 6, 5, "oct8"),
        ("641T_L7", db_641, 641.50, 7, 6, 5, "4q_2and"),
        ("646T_L7", db_646, 646.00, 7, 6, 5, "oct8"),
        ("646T_L7", db_646, 646.00, 7, 6, 5, "4q_2and"),
        ("646T_L7", db_646, 646.00, 7, 6, 0, "oct8"),
        ("649T_L7", db_649, 649.00, 7, 6, 5, "oct8"),
        ("649T_L7", db_649, 649.00, 7, 6, 5, "4q_2and"),
        ("649T_L7", db_649, 649.00, 7, 6, 0, "4q_2and"),
        ("664T_L7", db_664, 664.50, 7, 6, 5, "oct8"),
        ("664T_L7", db_664, 664.50, 7, 6, 0, "4q_2and"),
        # L=6 champion (630.50 T!)
        ("630T_L6", db_630, 630.50, 6, 7, 5, "oct8"),
        ("630T_L6", db_630, 630.50, 6, 7, 5, "4q_2and"),
        ("630T_L6", db_630, 630.50, 6, 7, 0, "4q_2and"),
    ]

    results = []
    for tag_f, db, fT, L, k15, k16, ct in tests:
        p = db["p"].astype(np.int64); hn = 1 << (20 - L - 1)
        H_tot, info = build_tight_curve(L, 6, k15, k16, ct, bank[ct])
        if int((2 * p + 2 * H_tot[(p >> L) + hn]).max()) > 1048574:
            for sh in (-2, -4, -6):
                H_tot, info = build_tight_curve(L, 6, k15, k16, ct, bank[ct], off_shift=sh)
                if int((2 * p + 2 * H_tot[(p >> L) + hn]).max()) <= 1048574:
                    break
        nm = f"{tag_f}_k16_{k16}_{ct}"
        r = full_physical_verify(nm, db, fT, L, H_tot, ref)
        if r is not None:
            r["curve_info"] = info
            r["cubic_spec"] = bank[ct]
            if L == 7:
                r["lift_7_2"] = check_lift_decodability(p, H_tot, L, c_bits=2)
                print(f"     LIFT(7+2): {r['lift_7_2']}", flush=True)
            np.save(HERE / f"H_{nm}.npy", H_tot)
            results.append(r)

    (HERE / "tight_curves_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s. {len(results)} / {len(tests)} PASSED FULL 3.13M PHYSICAL TAPS!!", flush=True)


if __name__ == "__main__":
    main()
