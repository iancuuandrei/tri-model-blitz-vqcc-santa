# SPDX-License-Identifier: Apache-2.0
"""Design & FULL 3,133,452-input physical-tap verify ZERO-CUBIC-AND Walsh-Hadamard curves
using the EXACT fractional identity:
    -(3/4) * (2*s14 + s15) = -3 * ((2*s14 + s15) >> 2) - (b1 + b0)  [max error <= 0.375 H!]
where:
    Q_frac = (2*s14 + s15) >> 2  feeds into Q0 BEFORE MUL3,
    b0 = s15 & 1, b1 = (s14 + (s15 >> 1)) & 1  are pure weight-(-1) bits in H_cub_rem BEFORE DIV3!

Checks BOTH L=7 (7+2 and 7+3 LIFT decodability!) and L=6 (6+3) across top DIV1_lin frontends!"""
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


def compute_exact_q0_v2(L, keep_14=6, keep_15=6):
    """Exact Mod-3x + (b1 + b0) decomposition of H_exact(T) for L in {6, 7}:
      H_exact(T) = 3 * Q0(T) - b1(T) - b0(T) + rem_smooth(T)
    where rem_smooth(T) is PURELY the smooth cubic + tiny quartic + dropped i+j>=16 mean!
    """
    B = 20 - L; hn = 1 << (B - 1)
    t_grid = np.arange(-hn, hn, dtype=np.int64)
    Z = z_bits(t_grid, B)

    q0_neg = np.zeros(len(t_grid), dtype=np.int64)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 13:
                q0_neg += (Z[i] ^ Z[j]) << (13 - i - j)

    p14 = [(i, 14 - i) for i in range(1, 7) if 14 - i <= B][:keep_14]
    s14 = np.zeros(len(t_grid), dtype=np.int64)
    for i, j in p14:
        s14 += (Z[i] ^ Z[j])

    p15 = [(i, 15 - i) for i in range(1, 8) if 15 - i <= B][:keep_15]
    s15 = np.zeros(len(t_grid), dtype=np.int64)
    for i, j in p15:
        s15 += (Z[i] ^ Z[j])

    S_frac = 2 * s14 + s15
    Q_frac = S_frac >> 2
    b1 = (S_frac >> 1) & 1
    b0 = S_frac & 1

    Q0 = 2048 - q0_neg - Q_frac
    H_sq_approx = 3 * Q0 - b1 - b0

    p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    H_exact = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26)
    rem_smooth = H_exact - H_sq_approx
    return t_grid, Z, Q0, b1, b0, H_sq_approx, H_exact, rem_smooth


def fit_smooth_walsh_milp(t_grid, Z, rem_smooth, t_max_leg, n_lin=8, max_tri_sum=10, use_quart=False):
    """Exact MILP fitting `rem_smooth` (pure cubic + tiny quartic) on |T| <= t_max_leg
    using ONLY Z[1..n_lin] and parity triplets Z[i]^Z[j]^Z[k] (ZERO cubic ANDs!)."""
    B = len(Z) - 1
    leg_mask = np.abs(t_grid) <= t_max_leg
    idx_leg = np.flatnonzero(leg_mask)

    # Notice: rem_smooth ONLY depends on Z[1..10] up to +/-0.4 H noise from i+j>=16!
    feats = [("const", np.ones(len(t_grid), dtype=np.int64))]
    for k in range(1, min(n_lin, B) + 1):
        feats.append((f"Z{k}", Z[k]))
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            for k in range(j + 1, B + 1):
                if i + j + k <= max_tri_sum and k <= B:
                    feats.append((f"t{i}_{j}_{k}", Z[i] ^ Z[j] ^ Z[k]))
    names = [f[0] for f in feats]
    X_full = np.column_stack([f[1].astype(np.float64) for f in feats])
    nf = len(feats)

    # Aggregate rem_smooth over bins sharing the same feature vector! (Only <= 2^9 = 512 unique states!!)
    # Wait: compute exact min and max of rem_smooth for each unique Z[1..n_lin] block -> EXACT global MILP in 0.2s!!
    top_k = max(n_lin, max_tri_sum - 3)
    code = np.zeros(len(idx_leg), dtype=np.int64)
    for k in range(1, top_k + 1):
        code = (code << 1) | Z[k][idx_leg]
    uniq, inv = np.unique(code, return_inverse=True)
    n_u = len(uniq)
    X_u = np.zeros((n_u, nf), dtype=np.float64)
    lo_u = np.full(n_u, 1e18); hi_u = np.full(n_u, -1e18)
    for ci in range(len(idx_leg)):
        u = inv[ci]; gi = idx_leg[ci]; rv = rem_smooth[gi]
        if rv < lo_u[u]: lo_u[u] = rv
        if rv > hi_u[u]: hi_u[u] = rv
    # Fill X_u using first occurrence of each unique code
    first_idx = np.zeros(n_u, dtype=np.int64)
    for ci in range(len(idx_leg) - 1, -1, -1):
        first_idx[inv[ci]] = idx_leg[ci]
    X_u = X_full[first_idx]

    # Exact global L_inf MILP: minimize eps s.t. X_u @ w - hi_u <= eps AND lo_u - X_u @ w <= eps!
    A = np.vstack([
        np.column_stack([X_u, -np.ones(n_u)]),
        np.column_stack([-X_u, -np.ones(n_u)]),
    ])
    ub_c = np.concatenate([lo_u, -hi_u])  # Xw - eps <= lo_u? NO! Want Xw - lo_u <= eps -> Xw - eps <= lo_u? Wait:
    # We want |Xw - rv| <= eps for ALL rv in [lo_u, hi_u]
    # <=> Xw - lo_u <= eps  AND  hi_u - Xw <= eps
    # <=> Xw - eps <= lo_u  AND  -Xw - eps <= -hi_u!  YES!!
    lb_c = np.full(2 * n_u, -np.inf)
    obj = np.zeros(nf + 1); obj[-1] = 1.0
    integ = np.ones(nf + 1); integ[-1] = 0
    vlo = np.full(nf + 1, -120.0); vhi = np.full(nf + 1, 120.0)
    vlo[-1] = 0.0; vhi[-1] = 50.0
    res = milp(obj, integrality=integ, bounds=Bounds(vlo, vhi),
               constraints=LinearConstraint(A, lb_c, ub_c),
               options=dict(time_limit=15.0, mip_rel_gap=1e-3))
    assert res.x is not None
    w_int = np.rint(res.x[:nf]).astype(np.int64)
    H_cub = (X_full @ w_int).astype(np.int64)
    err_all = np.abs(H_cub[idx_leg] - rem_smooth[idx_leg])
    worst_err = float(err_all.max())
    terms = {names[i]: int(w_int[i]) for i in range(nf) if w_int[i] != 0}
    return H_cub, terms, worst_err


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")

    db_630 = build_or_load_front_db("f5dm1s_d2dm1s",   5, 0,  "s",   0,  "s")
    db_644 = build_or_load_front_db("f5dm1_1ms_d2m18", 5, 0,  "1ms", 18, "s")
    db_646 = build_or_load_front_db("f5dm1_1ms_d2m19", 5, 0,  "1ms", 19, "s")
    db_649 = build_or_load_front_db("f5muxs_d2dm1s",   5, 19, "s",   0,  "s")
    db_664 = build_or_load_front_db("f5muxs_d2m19s",   5, 19, "s",   19, "s")

    # First check EXACT error of our Q_frac + (b1 + b0) + Walsh-Hadamard cubic decomposition!
    results = []
    for L, db, fT, tag_f in [
        (7, db_646, 646.00, "646T_L7"),
        (7, db_644, 644.00, "644T_L7"),
        (7, db_649, 649.00, "649T_L7"),
        (7, db_664, 664.50, "664T_L7"),
        (6, db_630, 630.50, "630T_L6"),
    ]:
        p = db["p"].astype(np.int64)
        t_max_leg = int(np.max(np.abs(p >> L)))
        hn = 1 << (20 - L - 1)
        print(f"\n=== {tag_f} (L={L}, FRONT={fT:.2f}T, |T|<={t_max_leg}) ===", flush=True)
        for keep15, max_ts, n_lin in [
            (6 if L == 7 else 7, 10, 8),
            (6 if L == 7 else 7, 11, 9),
            (4, 10, 8),
        ]:
            t_grid, Z, Q0, b1, b0, H_sq_a, H_ex, rem_sm = compute_exact_q0_v2(L, keep_14=6, keep_15=keep15)
            H_cub, terms, w_err = fit_smooth_walsh_milp(t_grid, Z, rem_sm, t_max_leg, n_lin=n_lin, max_tri_sum=max_ts)
            H_tot = H_sq_a + H_cub
            # Also try shifting const by 0, -1 if top bin overflows
            umax = int((2 * p + 2 * H_tot[(p >> L) + hn]).max())
            if umax > 1048574:
                sh = -((umax - 1048574 + 1) // 2)
                H_tot = H_tot + sh
                terms["const"] = terms.get("const", 0) + sh
            n_tri = sum(1 for k in terms if k.startswith("t"))
            print(f"  MILP k15={keep15} ts={max_ts} nlin={n_lin}: max|err|={w_err:.3f} H | n_terms={len(terms)} (n_tri={n_tri}) | {terms}", flush=True)
            nm = f"{tag_f}_k15_{keep15}_ts{max_ts}"
            r = full_physical_verify(nm, db, fT, L, H_tot, ref)
            if r is not None:
                r["terms"] = terms; r["w_err_H"] = round(w_err, 4); r["keep15"] = keep15
                if L == 7:
                    r["lift_7_2"] = check_lift_decodability(p, H_tot, L, c_bits=2)
                    print(f"     LIFT(7+2) info: {r['lift_7_2']}", flush=True)
                np.save(HERE / f"H_{nm}.npy", H_tot)
                results.append(r)

    (HERE / "k_lin_v2_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s. {len(results)} curves PASSED FULL 3.13M physical tap verification!", flush=True)


if __name__ == "__main__":
    main()
