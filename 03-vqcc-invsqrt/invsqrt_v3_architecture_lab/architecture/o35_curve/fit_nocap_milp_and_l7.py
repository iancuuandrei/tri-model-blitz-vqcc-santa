# SPDX-License-Identifier: Apache-2.0
"""1. Exact MILP synthesis of zero-cap 4q & 4qP (even-in-U!) cubics (2-AND, 1-AND, 0-AND).
2. Exact H and C distribution analysis for L=7 (H >= 0 and C <= 31 check!) on p_j6_1.npy.
"""
import os, sys, json, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

from screen_v2 import z_bits, folded_square_trunc

def fit_4q_milp(even_u=False, n_and=2, max_val=60, include_q0_m3=False):
    """Exact MILP fitting c3(q, m3..m7) on legal T in [0, 8128] minimizing max |c3 - c3_true|!
    When even_u=True, fits magP (integer) with c3 = 2 * magP, max(magP) <= max_val // 2!
    When even_u=False, fits magU (integer) with c3 = magU, max(magU) <= max_val!
    Notice: since c3 is odd-symmetric (c3(-1-T) = -c3(T)), fitting T in [0, 8128] fits ALL [-8129, 8128]!
    Wait: check exact symmetry of z_bits!
      For T >= 0: z1=0, m_k = 1 - ((~T) >> (14 - (k+1)) & 1) = (T >> (13 - k)) & 1!
      For T < 0:  z1=1, m_k = (~T >> (13 - k)) & 1 = (-1 - T >> (13 - k)) & 1!
      And t_mid(T) = (T + 0.5) / 2^20 -> t_mid(-1 - T) = -(T + 0.5) / 2^20 = -t_mid(T)!!
      SO ODD SYMMETRY IS 100% EXACT!!
    """
    # Exact 7-bit bins: (q in 0..3, m3..m7 in 0..31) -> 128 bins!
    # For each bin b = 32*q + w (0..127), T ranges over [64*b, 64*b + 63] clipped to <= 8128!
    scale = 2.0 if even_u else 1.0
    cap_int = max_val // 2 if even_u else max_val

    # Features per quarter q in {1, 2, 3} (and optionally q=0):
    # Base features: [1, m3, m4, m5, m6, m7] + (p34 if n_and>=1) + (p35 if n_and>=2)
    fnames = ["1", "m3", "m4", "m5", "m6", "m7"]
    if n_and >= 1: fnames.append("p34")
    if n_and >= 2: fnames.append("p35")
    nf = len(fnames)

    # Fit each quarter INDEPENDENTLY (exact global optimum in 50ms!!)!
    # Wait: share the same delta? Each quarter's L_inf error is independent, EXCEPT we can also allow a tiny shared offset?
    # No, minimizing max |scale * mag(b) - c3_true(T)| independently per quarter IS the exact global minimax!
    out = {}
    worst_err = 0.0
    for q in range(4):
        if q == 0 and not include_q0_m3:
            # mag = 0 -> max error on T in [0, 2047] is (2047.5 / 2^20)^3 * 2^27 = 1.0!
            out[0] = {k: 0 for k in fnames}
            worst_err = max(worst_err, 1.0)
            continue
        rows = []
        lo_t = []
        hi_t = []
        for w in range(32):
            b = 32 * q + w
            t0 = 64 * b
            t1 = min(64 * b + 63, 8128)
            if t0 > 8128:
                continue
            m3 = (w >> 4) & 1; m4 = (w >> 3) & 1; m5 = (w >> 2) & 1; m6 = (w >> 1) & 1; m7 = w & 1
            feat = [1, m3, m4, m5, m6, m7]
            if n_and >= 1: feat.append(m3 & m4)
            if n_and >= 2: feat.append(m3 & m5)
            rows.append(feat)
            # Exact c3_true at endpoints of this bin:
            v_lo = (1 << 27) * (((t0 + 0.5) / (1 << 20)) ** 3)
            v_hi = (1 << 27) * (((t1 + 0.5) / (1 << 20)) ** 3)
            lo_t.append(v_lo)
            hi_t.append(v_hi)
        X = np.array(rows, dtype=np.float64)
        lo_t = np.array(lo_t)
        hi_t = np.array(hi_t)
        # Variables: [c_0..c_{nf-1} (int), eps (cont)]
        # Constraints:
        #   scale * X @ c - eps <= lo_t  (wait: upper err: scale*X@c - v_lo <= eps!)
        #  -scale * X @ c - eps <= -hi_t (lower err: v_hi - scale*X@c <= eps!)
        #   X @ c <= cap_int  (and >= 0!)
        n_bins = len(rows)
        A_list = []; lb_list = []; ub_list = []
        # scale * X @ c - eps <= lo_t
        A1 = np.column_stack([scale * X, -np.ones(n_bins)])
        A_list.append(A1); lb_list.append(np.full(n_bins, -np.inf)); ub_list.append(lo_t)
        # -scale * X @ c - eps <= -hi_t  <=>  scale * X @ c + eps >= hi_t
        A2 = np.column_stack([scale * X, np.ones(n_bins)])
        A_list.append(A2); lb_list.append(hi_t); ub_list.append(np.full(n_bins, np.inf))
        # 0 <= X @ c <= cap_int
        A3 = np.column_stack([X, np.zeros(n_bins)])
        A_list.append(A3); lb_list.append(np.zeros(n_bins)); ub_list.append(np.full(n_bins, cap_int))

        A = np.vstack(A_list)
        lb = np.concatenate(lb_list)
        ub = np.concatenate(ub_list)
        obj = np.zeros(nf + 1); obj[-1] = 1.0
        # Slight tie-breaker for smaller coefficients (simpler hardware!)
        integrality = np.ones(nf + 1); integrality[-1] = 0
        # For q=0 if include_q0_m3: only allow m3 (zero everything else)
        var_lo = np.full(nf + 1, -2.0); var_hi = np.full(nf + 1, 40.0)
        var_lo[-1] = 0.0; var_hi[-1] = 20.0
        if q == 0:
            for idx_f in range(nf):
                if fnames[idx_f] != "m3":
                    var_lo[idx_f] = 0.0; var_hi[idx_f] = 0.0
                else:
                    var_lo[idx_f] = 0.0; var_hi[idx_f] = 1.0
        else:
            # Non-negative weights for hardware simplicity!
            var_lo[:nf] = 0.0
            if even_u:
                var_hi[nf - 1] = 4.0
        res = milp(obj, integrality=integrality, bounds=Bounds(var_lo, var_hi), constraints=LinearConstraint(A, lb, ub))
        assert res.success, f"MILP failed for q={q}"
        c_int = np.rint(res.x[:nf]).astype(int)
        eps = float(res.x[-1])
        worst_err = max(worst_err, eps)
        out[q] = {fnames[i]: int(c_int[i]) for i in range(nf)}
    return out, worst_err

print("=== EXACT ZERO-CAP MILP CUBICS (max_c <= 60 AUTOMATICALLY!) ===")
specs_out = {}
for name, even_u, n_and, max_val, q0 in [
    ("4q_2and_nocap60",   False, 2, 60, False),
    ("4q_2and_nocap62",   False, 2, 62, False),
    ("4q_1and_nocap60",   False, 1, 60, False),
    ("4q_lin_nocap60",    False, 0, 60, False),
    ("4qP_2and_nocap60",  True,  2, 60, False),
    ("4qP_1and_nocap60",  True,  1, 60, False),
    ("4qP_lin_nocap60",   True,  0, 60, False),
]:
    sol, err = fit_4q_milp(even_u=even_u, n_and=n_and, max_val=max_val, include_q0_m3=q0)
    print(f"\n  {name:18s} | max |err| = {err:.3f} U (span <= {2*err:.3f} U) | even_u={even_u} n_and={n_and} cap<={max_val}")
    for q in (1, 2, 3):
        nz = {k: v for k, v in sol[q].items() if v != 0}
        print(f"    q={q}: {nz}")
    specs_out[name] = dict(even_u=even_u, n_and=n_and, max_val=max_val, max_err=err, quarters=sol)

(HERE / "milp_nocap_cubics.json").write_text(json.dumps(specs_out, indent=2) + "\n")

# 2. Exact L=7 H and C distribution on ALL 3,133,452 real p_j6_1.npy inputs!
print("\n=== L=7 REAL-DOMAIN H & C DISTRIBUTION ON ALL 3,133,452 j6_1 INPUTS ===")
db = np.load(HERE / "p_j6_1.npy", mmap_mode="r")
p_all = db["p"].astype(np.int64)
L = 7; B = 13; half_n = 1 << 12; so = 27 - 14
t_grid = np.arange(-half_n, half_n, dtype=np.int64)
Z = z_bits(t_grid, B)
sq, ni, nh = folded_square_trunc(Z, B, so, 16, max_i=7, keep_half=True)
# Eval 4q_2and_nocap60 on Z:
z1 = Z[1]; sgn = 1 - 2 * z1
m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
q_idx = 2 * m[1] + m[2]; p34 = m[3] & m[4]; p35 = m[3] & m[5]
def eval_sol(sol, even_u):
    mag = np.zeros_like(z1)
    for qv in (1, 2, 3):
        d = sol[qv]
        expr = (d["1"] + d["m3"]*m[3] + d["m4"]*m[4] + d["m5"]*m[5] + d["m6"]*m[6] + d["m7"]*m[7]
                + d.get("p34", 0)*p34 + d.get("p35", 0)*p35)
        mag = np.where(q_idx == qv, expr, mag)
    return (2 if even_u else 1) * sgn * mag

c3_60 = eval_sol(specs_out["4q_2and_nocap60"]["quarters"], False)
c3_P = eval_sol(specs_out["4qP_2and_nocap60"]["quarters"], True)
T_all = p_all >> 7
lo_all = p_all & 127
for lbl, c3 in [("4q_2and_nocap60", c3_60), ("4qP_2and_nocap60", c3_P)]:
    for ub in (-1, 0, 1, 2):
        f_even = (sq + c3 + ub) & ~1
        H = f_even >> 1
        H_real = H[T_all + half_n]
        C_real = (lo_all + H_real) >> 7
        U_max = int((2 * p_all + f_even[T_all + half_n]).max())
        n_h_neg = int(np.sum(H_real < 0))
        n_c32 = int(np.sum(C_real >= 32))
        n_c_neg = int(np.sum(C_real < 0))
        max_T_c32 = int(T_all[C_real >= 32].min()) if n_c32 else -1
        print(f"  {lbl:17s} ub={ub:+d} | H_real=[{int(H_real.min()):+d}, {int(H_real.max())}] (H<0: {n_h_neg:5d}) | "
              f"C_real=[{int(C_real.min())}, {int(C_real.max())}] (C>=32: {n_c32:4d}, minT_c32={max_T_c32}) | U_even_max={U_max}")
