# SPDX-License-Identifier: Apache-2.0
"""Use HiGHS MILP to find EXACT L_inf-optimal integer coefficients for:
  1. 2-piece quadratic cubic (2, 3, 4, 5 ANDs) in U-units, P-units, and step2-in-P units!
  2. Pure 0-AND Walsh-Hadamard cubic (s<=8, 9, 10, 11) in U-units!
  3. Signed-absorbed 0-AND quadratic+cubic!
Then screen ALL MILP-optimal curves combined with shortened/bit-dropped folded squares
(L=6, 7, 8; D=16h, 15, 14, 13; P[0] untouched!) on p0_base, j6_1, and j6_1_j17!
"""
import os, sys, json, math, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import explore_short as E
import test_centered as T
import full_domain_verify as FD
from verify_a1_pass import binom_cubic_a1_m6_7bit
from short_parity import apply, objective, N, S
from screen_v2 import z_bits, folded_square_trunc, eval_relaxed_lp
from screen_v3_comprehensive import div1_param, div2_std

def solve_milp_linf(X, y, step=1, time_limit=5.0):
    """Find integer weights w (multiplied by `step`) minimizing max |X @ (step*w) - y|."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    # Deduplicate identical rows of X keeping min/max of y for each unique feature vector!
    # That shrinks 16k rows to 32..256 unique rows -> MILP solves to PROVEN OPTIMALITY in 0.02s!
    keys = [tuple(row.tolist()) for row in X.astype(np.int64)]
    buckets = {}
    for k, val in zip(keys, y):
        if k not in buckets:
            buckets[k] = [val, val]
        else:
            if val < buckets[k][0]: buckets[k][0] = val
            if val > buckets[k][1]: buckets[k][1] = val
    Xu = np.array(list(buckets.keys()), dtype=np.float64) * float(step)
    ylo = np.array([v[0] for v in buckets.values()], dtype=np.float64)
    yhi = np.array([v[1] for v in buckets.values()], dtype=np.float64)
    m, nf = Xu.shape
    # Variables: w[0..nf-1] (integers), eps (continuous >= 0)
    # Constraints: Xu @ w - eps <= ylo  ->  wait: we want |Xu @ w - y| <= eps for ALL y in [ylo, yhi]
    # i.e. Xu @ w - eps <= ylo  AND  -Xu @ w - eps <= -yhi!
    # Wait: if Xu@w <= ylo + eps and Xu@w >= yhi - eps, then for all y in [ylo, yhi],
    # Xu@w - y <= Xu@w - ylo <= eps and y - Xu@w <= yhi - Xu@w <= eps! EXACT!!
    c = np.zeros(nf + 1); c[-1] = 1.0
    A1 = np.column_stack([Xu, -np.ones(m)])
    A2 = np.column_stack([-Xu, -np.ones(m)])
    A = np.vstack([A1, A2])
    ub = np.r_[ylo, -yhi]
    lb = np.full(2 * m, -np.inf)
    integrality = np.ones(nf + 1); integrality[-1] = 0
    bounds = Bounds(np.r_[np.full(nf, -64.0), 0.0], np.r_[np.full(nf, 64.0), np.inf])
    res = milp(c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, lb, ub),
               options=dict(time_limit=time_limit))
    assert res.success, res.message
    w_int = np.rint(res.x[:-1]).astype(np.int64) * step
    return w_int, float(res.x[-1])

def build_milp_cubics():
    """Synthesize MILP-optimal integer cubics on legal |t| <= 1/128.5!"""
    t_grid = np.arange(-8192, 8192, dtype=np.int64)
    tf = (2.0 * t_grid + 1.0) * (2.0 ** (6 - 27))
    leg = np.abs(tf) <= 1.0 / 128.5
    u = np.abs(tf)
    c3_mag = (1 << 27) * (u ** 3)  # unsigned odd cubic in U units (in [0, 62.5])
    c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))  # full cubic+quartic+... in U
    Zg = z_bits(t_grid, 14)
    z1 = Zg[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 8)]  # m[1]..m[7]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]

    results = {}
    print("=== MILP-OPTIMAL ZERO-LUT CUBIC SYNTHESIS (proven L_inf optimal!) ===")

    # Family A: 2-piece separate MILP on m1=0 and m1=1, using ONLY k ANDs among (m2..m6)!
    # Notice: m1=0 and m1=1 BOTH use the SAME k ANDs (computed ONCE on ancillas, selected by m1!)
    a = m2 & m3; b = m2 & m4; cc = m2 & m5; dd = m3 & m4; ee = m2 & m6; ff = m3 & m5
    for name, ands, lin_list, step in [
        ("2p_2and_U",   [a, b],             [m2, m3, m4, m5, m6], 1),
        ("2p_3and_U",   [a, b, cc],         [m2, m3, m4, m5, m6], 1),
        ("2p_4and_U",   [a, b, cc, dd],     [m2, m3, m4, m5, m6], 1),
        ("2p_5and_U",   [a, b, cc, dd, ee], [m2, m3, m4, m5, m6], 1),
        ("2p_6and_U",   [a, b, cc, dd, ee, ff], [m2, m3, m4, m5, m6], 1),
        ("2p_4and_P",   [a, b, cc, dd],     [m2, m3, m4, m5],     2),  # even U = integer in P!
        ("2p_4and_s2P", [a, b, cc, dd],     [m2, m3, m4, m5],     4),  # mult of 4 U = even in P!
        # Also test 3-AND with m1-gated? Wait: m1*(lin) is just 1 controlled add or mux!
        # What about ZERO m1-split (SINGLE formula on m1..m6 with ONLY 4-6 ANDs: m1&m2, m1&m3, m1&m4, m1&m5, m2&m3, m2&m4)?!
    ]:
        X = np.column_stack([np.ones(len(t_grid), dtype=np.int64)] + lin_list + ands)
        # Fit on m1==0 and m1==1 separately (for legal t >= 0, which covers both signs by symmetry):
        m_leg0 = leg & (m1 == 0) & (t_grid >= 0)
        m_leg1 = leg & (m1 == 1) & (t_grid >= 0)
        w0, e0 = solve_milp_linf(X[m_leg0], c3_mag[m_leg0], step=step)
        w1, e1 = solve_milp_linf(X[m_leg1], c3_mag[m_leg1], step=step)
        mag = np.where(m1 == 1, X @ w1, X @ w0)
        # Add optional quartic c4 = step * (m1 & m2) if step==1? No, check pure odd first, then +quartic!
        val_odd = np.minimum(sgn * mag, 60)
        # Also check with tiny quartic (m1 & m2 & m3) or (m1 & m2) -> 0.5*x^4 is in [0, 0.5], wait: on step=1, +1 at top 1/4!
        err_odd = val_odd[leg] - c34_ex[leg]
        print(f"  {name:16s} | e0={e0:.2f} e1={e1:.2f} | full_err=[{err_odd.min():+5.2f},{err_odd.max():+5.2f}] span={np.ptp(err_odd):4.2f} std={err_odd.std():.3f}")
        print(f"     w0={w0.tolist()}  w1={w1.tolist()}")
        results[name] = (val_odd, w0.tolist(), w1.tolist())

    # Family B: NO m1-branch at all! Pure degree-2 polynomial in (m1..m6) with ONLY k ANDs (ZERO mux on m1!!):
    # Wait: u^3 on [0,1] using {1, m1..m6} + pairs (m1&m2, m1&m3, m1&m4, m1&m5, m1&m6, m2&m3, m2&m4, ...)!
    # Notice: m1 & m_k is ONLY 1 AND each, and NO controlled add on m1!
    for name, pairs, step in [
        ("flat_4and_U",  [m1&m2, m1&m3, m1&m4, m2&m3], 1),
        ("flat_5and_U",  [m1&m2, m1&m3, m1&m4, m1&m5, m2&m3], 1),
        ("flat_6and_U",  [m1&m2, m1&m3, m1&m4, m1&m5, m2&m3, m1&m2&m3], 1),
        ("flat_7and_U",  [m1&m2, m1&m3, m1&m4, m1&m5, m2&m3, m1&m2&m3, m1&m2&m4], 1),
        ("flat_8and_U",  [m1&m2, m1&m3, m1&m4, m1&m5, m1&m6, m2&m3, m1&m2&m3, m1&m2&m4], 1),
    ]:
        X = np.column_stack([np.ones(len(t_grid), dtype=np.int64), m1, m2, m3, m4, m5, m6] + pairs)
        m_pos = leg & (t_grid >= 0)
        w, e = solve_milp_linf(X[m_pos], c3_mag[m_pos], step=step)
        val = np.minimum(sgn * (X @ w), 60)
        err = val[leg] - c34_ex[leg]
        print(f"  {name:16s} | e={e:.2f} | full_err=[{err.min():+5.2f},{err.max():+5.2f}] span={np.ptp(err):4.2f} std={err.std():.3f}")
        print(f"     w={w.tolist()}")
        results[name] = (val, w.tolist())

    # Family C: PURE 0-AND WALSH-HADAMARD MILP (exact integer U-weights!)
    # Uses ONLY Z_k and Z_i^Z_j^Z_k (ZERO AND GATES!!)!
    w_cols = []; w_names = []
    for i in range(1, 8):
        w_cols.append(1 - 2 * Zg[i]); w_names.append(f"x{i}")
    for i in range(1, 8):
        for j in range(i + 1, 8):
            for kk in range(j + 1, 8):
                if i + j + kk <= 11:
                    w_cols.append(1 - 2 * (Zg[i] ^ Zg[j] ^ Zg[kk])); w_names.append(f"x{i}{j}{kk}")
    W_all = np.column_stack(w_cols)
    # Note: 1 - 2*b takes values +-1; to allow ANY integer U-weight on b (not just even!), use b = Z_S directly + constant!
    b_cols = [np.ones(len(t_grid), dtype=np.int64)]
    b_names = ["1"]
    for i in range(1, 8):
        b_cols.append(Zg[i]); b_names.append(f"Z{i}")
    for i in range(1, 8):
        for j in range(i + 1, 8):
            for kk in range(j + 1, 8):
                if i + j + kk <= 11:
                    b_cols.append(Zg[i] ^ Zg[j] ^ Zg[kk]); b_names.append(f"Z{i}{j}{kk}")
    B_all = np.column_stack(b_cols)
    for max_s in (8, 9, 10):
        keep = [0] + [ii for ii, nm in enumerate(b_names[1:], 1)
                      if len(nm) == 2 or sum(int(ch) for ch in nm[1:]) <= max_s]
        w, e = solve_milp_linf(B_all[leg][:, keep], c34_ex[leg], step=1, time_limit=8.0)
        val = np.minimum(B_all[:, keep] @ w, 60)
        err = val[leg] - c34_ex[leg]
        nz = [(b_names[keep[ii]], int(w[ii])) for ii in range(len(keep)) if w[ii] != 0]
        print(f"  Walsh_MILP_s{max_s:2d}   | e={e:.2f} | full_err=[{err.min():+5.2f},{err.max():+5.2f}] span={np.ptp(err):4.2f} std={err.std():.3f} ({len(nz)-1} terms)")
        print(f"     weights={nz}")
        results[f"walsh_milp_s{max_s}"] = (val, nz)

    return results

def main():
    t0 = time.perf_counter()
    cache_path = HERE / "milp_cubics_cache.npz"
    if "--fit" in sys.argv or not cache_path.exists():
        cubics = build_milp_cubics()
        np.savez(cache_path, **{k: v[0] for k, v in cubics.items()})
        meta = {k: v[1:] for k, v in cubics.items()}
        (HERE / "milp_cubics_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        if "--fit" in sys.argv and "--screen" not in sys.argv:
            print(f"Saved {cache_path} in {time.perf_counter()-t0:.2f}s")
            return
    data_npz = np.load(cache_path)
    cubics = {k: (data_npz[k],) for k in data_npz.files}

    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    sn0 = specs[0]["small_n"]
    base_delta = specs[0]["lp"]["delta"]

    # Build hard 104k probe:
    p_all = p0["p"].astype(np.int64); q_all = p0["q"].astype(np.int64); k_all = p0["k"].astype(np.int64)
    xs_all = np.arange(1, N + 1, dtype=np.int64)
    n_all = np.empty(N, dtype=np.int64); n_all[3:] = xs_all[3:] << (2 * k_all[3:])
    for i in range(3): n_all[i] = sn0[i]
    c_all = (2 * q_all + 1) * 8.0
    t_all = (c_all - np.sqrt(n_all.astype(np.float64))) / c_all
    dp2_all = 2.0 * (p_all - (1 << 26) * t_all)
    idx = np.unique(np.concatenate([
        np.arange(0, 2048, dtype=np.int64),
        np.argpartition(dp2_all, 15000)[:15000],
        np.argpartition(-dp2_all, 15000)[:15000],
        np.argpartition(-np.abs(p_all), 15000)[:15000],
        np.arange(0, N, 53, dtype=np.int64),
    ]))
    xs_p = idx + 1
    ref = base["ref"][idx]; tol = base["tol"][idx]
    q = q_all[idx]; k = k_all[idx]
    u_ex = (1 << 27) * (c_all[idx] / np.sqrt(n_all[idx].astype(np.float64)) - 1.0)

    kp, np_, qp, drp = FD.norm_root_full_m(xs_p, 6, small_n=sn0)
    p_variants = {"p0_base": p_all[idx]}
    for nm, j6, j7, tm in [("j6_1", "1", "s", "adapt"), ("j6_2s", "2s", "s", "adapt"), ("j6_1_j17", "1", "s", "adapt_j17")]:
        s1, _, w1 = div1_param(qp, drp, j6, j7, tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = div2_std(qp, D, F=1)
        P_v = -(z2[1] << 19)
        for jj in range(2, 21): P_v += (1 - z2[jj]) << (20 - jj)
        P_v ^= np.where(kp <= 7, 0, kp - 7)
        p_variants[nm] = P_v

    for pv_name in ["p0_base", "j6_2s", "j6_1", "j6_1_j17"]:
        p = p_variants[pv_name]
        f_needed = u_ex - 2.0 * p
        print("\n" + "=" * 120)
        print(f"=== MILP-OPTIMAL CURVES ON [{pv_name}] (104k hard probe, exact U[0] CNOT relaxation) ===")
        print(f"{'Candidate':48s} | ub | {'M_fix(U0=0)':12s} | {'M_rel(CNOT)':12s} | {'mand/neg':10s} | {'C_ph_rel':8s}")
        print("-" * 120)

        def test_one(name, f_raw, step4=False):
            est = int(round(float(np.median(f_needed - f_raw))))
            ubs = list(range(est - 1, est + 3))
            best = (-1e30, (ubs[0], -1e18, -1e18, (999999, 999999)))
            for ub in ubs:
                fe = ((f_raw + ub + 2) & ~3) if step4 else ((f_raw + ub) & ~1)
                mf, mr, mi = eval_relaxed_lp(q, k, p, fe, ref, tol, base_delta)
                if mr > best[0]:
                    best = (mr, (ub, mf, mr, mi))
            ub, mf, mr, mi = best[1]
            ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
            print(f"{name:48s} | {ub:+2d} | {mf:12.0f} | {mr:12.0f} | {mi[0]:4d}/{mi[1]:<5d} | {ph}", flush=True)

        T6 = p >> 6; Z6 = z_bits(T6, 14)
        idx6 = T6 + 8192
        sq16h, _, _ = folded_square_trunc(Z6, 14, 15, 16, keep_half=True)
        sq15, _, _ = folded_square_trunc(Z6, 14, 15, 15, keep_half=False)
        sq15_i6, _, _ = folded_square_trunc(Z6, 14, 15, 15, max_i=6, keep_half=False)
        sq15_k67, _, _ = folded_square_trunc(Z6, 14, 15, 15, max_i=7, keep_half=False, custom_drop=[(6,8),(6,9),(7,8)])
        sq14_i6, _, _ = folded_square_trunc(Z6, 14, 15, 14, max_i=6, keep_half=False)
        sq14_k67, _, _ = folded_square_trunc(Z6, 14, 15, 14, max_i=6, keep_half=False, custom_drop=[(6,8)])

        c4 = cubics["2p_4and_U"][0][idx6]
        c3 = cubics["2p_3and_U"][0][idx6]
        c2 = cubics["2p_2and_U"][0][idx6]
        c4p = cubics["2p_4and_P"][0][idx6]
        cf6 = cubics["flat_6and_U"][0][idx6]
        cf7 = cubics["flat_7and_U"][0][idx6]
        cw9 = cubics["walsh_milp_s9"][0][idx6]
        cw10 = cubics["walsh_milp_s10"][0][idx6]

        test_one("1. L=6 S_D16h + 2p_4and_U (MILP)", sq16h + c4)
        test_one("2. L=6 S_D16h + 2p_3and_U (MILP)", sq16h + c3)
        test_one("3. L=6 S_D16h + 2p_2and_U (MILP)", sq16h + c2)
        test_one("4. L=6 S_D16h + 2p_4and_P (MILP, intP)", sq16h + c4p)
        test_one("5. L=6 S_D16h + flat_6and_U (no m1-mux!)", sq16h + cf6)
        test_one("6. L=6 S_D16h + flat_7and_U (no m1-mux!)", sq16h + cf7)
        test_one("7. L=6 S_D16h + Walsh_MILP_s9 (0 AND!)", sq16h + cw9)
        test_one("8. L=6 S_D16h + Walsh_MILP_s10 (0 AND!)", sq16h + cw10)

        # Shortened squares with best MILP 4-AND cubic!
        test_one("9. L=6 S_D15(no-h) + 2p_4and_U", sq15 + c4)
        test_one("10. L=6 S_D15(i<=6,no-h) + 2p_4and_U", sq15_i6 + c4)
        test_one("11. L=6 S_D15(i<=5+(6,7)) + 2p_4and_U", sq15_k67 + c4)
        test_one("12. L=6 S_D14(0maj,6r) + 2p_4and_U", sq14_i6 + c4)
        test_one("13. L=6 S_D14(0maj,6r) + 2p_4and_P (all intP)", sq14_i6 + c4p)
        test_one("14. L=6 S_D14(0maj,5r+(6,7)) + 2p_4and_P", sq14_k67 + c4p)
        test_one("15. L=6 S_D16h+2p_4and -> P[0] FREE (step4U)", sq16h + c4, step4=True)
        test_one("16. L=6 S_D15(i<=6)+2p_4and -> P[0] FREE!", sq15_i6 + c4, step4=True)
        test_one("17. L=6 S_D14(0maj)+2p_4and -> P[0] FREE!", sq14_i6 + c4, step4=True)

        # L=7 (B=13, 13-bit T, 4-bit high!)
        T7 = p >> 7; Z7 = z_bits(T7, 13)
        # Note: T7*2 has same top 13 bits as T6, so index (T7*2 + 8192) gives exact same top-6-bit cubic!
        idx7 = np.clip(T7 * 2 + 8192, 0, 16383)
        sq7_16h, _, _ = folded_square_trunc(Z7, 13, 13, 16, keep_half=True)
        sq7_15, _, _ = folded_square_trunc(Z7, 13, 13, 15, keep_half=False)
        sq7_15_i6, _, _ = folded_square_trunc(Z7, 13, 13, 15, max_i=6, keep_half=False)
        sq7_14_i6, _, _ = folded_square_trunc(Z7, 13, 13, 14, max_i=6, keep_half=False)
        c7_4 = cubics["2p_4and_U"][0][idx7]
        c7_4p = cubics["2p_4and_P"][0][idx7]
        c7_w10 = cubics["walsh_milp_s10"][0][idx7]
        test_one("18. L=7 B=13 S_D16h + 2p_4and_U", sq7_16h + c7_4)
        test_one("19. L=7 B=13 S_D15(no-h) + 2p_4and_U", sq7_15 + c7_4)
        test_one("20. L=7 B=13 S_D15(i<=6) + 2p_4and_U", sq7_15_i6 + c7_4)
        test_one("21. L=7 B=13 S_D14(0maj) + 2p_4and_P", sq7_14_i6 + c7_4p)
        test_one("22. L=7 B=13 S_D15(no-h)+2p4a -> P[0] FREE!", sq7_15 + c7_4, step4=True)
        test_one("23. L=7 B=13 S_D16h+2p4a -> P[0] FREE!", sq7_16h + c7_4, step4=True)
        test_one("24. L=7 B=13 S_D15(no-h) + Walsh_s10 (0 AND)", sq7_15 + c7_w10)

        # L=8 (B=12, EXACT fusion36 width!)
        T8 = p >> 8; Z8 = z_bits(T8, 12)
        idx8 = np.clip(T8 * 4 + 8192, 0, 16383)
        sq8_16h, _, _ = folded_square_trunc(Z8, 12, 11, 16, keep_half=True)
        sq8_15_i6, _, _ = folded_square_trunc(Z8, 12, 11, 15, max_i=6, keep_half=False)
        c8_4 = cubics["2p_4and_U"][0][idx8]
        p7 = (p >> 7) & 1
        m1_8 = 1 - (Z8[1] ^ Z8[2]); m2_8 = 1 - (Z8[1] ^ Z8[3]); sgn8 = 1 - 2 * Z8[1]
        cr8_1b = sgn8 * (2 * m1_8 + m2_8) * (2 * p7 - 1)
        test_one("25. L=8 B=12 S_D16h + 2p_4and_U (NO cross)", sq8_16h + c8_4)
        test_one("26. L=8 B=12 S_D16h + 2p_4and + 1b_cross(p7)", sq8_16h + c8_4 + cr8_1b)
        test_one("27. L=8 B=12 S_D15(i<=6) + 2p_4and + 1b_cross", sq8_15_i6 + c8_4 + cr8_1b)

    print(f"\nDone in {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
