# SPDX-License-Identifier: Apache-2.0
"""Screen v2: Proper U[0] CNOT-tap relaxation + exact error diagnostics for:
  A. Walsh-Hadamard ZERO-AND cubic (exact + minimax-weighted integer-in-P & U)
  B. Absorbed-cubic 1-piece (fixed Chebyshev!) & 2-piece (integer 3-4 ANDs!)
  C. Truncated folded squares (L=6,7,8; D=13..16; max_i=5,6,7)
  D. Bit-level integer 2-piece cubic merged with square
  E. Single-carry L=12 / L=11 / L=10 architectures (with cross-terms)
  F. DIV1 j6_1 and j6_2s rounding impact (comparing against baseline p0.npy)
"""
import os, sys, json, math, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np
from scipy.optimize import linprog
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
from check_div_rounding import div1_custom, div2_custom

def z_bits(t_val, B):
    Z = [None]
    Z.append((t_val < 0).astype(np.int64))
    for i in range(2, B + 1):
        Z.append(((~t_val) >> (B - i)) & 1)
    return Z

def folded_square_trunc(Z, B, shift_out, max_sum, max_i=None, keep_half=False, custom_drop=()):
    if max_i is None:
        max_i = B
    drop_set = set(custom_drop)
    top_exp = 2 * B + 2 - shift_out
    const_exact = ((1 << B) - 1) ** 2 / float(1 << shift_out)
    int_sum = np.zeros_like(Z[1])
    half_sum = np.zeros_like(Z[1])
    dropped_mean = 0.0
    ni = nh = 0
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            sh = top_exp - i - j
            if i <= max_i and (i + j) <= max_sum and (i, j) not in drop_set:
                if sh >= 0:
                    int_sum += (Z[i] ^ Z[j]) << sh
                    ni += 1
                elif sh == -1 and keep_half:
                    half_sum += (Z[i] ^ Z[j])
                    nh += 1
                else:
                    dropped_mean += 0.5 * (2.0 ** sh)
            else:
                dropped_mean += 0.5 * (2.0 ** sh)
    c0 = const_exact - dropped_mean + (0.25 if nh > 0 else 0.0)
    return int(round(c0)) - int_sum - (half_sum >> 1), ni, nh

def eval_relaxed_lp(q, k, p, f_even, ref, tol, base_delta):
    """Evaluate BOTH fixed U[0]=0 AND relaxed ideal U[0] in {0,1} (exact CNOT upper bound) on probe!
    Also returns # of mandatory decision rows where min(s0, s1) < lim."""
    u0 = np.clip(2 * p + (f_even & ~1), -(1 << 20), (1 << 20) - 2)
    u1 = u0 | 1
    y0, _ = E.main_m(q, u0, 6)
    y1, _ = E.main_m(q, u1, 6)
    w0 = T.obs_standard(y0, k)
    w1 = T.obs_standard(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref).view(np.int64)
    bits = np.arange(33, dtype=np.int64)

    # First check fixed w0 (no CNOT choice), then relaxed best-of-(w0, w1):
    def run_lp_pair(allow_choice):
        dd = np.asarray(base_delta, dtype=np.int64)
        for it in range(20):
            v0 = e0 + apply(w0, dd)
            v1 = e1 + apply(w1, dd)
            if allow_choice:
                y_lo = v1 < v0
                y_hi = v1 > v0
                ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))
            else:
                y_lo = np.zeros(len(tol), dtype=bool)
                y_hi = y_lo
                ui = tol - np.abs(v0)
            if it == 0:
                ix = np.argpartition(ui, min(len(tol) - 1, 500))[:500]
            else:
                if int(ui.min()) >= z_last - 40:
                    break
                ix = np.union1d(ix, np.argpartition(ui, min(len(tol) - 1, 250))[:250])
            wa = np.r_[np.where(y_lo[ix], w1[ix], w0[ix]), np.where(y_hi[ix], w1[ix], w0[ix])]
            A = ((wa[:, None] >> bits) & 1).astype(np.float64)
            A[len(ix):] *= -1.0
            A_ub = np.column_stack([A, np.ones(len(A))])
            b_ub = np.r_[
                (tol[ix] - np.where(y_lo[ix], e1[ix], e0[ix])) / S,
                (tol[ix] + np.where(y_hi[ix], e1[ix], e0[ix])) / S,
            ]
            res = linprog([0] * 33 + [-1], A_ub=A_ub, b_ub=b_ub, bounds=(None, None), options=dict(threads=1))
            if not res.success:
                return -1e18, (999999, 999999), None
            z = res.x * S
            z_last = float(z[-1])
            if z_last < -2e7:
                return z_last, (999999, 999999), None
            dd = np.rint(z[:-1]).astype(np.int64)
        s0 = tol - np.abs(e0 + apply(w0, dd))
        s1 = tol - np.abs(e1 + apply(w1, dd))
        if allow_choice:
            best_s = np.maximum(s0, s1)
            m = int(best_s.min())
            mand = int(np.sum(np.minimum(s0, s1) < m))
            mand0 = int(np.sum(np.minimum(s0, s1) < 0))
            return m, (mand, mand0), dd
        else:
            return int(s0.min()), (0, 0), dd

    m_fix, _, _ = run_lp_pair(False)
    m_rel, mand_info, _ = run_lp_pair(True)
    return m_fix, m_rel, mand_info

def main():
    t0 = time.perf_counter()
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    base_delta = specs[0]["lp"]["delta"]

    # First: pure mathematical accuracy check of ALL cubic replacements on the 16384 grid of T (L=6)!
    t_grid = np.arange(-8192, 8192, dtype=np.int64)
    tf = (2.0 * t_grid + 1.0) * (2.0 ** (6 - 27))  # t at cell centers
    # Limit to legal range |t| <= 1/129:
    leg = np.abs(tf) <= 1.0 / 128.5
    c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))  # exact cubic + quartic + higher in U!
    Zg = z_bits(t_grid, 14)

    print("=== PURE CUBIC+QUARTIC APPROXIMATION ACCURACY (in U ULPs, on legal |t|<=1/128.5) ===")
    c_b7 = np.minimum(binom_cubic_a1_m6_7bit(t_grid, 6), 60)
    print(f"  binom7_cap60           : err=[{(c_b7[leg]-c34_ex[leg]).min():+6.2f}, {(c_b7[leg]-c34_ex[leg]).max():+6.2f}] span={np.ptp(c_b7[leg]-c34_ex[leg]):5.2f} std={(c_b7[leg]-c34_ex[leg]).std():.3f}")

    # 1. Fixed Chebyshev 1-piece signed quadratic:
    s = np.where(t_grid < 0, -1.0, 1.0); u = np.abs(tf); d = 1.0 / 129.0
    c_cheb1 = (1 << 27) * (s * (1.5 * d * u * u - (9.0 / 16.0) * d * d * u + (1.0 / 32.0) * d ** 3) + 0.5 * u * u * d * d)
    print(f"  Cheb 1-piece (0 AND!)  : err=[{(c_cheb1[leg]-c34_ex[leg]).min():+6.2f}, {(c_cheb1[leg]-c34_ex[leg]).max():+6.2f}] span={np.ptp(c_cheb1[leg]-c34_ex[leg]):5.2f} std={(c_cheb1[leg]-c34_ex[leg]).std():.3f}")

    # 2. 2-piece quadratic (m1 = top mag bit):
    m1 = 1 - (Zg[1] ^ Zg[2])
    m2 = 1 - (Zg[1] ^ Zg[3])
    m3 = 1 - (Zg[1] ^ Zg[4])
    m4 = 1 - (Zg[1] ^ Zg[5])
    m5 = 1 - (Zg[1] ^ Zg[6])
    m6 = 1 - (Zg[1] ^ Zg[7])
    # Exact 2-piece in real v = 256*u - m1:
    v_ex = 256.0 * u - m1
    c_2p_ex = s * np.where(m1, 7.41 + 24.0 * v_ex + 32.0 * v_ex * v_ex, 8.0 * v_ex * v_ex - 0.59) + 0.5 * m1 * (v_ex ** 2)
    print(f"  2-piece real (m1)      : err=[{(c_2p_ex[leg]-c34_ex[leg]).min():+6.2f}, {(c_2p_ex[leg]-c34_ex[leg]).max():+6.2f}] span={np.ptp(c_2p_ex[leg]-c34_ex[leg]):5.2f} std={(c_2p_ex[leg]-c34_ex[leg]).std():.3f}")

    # 2b. INTEGER 4-AND 2-piece cubic in P units (2*g3 in U):
    # v_4b = (8*m2 + 4*m3 + 2*m4 + m5 + 0.5) / 16
    # Wait: even simpler, compute (4*v)^2 = (2*m2 + m3 + 0.5*m4 + 0.25*m5)^2 directly with 4 ANDs!
    # In U units: 32*v^2 = 8*m2 + 2*m3 + 8*(m2&m3) + 4*(m2&m4) + 2*(m2&m5) + 2*(m3&m4) + 0.5*m4 + ...
    # On m1=0: 8*v^2 = 2*m2 + 0.5*m3 + 2*(m2&m3) + 1*(m2&m4)
    # Wait: let's write an EXACT tiny bit formula in P units (multiplied by 2 for U):
    # Let q4 = 2*m2 + 2*(m2&m3) + (m2&m4)  (in 0..5, only 2 ANDs: m2&m3, m2&m4!)
    # Check: 4*(q4) + ... let's fit optimal integer linear weights on {1, m1, m2..m6, m1&m2..m1&m5, m2&m3, m2&m4, m2&m5, m3&m4}!
    feats_2p = np.column_stack([
        np.ones(len(t_grid)),
        m1, m2, m3, m4, m5, m6,
        m1 & m2, m1 & m3, m1 & m4, m1 & m5,
        m2 & m3, m2 & m4, m3 & m4, m2 & m5,
        m1 & m2 & m3, m1 & m2 & m4,
    ])
    # Fit minimax (L_inf) to s * c34_ex (the unsigned cubic magnitude!) on leg!
    def fit_linf(X, y, mask):
        Xm = X[mask]; ym = y[mask]
        nf = Xm.shape[1]
        A = np.vstack([np.column_stack([Xm, -np.ones(len(ym))]),
                       np.column_stack([-Xm, -np.ones(len(ym))])])
        b = np.r_[ym, -ym]
        c_obj = np.zeros(nf + 1); c_obj[-1] = 1.0
        res = linprog(c_obj, A_ub=A, b_ub=b, bounds=(None, None), options=dict(threads=1))
        return res.x[:-1], res.x[-1]

    # Exact unsigned cubic (odd part):
    c3_odd = (1 << 27) * (u ** 3)
    w_all, e_all = fit_linf(feats_2p, c3_odd, leg)
    print(f"  2-piece Linf (17 feats): max_err={e_all:.3f} U-ULPs, weights={np.round(w_all, 2).tolist()}")
    # Now with ONLY 0-AND Walsh features (Z_1..Z_7 and triples Z_i^Z_j^Z_k)!
    w_cols = []; w_names = []
    for i in range(1, 8):
        w_cols.append(1 - 2 * Zg[i]); w_names.append(f"x{i}")
    for i in range(1, 8):
        for j in range(i + 1, 8):
            for kk in range(j + 1, 8):
                if i + j + kk <= 11:
                    w_cols.append(1 - 2 * (Zg[i] ^ Zg[j] ^ Zg[kk])); w_names.append(f"x{i}{j}{kk}")
    W_mat = np.column_stack(w_cols)
    # Check exact Walsh truncation errors:
    for max_s in (8, 9, 10, 11):
        keep = [idx for idx, nm in enumerate(w_names) if len(nm) == 2 or sum(int(ch) for ch in nm[1:]) <= max_s]
        # Exact theoretical Walsh weights:
        pred = np.zeros(len(t_grid), dtype=np.float64)
        for idx in keep:
            nm = w_names[idx]
            if len(nm) == 2:
                k1 = int(nm[1])
                pred += 64.0 * (2.0 ** (-k1) - 2.0 * (2.0 ** (-3 * k1))) * W_mat[:, idx]
            else:
                s3 = sum(int(ch) for ch in nm[1:])
                pred += 384.0 * (2.0 ** (-s3)) * W_mat[:, idx]
        err = pred[leg] - c34_ex[leg]
        # Also Linf fit on those exact same ZERO-AND Walsh features!
        ww, ee = fit_linf(W_mat[:, keep], c34_ex, leg)
        # Integer-rounded-in-P weights (even U weights -> 0.5*ww rounded to int -> 2*int in U? Wait: x_S = 1-2b has step 2*coeff!)
        # Note: coeff * (1 - 2*b) = coeff - 2*coeff*b. For bit weight to be integer in P (i.e. even in U), coeff must be integer!
        ww_intP = np.rint(ww)
        err_intP = (W_mat[leg][:, keep] @ ww_intP) - c34_ex[leg]
        print(f"  Walsh s<={max_s:2d} ({len(keep):2d} 0-AND): exact_err=[{err.min():+5.2f},{err.max():+5.2f}] | Linf={ee:.2f} | intP_err=[{err_intP.min():+5.2f},{err_intP.max():+5.2f}] span={np.ptp(err_intP):4.2f}")
        if max_s in (8, 9):
            print(f"      intP weights: {[(w_names[idx], int(ww_intP[ii])) for ii, idx in enumerate(keep) if ww_intP[ii] != 0]}")

    # Now run the PROPER U[0]-relaxed LP screen on our 104k hard probe!
    p_all = p0["p"].astype(np.int64); q_all = p0["q"].astype(np.int64); k_all = p0["k"].astype(np.int64)
    xs_all = np.arange(1, N + 1, dtype=np.int64)
    n_all = np.empty(N, dtype=np.int64); n_all[3:] = xs_all[3:] << (2 * k_all[3:])
    for i in range(3): n_all[i] = specs[0]["small_n"][i]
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
    p = p_all[idx]; q = q_all[idx]; k = k_all[idx]
    ref = base["ref"][idx]; tol = base["tol"][idx]
    u_ex = (1 << 27) * (c_all[idx] / np.sqrt(n_all[idx].astype(np.float64)) - 1.0)
    f_ex = u_ex - 2.0 * ((1 << 26) * t_all[idx])

    print("\n" + "=" * 125)
    print("=== PROPER U[0]-RELAXED LP SCREEN ON 104k HARD PROBE (p0.npy) ===")
    print(f"{'Candidate':44s} | ub | {'df_span':7s} | {'M_fix(U0=0)':12s} | {'M_rel(CNOT)':12s} | {'mand/neg':10s} | {'C_ph_rel':8s}")
    print("-" * 125)

    def test_one(name, f_raw, try_ubs=None):
        est = int(round(float(np.median(f_ex - f_raw)) + 1.0))
        if try_ubs is None:
            # Make sure we test both parities of shift before & ~1
            try_ubs = [est - 1, est, est + 1, est + 2]
        best = (-1e18, None)
        for ub in try_ubs:
            fe = (f_raw + ub) & ~1
            mf, mr, mi = eval_relaxed_lp(q, k, p, fe, ref, tol, base_delta)
            if mr > best[0]:
                best = (mr, (ub, mf, mr, mi, float(np.ptp(fe - f_ex))))
        ub, mf, mr, mi, sp = best[1]
        ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
        print(f"{name:44s} | {ub:+2d} | {sp:7.2f} | {mf:12.0f} | {mr:12.0f} | {mi[0]:4d}/{mi[1]:<5d} | {ph}", flush=True)

    T6 = p >> 6; Z6 = z_bits(T6, 14)
    sq_d16h, _, _ = folded_square_trunc(Z6, 14, 15, 16, keep_half=True)
    sq_d15, _, _ = folded_square_trunc(Z6, 14, 15, 15, keep_half=False)
    sq_d15_i6, _, _ = folded_square_trunc(Z6, 14, 15, 15, max_i=6, keep_half=False)
    sq_d14_i6, _, _ = folded_square_trunc(Z6, 14, 15, 14, max_i=6, keep_half=False)
    sq_d14_i5, _, _ = folded_square_trunc(Z6, 14, 15, 14, max_i=5, keep_half=False)
    c_b7_p = np.minimum(binom_cubic_a1_m6_7bit(T6, 6), 60)

    # Precompute Linf-fitted intP Walsh cubics on grid and index by T6:
    def walsh_grid_intP(max_s):
        keep = [ii for ii, nm in enumerate(w_names) if len(nm) == 2 or sum(int(ch) for ch in nm[1:]) <= max_s]
        ww, _ = fit_linf(W_mat[:, keep], c34_ex, leg)
        ww_i = np.rint(ww).astype(np.int64)
        # W_mat @ ww_i has parity = sum(ww_i) mod 2; make it exact integer!
        vals = (W_mat[:, keep].astype(np.int64) @ ww_i)
        return vals

    w8_grid = walsh_grid_intP(8)
    w9_grid = walsh_grid_intP(9)
    w10_grid = walsh_grid_intP(10)
    w11_grid = walsh_grid_intP(11)

    test_one("0. BASELINE: S_D16h + binom7_cap60", sq_d16h + c_b7_p, [1])
    test_one("A1. S_D16h + Walsh_intP(s<=8, 10 xor)", sq_d16h + w8_grid[T6 + 8192])
    test_one("A2. S_D16h + Walsh_intP(s<=9, 13 xor)", sq_d16h + w9_grid[T6 + 8192])
    test_one("A3. S_D16h + Walsh_intP(s<=10, 17 xor)", sq_d16h + w10_grid[T6 + 8192])
    test_one("A4. S_D16h + Walsh_intP(s<=11, 22 xor)", sq_d16h + w11_grid[T6 + 8192])

    test_one("B1. S_D15(no-h) + binom7_cap60", sq_d15 + c_b7_p)
    test_one("B2. S_D15(i<=6) + binom7_cap60", sq_d15_i6 + c_b7_p)
    test_one("B3. S_D15(no-h) + Walsh_intP(s<=9)", sq_d15 + w9_grid[T6 + 8192])
    test_one("B4. S_D15(i<=6) + Walsh_intP(s<=9)", sq_d15_i6 + w9_grid[T6 + 8192])
    test_one("B5. S_D14(intP,0maj) + binom7_cap60", sq_d14_i6 + c_b7_p)
    test_one("B6. S_D14(intP,0maj) + Walsh_intP(s<=9)", sq_d14_i6 + w9_grid[T6 + 8192])
    test_one("B7. S_D14(i<=5, 5r!) + binom7_cap60", sq_d14_i5 + c_b7_p)

    # Absorbed cubic (Cheb 1-piece and 2-piece):
    c_cheb1_i = np.rint(c_cheb1).astype(np.int64)
    c_2p_i = np.rint(c_2p_ex).astype(np.int64)
    test_one("C1. S_D16h + Cheb1(0-AND!)", sq_d16h + c_cheb1_i[T6 + 8192])
    test_one("C2. S_D16h + 2piece_m1(real)", sq_d16h + c_2p_i[T6 + 8192])
    test_one("C3. S_D15(i<=6) + 2piece_m1(real)", sq_d15_i6 + c_2p_i[T6 + 8192])

    # Larger splits L=7 (B=13), L=8 (B=12) with exact cubic!
    for L in (7, 8):
        B = 20 - L
        TL = p >> L; ZL = z_bits(TL, B); so = 27 - 2 * L
        tfL = (2.0 * TL + 1.0) * (2.0 ** (L - 27))
        c_exL = np.rint((1 << 27) * (tfL ** 3 / (1.0 - tfL))).astype(np.int64)
        sqL16, _, _ = folded_square_trunc(ZL, B, so, 16, keep_half=True)
        sqL15, _, _ = folded_square_trunc(ZL, B, so, 15, max_i=6, keep_half=False)
        test_one(f"D. L={L} B={B} S_D16h + exact_cubic", sqL16 + c_exL)
        test_one(f"D. L={L} B={B} S_D15(i<=6) + exact_cubic", sqL15 + c_exL)

    print(f"\nDone in {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
