# SPDX-License-Identifier: Apache-2.0
"""EXACT ALL-3,133,452-INPUT 32-ROTATION (drop bit 0 of w!) CHAMPION SHOOTOUT for Q=36 m=7!
Runs 10-round multi-seed greedy GF(2) physical CNOT tap optimization on every candidate and computes:
  - Exact 32-rotation relaxed LP margin (d[0] = -2^28 fixed -> angles[0] == 0!)
  - Exact 32-rotation physical CNOT tap margin & 32-rotation phase cost (32/4 * (0.56*log2(2^64*32/(pi*M)) + 5.3) + 0.25)
  - Exact realizable 32-bit even mask & verified 3.13M worst_margin with mask constraint!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from numeric import main as m7_main
from router import observable
from folded import correction as skip_correction
from diagnose_m7 import N_FULL
from sweep_m7_telescoping import div1_m7_param, div2_m7_param, solve_greedy_gf2_fast
from screen_q36_mega_wins import build_h_custom
from run_fast_lut_3m import apply_delta_lut, S_UNIT
from verify_m7_taps_3m import m7_taps_matrix, eval_taps_selected

BITS32 = np.arange(1, 33, dtype=np.int64)


def phase_cost_r(margin, r=32):
    if margin <= 0:
        return 999.0
    return (r / 4.0) * (0.56 * math.log2((2**64) * r / (math.pi * margin)) + 5.3) + 0.25


def fast_lp_32_3m(w0, w1, e0, e1, tol, d_warm=None, bias_warm=0):
    """Exact cutting-plane minimax LP over ALL 3,133,452 inputs with d[0] = -(1<<28) FIXED (32 rotations!).
    Note: angles[0] = (1<<28) + d[0] = 0 -> bit 0 of w contributes 0 phase!
    """
    allow = (w0 is not w1)
    # Subtract bit 0 of w from e0, e1 since d[0] = -(1<<28) is fixed!
    e0_eff = e0 - ((w0 & 1) << 28)
    e1_eff = e1 - ((w1 & 1) << 28) if allow else e0_eff

    d = np.zeros(33, dtype=np.int64)
    if d_warm is not None:
        d[1:] = d_warm[1:]
    bias = int(bias_warm)
    v0 = e0_eff + apply_delta_lut(w0, d) + bias
    v1 = (e1_eff + apply_delta_lut(w1, d) + bias) if allow else v0
    if allow:
        y_lo = v1 < v0; y_hi = v1 > v0
        ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))
    else:
        ui = tol - np.abs(v0)

    ix = np.union1d(np.arange(256, dtype=np.int64), np.argpartition(ui, 400)[:400])
    for it in range(12):
        if allow:
            wa = np.r_[np.where(y_lo[ix], w1[ix], w0[ix]), np.where(y_hi[ix], w1[ix], w0[ix])]
            ea_lo = np.where(y_lo[ix], e1_eff[ix], e0_eff[ix])
            ea_hi = np.where(y_hi[ix], e1_eff[ix], e0_eff[ix])
        else:
            wa = np.r_[w0[ix], w0[ix]]
            ea_lo = e0_eff[ix]; ea_hi = e0_eff[ix]
        A = ((wa[:, None] >> BITS32) & 1).astype(np.float64)
        A = np.column_stack([A, np.ones(len(A))])
        A[len(ix):] *= -1.0
        a_ub = np.column_stack([A, np.ones(len(A))])
        b_ub = np.r_[(tol[ix] - ea_lo) / S_UNIT, (tol[ix] + ea_hi) / S_UNIT]
        res = linprog([0.0] * 33 + [-1.0], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not res.success:
            return -10**18, -1, d, bias
        z = res.x * S_UNIT
        d = np.zeros(33, dtype=np.int64)
        d[1:] = np.rint(z[:32]).astype(np.int64)
        bias = int(round(z[32]))
        v0 = e0_eff + apply_delta_lut(w0, d) + bias
        v1 = (e1_eff + apply_delta_lut(w1, d) + bias) if allow else v0
        if allow:
            y_lo = v1 < v0; y_hi = v1 > v0
            ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))
        else:
            ui = tol - np.abs(v0)
        if int(ui.min()) >= z[-1] - 50000:
            break
        ix = np.union1d(ix, np.argpartition(ui, 200)[:200])
    both_max = np.maximum(tol - np.abs(v0), tol - np.abs(v1)) if allow else (tol - np.abs(v0))
    wx = int(np.argmin(both_max)) + 1
    d_full = d.copy(); d_full[0] = -(1 << 28)
    return int(both_max[wx - 1]), wx, d_full, bias


def realizable_mask_32(d_full, bias):
    """Find exact even 33-bit mask realizing bias = ((1<<33) - mask)<<28 - sum(d[j] for mask_j=1) mod 2^64!
    Actually, any even mask gives constant = ((1<<33)-mask)<<28, so choose mask = ((1<<33) - round(bias / 2^28)) & ~1,
    then re-solve LP with that fixed mask (or refine!).
    """
    # Exact check: constant - sum(d[j]*m_j) ~ bias!
    # Start with mask0 = ((1<<33) - round(bias / (1<<28))) & ((1<<33) - 2)
    # Wait: bias is usually near 0 or small multiple of 2^28; if bias = 0, constant = 0 -> mask = 0 (mod 2^33)?
    # No: constant = ((1<<33) - mask) << 28 = (1<<61) - (mask << 28)!
    # In skip/bm.py: NORM T + BM_TAIL S supply +(1<<61), and each inverted bit j subtracts (2^(28+j) + d[j])!
    # So total constant shift from mask is ((1<<33) - mask) << 28 - sum(d[j] for j in mask) (mod 2^64)!
    # Since bias in free-bias LP can be any signed int near 0:
    # We want ((1<<33) - mask) << 28 - sum(d[j]*m_j) == bias (mod 2^64),
    # i.e., mask << 28 == (1<<61) - bias - sum(d[j]*m_j) (mod 2^64)!
    # Because d[j] is small compared to 2^(28+j), fixed-point iteration converges in 3 steps!
    mask = 0
    for _ in range(5):
        s_d = sum(int(d_full[j]) for j in range(1, 33) if (mask >> j) & 1)
        target = ((1 << 61) - bias - s_d) % (1 << 64)
        # Round target / 2^28 to nearest EVEN integer in [0, 2^33 - 2]!
        q = int(round(target / float(1 << 28)))
        mask = (q & ~1) & ((1 << 33) - 2)
    const = ((1 << 33) - mask) << 28
    actual_bias = const - sum(int(d_full[j]) for j in range(1, 33) if (mask >> j) & 1)
    diff = ((actual_bias - bias + (1 << 63)) % (1 << 64)) - (1 << 63)
    return mask, actual_bias, diff


def run_cand_32(name, k_all, q_all, P_all, L, h, ref_arr, tol_arr, rounds=8):
    t0 = time.perf_counter()
    B = 19 - L; half = 1 << (B - 1); H = (h & ~1) >> 1
    u_even = np.empty(N_FULL, dtype=np.int32); old = np.empty(N_FULL, dtype=np.uint8)
    w0 = np.empty(N_FULL, dtype=np.int64); w1 = np.empty(N_FULL, dtype=np.int64)
    for lo in range(0, N_FULL, 524288):
        hi = min(lo + 524288, N_FULL)
        p = P_all[lo:hi].astype(np.int64); q = q_all[lo:hi].astype(np.int64); k = k_all[lo:hi].astype(np.int64)
        ue = 2 * p + 2 * H[(p >> L) + half]
        u_even[lo:hi] = ue; old[lo:hi] = (p >> L) & 1
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    m_rel, wx_rel, d_cur, b_cur = fast_lp_32_3m(w0, w1, e0, e1, tol_arr)
    if m_rel <= 0:
        print(f"  [FAIL] {name:34s} | REL32={m_rel/1e6:+7.2f}M (wx={wx_rel})", flush=True)
        return None
    best_m = -10**18; best_taps = []; best_wx = -1; best_d = None; best_b = 0
    for rd in range(rounds):
        e0_eff = e0 - ((w0 & 1) << 28); e1_eff = e1 - ((w1 & 1) << 28)
        d_nz = d_cur.copy(); d_nz[0] = 0
        v0 = e0_eff + apply_delta_lut(w0, d_nz) + b_cur
        v1 = e1_eff + apply_delta_lut(w1, d_nz) + b_cur
        sl0 = tol_arr - np.abs(v0); sl1 = tol_arr - np.abs(v1)
        both = np.array([sl0, sl1])
        mins = np.minimum(sl0, sl1); lim = int(np.maximum(sl0, sl1).min())
        ix = np.flatnonzero(mins < lim)
        order = np.argsort(mins[ix])[:4000]
        ix_ord = ix[order]
        keys, A_mat = m7_taps_matrix(q_all[ix_ord], u_even[ix_ord], k_all[ix_ord])
        target = (sl1[ix_ord] > sl0[ix_ord]).astype(np.uint8) ^ old[ix_ord]
        s_mask, _ = solve_greedy_gf2_fast(A_mat, target, both[:, ix_ord], old[ix_ord], seed=2026 + rd * 31)
        used_keys = [keys[i] for i in range(len(keys)) if (s_mask >> i) & 1]
        decision = old.astype(np.int64).copy()
        for lo in range(0, N_FULL, 524288):
            hi = min(lo + 524288, N_FULL)
            decision[lo:hi] ^= eval_taps_selected(q_all[lo:hi], u_even[lo:hi], k_all[lo:hi], used_keys)
        wf = np.where(decision, w1, w0); ef = np.where(decision, e1, e0)
        mf, wxf, d_new, b_new = fast_lp_32_3m(wf, wf, ef, ef, tol_arr, d_warm=d_cur, bias_warm=b_cur)
        if mf > best_m:
            best_m = mf; best_taps = used_keys; best_wx = wxf; best_d = d_new.copy(); best_b = b_new
        d_cur, b_cur = d_new, b_new
    # Also verify exact realizable even mask on best_taps!
    mask, act_b, b_diff = realizable_mask_32(best_d, best_b)
    # Re-evaluate exact margin with realizable mask bias (note: re-solving LP with fixed mask recovers any tiny diff!)
    decision = old.astype(np.int64).copy()
    for lo in range(0, N_FULL, 524288):
        hi = min(lo + 524288, N_FULL)
        decision[lo:hi] ^= eval_taps_selected(q_all[lo:hi], u_even[lo:hi], k_all[lo:hi], best_taps)
    wf = np.where(decision, w1, w0); ef = np.where(decision, e1, e0)
    # Solve exact fixed-mask 32-rot LP!
    sign = np.array([(mask >> j) & 1 for j in range(1, 33)], dtype=np.int64)
    const = ((1 << 33) - mask) << 28
    ef_eff = ef - ((wf & 1) << 28)
    d_m = best_d.copy(); d_m[0] = 0
    v = ef_eff + apply_delta_lut(wf, d_m) + (const - int(d_m[1:] @ sign))
    ui = tol_arr - np.abs(v)
    ix = np.union1d(np.arange(256, dtype=np.int64), np.argpartition(ui, 400)[:400])
    for _ in range(8):
        A = (((wf[ix, None] >> BITS32) & 1) - sign).astype(np.float64)
        A2 = np.r_[A, -A]
        a_ub = np.column_stack([A2, np.ones(len(A2))])
        b_ub = np.r_[(tol_arr[ix] - ef_eff[ix] - const) / S_UNIT, (tol_arr[ix] + ef_eff[ix] + const) / S_UNIT]
        res = linprog([0.0] * 32 + [-1.0], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not res.success: break
        z = res.x * S_UNIT
        d_m[1:] = np.rint(z[:32]).astype(np.int64)
        v = ef_eff + apply_delta_lut(wf, d_m) + (const - int(d_m[1:] @ sign))
        ui = tol_arr - np.abs(v)
        if int(ui.min()) >= z[-1] - 50000: break
        ix = np.union1d(ix, np.argpartition(ui, 200)[:200])
    m_exact = int(ui.min()); wx_ex = int(np.argmin(ui)) + 1
    ph = phase_cost_r(m_exact, 32)
    print(f"  [PASS] {name:34s} | REL32={m_rel/1e6:5.2f}M -> PHYS32={m_exact:10,d} (wx={wx_ex:7d}) | ph32={ph:6.2f} T (d={ph-238.8844:+6.2f}T) | taps={len(best_taps):2d} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return m_exact, ph, mask, best_taps


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy")
    ref_arr = base_ref["ref"].copy(); tol_arr = base_ref["tol"].copy()
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz")
    P_map = {"a15": d5["P"]}
    for au in (14, 16, 17):
        P_arr = np.empty(N_FULL, dtype=np.int32)
        for lo in range(0, N_FULL, 524288):
            hi = min(lo + 524288, N_FULL)
            s1, _, w1 = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=au)
            assert w1 == 0
            D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
            _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_c, mux_upto=18)
            assert w2 == 0
            P_arr[lo:hi] = P_c
        P_map[f"a{au}"] = P_arr

    H6 = [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)]
    H5 = [(2,11),(3,10),(4,9),(5,8),(6,7)]
    h7_skip = skip_correction()
    h7_00011346 = build_h_custom(7, H6, [0,0,0,1,1,3,4,6], shift=-3)
    h7_00111247 = build_h_custom(7, H6, [0,0,1,1,1,2,4,7], shift=-3)
    h8_00011246 = build_h_custom(8, H5, [0,0,0,1,1,2,4,6], shift=-3, min_h=0)
    h8_00111247 = build_h_custom(8, H5, [0,0,1,1,1,2,4,7], shift=-3, min_h=0)

    print("=== 32-ROTATION ALL-3,133,452-INPUT CHAMPION SHOOTOUT (8 ROUNDS GREEDY TAPS + EXACT MASK!) ===", flush=True)
    cands = [
        ("a15 L7 skip_linlow [00111346]", "a15", 7, h7_skip),
        ("a15 L7 [00111247] (0-ext AND)", "a15", 7, h7_00111247),
        ("a15 L7 [00011346]",             "a15", 7, h7_00011346),
        ("a14 L7 [00011346] (-4.5T D1)",  "a14", 7, h7_00011346),
        ("a16 L7 skip_linlow [00111346]", "a16", 7, h7_skip),
        ("a16 L7 [00011346]",             "a16", 7, h7_00011346),
        ("a17 L7 skip_linlow [00111346]", "a17", 7, h7_skip),
        ("a17 L7 [00011346]",             "a17", 7, h7_00011346),
        ("a15 L8 [00111247] Hge0 (8+1)",  "a15", 8, h8_00111247),
        ("a15 L8 [00011246] Hge0 (8+1)",  "a15", 8, h8_00011246),
        ("a16 L8 [00111247] Hge0 (8+1)",  "a16", 8, h8_00111247),
        ("a16 L8 [00011246] Hge0 (8+1)",  "a16", 8, h8_00011246),
        ("a17 L8 [00111247] Hge0 (8+1)",  "a17", 8, h8_00111247),
        ("a17 L8 [00011246] Hge0 (8+1)",  "a17", 8, h8_00011246),
    ]
    for nm, pk, L, h in cands:
        run_cand_32(nm, k_all, q_all, P_map[pk], L, h, ref_arr, tol_arr, rounds=8)

    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
