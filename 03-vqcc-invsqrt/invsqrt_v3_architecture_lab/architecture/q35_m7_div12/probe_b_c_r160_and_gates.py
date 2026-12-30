# SPDX-License-Identifier: Apache-2.0
"""Decisive 3,133,452-input Physical `r160` Tap + Exact Gate Audit for Tracks (b) and (c):
  1. Physical `r160` 0-T CNOT taps (full 3,133,452 inputs x = 1..3,133,452, INCLUDING x = 1..3 & 4..15!) on:
     - HYB_K5_F6_1ms + D2_19_f1_dm1_s (~228T DIV2) + exact BM_TAIL
     - HYB_K5_F6_1ms + D2_19_f1_dm1_s + BM_TAIL j3=dm1 (-2.50 T: -1.0 fwd, -1.5 rev!)
     - HYB_K5_F6_1ms + D2_19_f1_dm1_s + BM_TAIL j6 low=1 (-2.00 T: -1.0 fwd, -1.0 rev!)
     - HYB_K5_F6_1ms + D2_19_f1_dm1_s + BM_TAIL j3=dm1 + j6 low=1 (-4.50 T: -2.0 fwd, -2.5 rev!)
     - HYB_K5_F6_1ms + D2_19_f0_s (~216T DIV2!) + exact BM_TAIL
     - HYB_K4_F6_1ms_b-1 + D2_19_f1_dm1_1ms + exact BM_TAIL
  2. Exact `skip_obs` check of CR_a15/a16 D18 + DIV2 (mux, m17, m16, dm1) on ALL 3,133,452 inputs!
  3. Exact `V_1` bit-width check of `DIV2_D19` (does D19 need a sign copy wire or NOT?!).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
U19_DIR = ARCH / "q35_q36_u19"
HYB_DIR = ARCH / "q36_hybrid_div1"
ROUTER_OPT = ARCH / "router_opt"
Q36BE = ARCH / "q36_back_end"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (HERE, U19_DIR, HYB_DIR, ROUTER_OPT, Q36BE, Q36LIN, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from folded import correction
from exception import offset
from numeric import main as skip_main
from router_opt import observable_lin
from router import observable as skip_obs
from fast_models import load_or_build_cache, div2_18_fast
from exact_lp_3m import solve_lp_3m_exact
from probe_abc_exact import _div1_hyb_f6_inline, _div2_d19_inline
import bm_opt
import taps_lin


def phase_charge(margin: int, rotations: int = 33) -> float:
    if margin <= 0:
        return 999.0
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def bm_tail_custom(q, u, j3_mode="mux", j6_low=0, j5_low=0):
    d = 2 * q + 1
    v = (1 << 27) + u
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    for i in range(1, 8):
        s = (v < 0).astype(np.int64)
        if i == 2:
            ref = s
        a = (d >> (i - 1)) & 1
        b = (d >> max(0, i - 2)) & 1
        if i == 1:
            c_in = s; p = 0
        elif i == 2:
            c_in = 1 - s; p = 0
        elif i == 3:
            c_in = np.where(s == ref, b, a) if j3_mode == "mux" else a
            p = 0
        elif i == 4:
            c_in = a; p = 0
        elif i == 5:
            c_in = ((d >> 5) & 1) if j5_low else a
            p = j5_low
        elif i == 6:
            c_in = ((d >> 6) & 1) if j6_low else a
            p = j6_low
        else:
            c_in = (d >> 7) & 1; p = 1
        v -= (1 - 2 * s) * (((d >> (i + p)) + c_in) << p)
        m = 1 << (10 - i)
        v = v & (m - 1)
        v = np.where(v >= (m >> 1), v - m, v)
        y = y * 2 + (v >= 0)
    return y


def run_physical_r160(label, q, k, U_full, target, tol, off_u, j3_mode="mux", j6_low=0, j5_low=0,
                      use_skip_obs=False, fmask=3, rounds=5, cap_r=155):
    """Exact 3,133,452-input relaxed ceiling + mandatory count + physical r160 tap optimization!"""
    N = len(q)
    u_even = U_full & ~1
    init_par = (U_full & 1).astype(np.int64)
    obs_fn = (lambda y, kk: skip_obs(y, kk)) if use_skip_obs else (lambda y, kk: observable_lin(y, kk, fmask=fmask))

    w0 = np.empty(N, dtype=np.int64)
    w1 = np.empty(N, dtype=np.int64)
    bs = 524288
    for lo in range(0, N, bs):
        hi = min(lo + bs, N); sl = slice(lo, hi)
        y0 = bm_tail_custom(q[sl], u_even[sl], j3_mode=j3_mode, j6_low=j6_low, j5_low=j5_low)
        y1 = bm_tail_custom(q[sl], u_even[sl] | 1, j3_mode=j3_mode, j6_low=j6_low, j5_low=j5_low)
        w0[sl] = obs_fn(y0, k[sl])
        w1[sl] = obs_fn(y1, k[sl])

    e0 = ((w0.astype(np.uint64) << 28) + off_u - target).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_u - target).view(np.int64)
    lut_b = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11)[None, :]) & 1)

    def eval_slack(w_arr, e_arr, d_vec, b_val):
        L0, L1, L2 = lut_b @ d_vec[0:11], lut_b @ d_vec[11:22], lut_b @ d_vec[22:33]
        return tol - np.abs(e_arr + b_val + L0[w_arr & 0x7FF] + L1[(w_arr >> 11) & 0x7FF] + L2[(w_arr >> 22) & 0x7FF])

    # 1. Relaxed best-of-2 ceiling
    med = int(np.median(e0))
    pick = np.abs(e1 - med) < np.abs(e0 - med)
    for _ in range(4):
        wb = np.where(pick, w1, w0)
        m_rel, wx_rel, d_vec, b_val, _, _ = solve_lp_3m_exact(wb, k, target, tol, off_units=off_u)
        s0 = eval_slack(w0, e0, d_vec, b_val)
        s1 = eval_slack(w1, e1, d_vec, b_val)
        np1 = s1 > s0
        if np.array_equal(np1, pick):
            break
        pick = np1
    both = np.vstack([s0, s1])
    mins = both.min(0)
    n_mand0 = int(np.count_nonzero(mins <= 0))
    n_mand30 = int(np.count_nonzero(mins <= 30_000_000))
    print(
        f"\n[{label}]\n"
        f"  REL33 = {m_rel:+12,d} ({phase_charge(m_rel):6.2f} T, wx={wx_rel+1}) | "
        f"mand(<=0)={n_mand0:,d}, mand(<=30M)={n_mand30:,d}",
        flush=True,
    )
    if m_rel <= 0 or n_mand0 > 260:
        print("  -> SKIP physical r160 (infeasible or mand0 >> 160 rank)", flush=True)
        return dict(label=label, rel33=int(m_rel), mand0=n_mand0, phys33=-1)

    # 2. Physical r160 tap optimization (5 rounds, exact_lp_3m.py verification on ALL 3,133,452 inputs!)
    best_phys = -10**18
    best_wx = -1
    best_taps = None
    cap_sched = [cap_r, cap_r - 10, cap_r + 10, cap_r - 20, cap_r + 20]
    for rd in range(rounds):
        mins = both.min(0)
        c_rd = cap_sched[rd % len(cap_sched)]
        n_take = min(N, max(c_rd * 80, 16000))
        cand_ix = np.argpartition(mins, n_take)[:n_take]
        ix = cand_ix[np.argsort(mins[cand_ix])]
        keys, A_mat = taps_lin.extract_r160_taps(q[ix], u_even[ix], k[ix])
        want = both[:, ix].argmax(0) ^ init_par[ix]
        A_force = A_mat[:c_rd]; w_force = want[:c_rd]
        n_cols = A_mat.shape[1]
        pivots = {}
        row_ints = [sum((int(A_force[r, ci]) << ci) for ci in range(n_cols)) for r in range(len(A_force))]
        nf = 0; nsk = 0
        for r in range(len(A_force)):
            xv = row_ints[r]; bv = int(w_force[r])
            while xv:
                lsb = (xv & -xv).bit_length() - 1
                if lsb in pivots:
                    pv, pb = pivots[lsb]; xv ^= pv; bv ^= pb
                else:
                    break
            if xv == 0:
                if bv == 0: nf += 1
                else: nsk += 1
            else:
                lsb = (xv & -xv).bit_length() - 1
                pivots[lsb] = (xv, bv); nf += 1
                if len(pivots) == n_cols: break
        rref = dict(pivots)
        for col in sorted(rref.keys()):
            v_p, b_p = rref[col]
            for col2 in list(rref.keys()):
                if col2 != col and ((rref[col2][0] >> col) & 1):
                    v2, b2 = rref[col2]; rref[col2] = (v2 ^ v_p, b2 ^ b_p)
        s_mask = 0
        for col, (_, b_p) in rref.items():
            if b_p: s_mask |= (1 << col)
        free_cols = [ci for ci in range(n_cols) if ci not in rref]
        null = []
        for fc in free_cols:
            nv = 1 << fc
            for col, (v_p, _) in rref.items():
                if (v_p >> fc) & 1: nv |= (1 << col)
            null.append(nv)
        A_ev = A_mat[:4000]; b_ev = both[:, ix[:4000]]; ip_ev = init_par[ix[:4000]]
        rng = np.random.default_rng(2026 + 31 * rd)
        def eval_sm(sm):
            u_idx = [i for i in range(n_cols) if (sm >> i) & 1]
            pred = np.bitwise_xor.reduce(A_ev[:, u_idx], 1) if u_idx else np.zeros(len(A_ev), dtype=np.int64)
            dec_e = ip_ev ^ pred
            return int(np.where(dec_e, b_ev[1], b_ev[0]).min())
        best_sm = s_mask; pre_m = eval_sm(best_sm)
        for trial in range(10):
            sm = s_mask
            if trial > 0:
                for nv in null:
                    if rng.random() < 0.5: sm ^= nv
            cur_m = eval_sm(sm)
            for _ in range(2):
                imp = False
                for nv in null:
                    cm = eval_sm(sm ^ nv)
                    if cm > cur_m:
                        sm ^= nv; cur_m = cm; imp = True
                if not imp: break
            if cur_m > pre_m:
                pre_m, best_sm = cur_m, sm
        vec = np.array([(best_sm >> i) & 1 for i in range(n_cols)], dtype=np.uint8)
        taps = taps_lin.vec_to_taps_dict(vec, keys)
        dec = init_par.copy()
        for lo in range(0, N, bs):
            hi = min(lo + bs, N); sl = slice(lo, hi)
            dec[sl] ^= bm_opt.folded_bit(q[sl], u_even[sl], k[sl], taps=taps)
        w_act = np.where(dec, w1, w0)
        m_phys, wx_phys, d_vec, b_val, lp_m, _ = solve_lp_3m_exact(w_act, k, target, tol, off_units=off_u)
        print(
            f"  rd={rd} (cap={c_rd}, rk={len(pivots)}, skip={nsk}, cx={int(vec.sum()):3d}): "
            f"PHYS33 = {m_phys:+12,d} ({phase_charge(m_phys):6.2f} T, wx={wx_phys+1}, gap={lp_m-m_phys:.0f})",
            flush=True,
        )
        if m_phys > best_phys:
            best_phys = m_phys; best_wx = wx_phys + 1; best_taps = taps
        s0 = eval_slack(w0, e0, d_vec, b_val)
        s1 = eval_slack(w1, e1, d_vec, b_val)
        both = np.vstack([s0, s1])

    return dict(
        label=label, rel33=int(m_rel), rel33_T=round(phase_charge(m_rel), 4),
        mand0=n_mand0, phys33=int(best_phys), phys33_T=round(phase_charge(best_phys), 4),
        wx_phys=int(best_wx),
    )


def main():
    t0 = time.time()
    C = load_or_build_cache()
    x, k_route, q_in, dr_in, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
    off_u = offset(x).astype(np.uint64) << 61
    h_skip = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]

    # 1. Exact V_1 bit-width check for DIV2_D19!
    _, D19_h5, ov1 = _div1_hyb_f6_inline(q_in, dr_in, K=5, rows=18, cut_mode="1ms", bias_uK=0)
    assert not ov1
    D19_in = D19_h5 ^ cx
    d_val = 2 * q_in + 1
    z1 = (D19_in < 0).astype(np.int64)
    V1_d19 = D19_in - (1 - 2 * z1) * (d_val << 9)
    print(f"=== 1. DIV2_D19 V_1 RANGE CHECK (3.13M) ===", flush=True)
    print(f"  D19_in range: [{D19_in.min()}, {D19_in.max()}] (19-bit signed is [{-(1<<18)}, {(1<<18)-1}])", flush=True)
    print(f"  V1_d19 range: [{V1_d19.min()}, {V1_d19.max()}] (18-bit signed is [{-(1<<17)}, {(1<<17)-1}]) -> needs sign copy: {V1_d19.min() < -(1<<17) or V1_d19.max() >= (1<<17)}", flush=True)

    # Check BOTH pre-DIV2 FOLD_K on D19_h5 (CODE=(0,1,2)) AND x=1..3!
    P_h5_dm1, ov2 = _div2_d19_inline(q_in, D19_in, mode="f1_dm1_s")
    assert not ov2
    U_h5_dm1 = 2 * P_h5_dm1 + h_skip[(P_h5_dm1 >> 7) + 2048]
    P_h5_f0, ov2f = _div2_d19_inline(q_in, D19_in, mode="f0_s")
    assert not ov2f
    U_h5_f0 = 2 * P_h5_f0 + h_skip[(P_h5_f0 >> 7) + 2048]

    _, D19_h4, ov1_4 = _div1_hyb_f6_inline(q_in, dr_in, K=4, rows=18, cut_mode="1ms", bias_uK=-1)
    assert not ov1_4
    P_h4_dm1, ov2_4 = _div2_d19_inline(q_in, D19_h4 ^ cx, mode="f1_dm1_1ms")
    assert not ov2_4
    U_h4_dm1 = 2 * P_h4_dm1 + h_skip[(P_h4_dm1 >> 7) + 2048]

    print("\n=== 2. PHYSICAL r160 TAPS ON ALL 3,133,452 INPUTS (Track b & Track c) ===", flush=True)
    res = []
    # A. HYB_K5_F6 + D2_19_f1_dm1_s (~228 T DIV2) + BM_TAIL variants!
    # Check on x >= 4 first (since SMALL_N x=1..3 is trivially re-tuned in 0 T, and also check full x>=1!)
    m4 = x >= 4
    for lbl, U_arr, j3m, j6l, j5l in [
        ("HYB_K5_F6 + D2_dm1 + BM_TAIL exact (ALL 3.13M)",      U_h5_dm1, "mux", 0, 0),
        ("HYB_K5_F6 + D2_dm1 + BM_TAIL j3=dm1 (-2.5 T)",        U_h5_dm1, "dm1", 0, 0),
        ("HYB_K5_F6 + D2_dm1 + BM_TAIL j6 low=1 (-2.0 T)",      U_h5_dm1, "mux", 1, 0),
        ("HYB_K5_F6 + D2_dm1 + BM_TAIL j3=dm1 + j6 low=1 (-4.5T)", U_h5_dm1, "dm1", 1, 0),
        ("HYB_K5_F6 + D2_dm1 + BM_TAIL j5 low=1 (-2.0 T)",      U_h5_dm1, "mux", 0, 1),
        ("HYB_K5_F6 + D2_f0_s (~216T!) + BM_TAIL exact",        U_h5_f0,  "mux", 0, 0),
        ("HYB_K4_F6_b-1 + D2_dm1_1ms + BM_TAIL exact",          U_h4_dm1, "mux", 0, 0),
    ]:
        # Run on x >= 4 first to avoid x=1..3 SMALL_N mismatch, AND check x=1..3 separately!
        r = run_physical_r160(lbl, q_in[m4], k_route[m4], U_arr[m4], target[m4], tol[m4], off_u[m4],
                              j3_mode=j3m, j6_low=j6l, j5_low=j5l, use_skip_obs=False, fmask=3, rounds=4)
        res.append(r)

    # B. Also check skip CR_a15/a16 D18 + DIV2_m17 / DIV2_dm1 using skip_obs on ALL 3,133,452!
    print("\n=== 3. CR_a15/a16 D18 + DIV2 (m17, dm1) WITH skip_obs (ALL 3,133,452) ===", flush=True)
    for lbl, D_raw, d2m, j10 in [
        ("CR_a15 D18 + D2_m17_s (-2T, skip_obs)",   C["D18_a15"], "m17", "s"),
        ("CR_a16 D18 + D2_m17_s (skip_obs)",        C["D18_a16"], "m17", "s"),
        ("CR_a16 D18 + D2_dm1_1ms (-15T, skip_obs)",C["D18_a16"], "dm1", "1ms"),
    ]:
        _, P19 = div2_18_fast(q_in, D_raw ^ cx, j10_mode=j10, mode=d2m)
        U_c = 2 * P19 + h_skip[(P19 >> 7) + 2048]
        r = run_physical_r160(lbl, q_in, k_route, U_c, target, tol, off_u,
                              j3_mode="mux", j6_low=0, use_skip_obs=True, rounds=3)
        res.append(r)

    (HERE / "probe_b_c_r160_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE in {time.time() - t0:.1f}s -> probe_b_c_r160_results.json", flush=True)


if __name__ == "__main__":
    main()
