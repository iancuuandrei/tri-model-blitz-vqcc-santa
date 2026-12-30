# SPDX-License-Identifier: Apache-2.0
"""EXACT ALL-3,133,452-INPUT 33-ROTATION CHAMPION SHOOTOUT (12-round multi-seed greedy GF(2) taps + exact realizable mask!)
PLUS:
  1. Exact identification of skip's 1 DIV1 affine_erase hit (CCX q4 q15 q26).
  2. Exact L=7 RECOVER (c1, h0, h1) & L=8 (c1, c2) Boolean AND-count check (including C in [0,8] H>=0!).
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

import core, front, imodel
from numeric import main as m7_main
from router import observable
from folded import correction as skip_correction
from diagnose_m7 import phase_cost, N_FULL
from sweep_m7_telescoping import div1_m7_param, div2_m7_param, solve_greedy_gf2_fast
from screen_q36_mega_wins import build_h_custom
from run_fast_lut_3m import apply_delta_lut, fast_lp_3m, BITS33, S_UNIT
from verify_m7_taps_3m import m7_taps_matrix, eval_taps_selected


def find_exact_div1_hit():
    print("=== 1. EXACT STAGE/ROW OF skip's 1 DIV1 affine_erase HIT (CCX q4 q15 q26) ===", flush=True)
    c = core.Tape(36)
    c.variant = 'root'; c.fold_e_phase = c.bit()
    F, d, v = front.front_start(c)
    D = front.div1(c, d, v)
    import scale
    F2 = scale.saturate(c, F, D, v)
    P = front.div2(c, D, v)
    # Emit KMX and find tags around line 5917 and 11395
    undo = c.rev(c.ops)
    c.ops.extend(undo)
    # Find which tag & block contains op matching CCX q4 q15 q26 in flattened KMX
    kmx = core.K.kmx_text(c, list(range(22))).splitlines()
    for target_str in ("CCX q4 q15 q26", "CCX q12 q28 q30"):
        hits = [i for i, ln in enumerate(kmx) if ln == target_str]
        print(f"  '{target_str}' at lines {hits}")
    # Map tags in c.ops directly!
    cur_tag = "INIT"
    # Check c.tags
    print(f"  c.tags = {c.tags}")
    # Inspect exact DIV1 block containing j=1..5 or j=6..17 where q4, q15, q26 appear in KMX
    # Check by emitting each DIV1 block individually!
    c2 = core.Tape(36)
    F, d, v = front.front_start(c2)
    b0 = len(c2.blocks); i0 = len(c2.ops)
    D = front.div1(c2, d, v)
    b1 = len(c2.blocks)
    # Wait: in KMX, AND_C(a, b, t) emits CCX a b t! Let's check AND_C and CCX in fwd and rev blocks!
    for j_idx, bid in enumerate(range(b0, b1)):
        for k, op in enumerate(c2.blocks[bid]):
            if op[0] in ("CCX", "AND_C") and 26 in op[1:] and (4 in op[1:] or 15 in op[1:]):
                print(f"    DIV1 rev blk {j_idx} (j={j_idx+1}): op#{k} = {op}")
    for k in range(i0, len(c2.ops)):
        op = c2.ops[k]
        if op[0] in ("CCX", "AND_C") and 26 in op[1:] and (4 in op[1:] or 15 in op[1:]):
            print(f"    DIV1 fwd op#{k}: {op}")


def realizable_mask_33(d_full, bias):
    """Exact even 33-bit mask in [2, 2^33 - 2] such that const - sum(d[j]*m_j) == bias (approx).
    Since const = ((1<<33) - mask) << 28, we want (1<<33) - mask = round((bias + s_d) / 2^28) (even!).
    """
    mask = 8589934562  # warm start from skip!
    for _ in range(8):
        s_d = sum(int(d_full[j]) for j in range(1, 33) if (mask >> j) & 1)
        k = int(round((bias + s_d) / float(1 << 28)))
        k = max(2, min((1 << 33) - 2, k))
        if k & 1:
            k += 1
        mask = (1 << 33) - k
    return mask


def run_cand_33(name, k_all, q_all, P_all, L, h, ref_arr, tol_arr, rounds=12):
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
    m_rel, wx_rel, d_cur, b_cur = fast_lp_3m(w0, w1, e0, e1, tol_arr)
    if m_rel <= 0:
        print(f"  [FAIL] {name:34s} | REL33={m_rel/1e6:+7.2f}M", flush=True)
        return None
    best_m = -10**18; best_taps = []; best_wx = -1; best_d = None; best_b = 0
    for rd in range(rounds):
        v0 = e0 + apply_delta_lut(w0, d_cur) + b_cur
        v1 = e1 + apply_delta_lut(w1, d_cur) + b_cur
        sl0 = tol_arr - np.abs(v0); sl1 = tol_arr - np.abs(v1)
        both = np.array([sl0, sl1])
        mins = np.minimum(sl0, sl1); lim = int(np.maximum(sl0, sl1).min())
        ix = np.flatnonzero(mins < lim)
        order = np.argsort(mins[ix])[:4500]
        ix_ord = ix[order]
        keys, A_mat = m7_taps_matrix(q_all[ix_ord], u_even[ix_ord], k_all[ix_ord])
        target = (sl1[ix_ord] > sl0[ix_ord]).astype(np.uint8) ^ old[ix_ord]
        s_mask, _ = solve_greedy_gf2_fast(A_mat, target, both[:, ix_ord], old[ix_ord], seed=2026 + rd * 37)
        used_keys = [keys[i] for i in range(len(keys)) if (s_mask >> i) & 1]
        decision = old.astype(np.int64).copy()
        for lo in range(0, N_FULL, 524288):
            hi = min(lo + 524288, N_FULL)
            decision[lo:hi] ^= eval_taps_selected(q_all[lo:hi], u_even[lo:hi], k_all[lo:hi], used_keys)
        wf = np.where(decision, w1, w0); ef = np.where(decision, e1, e0)
        mf, wxf, d_new, b_new = fast_lp_3m(wf, wf, ef, ef, tol_arr, d_warm=d_cur, bias_warm=b_cur)
        if mf > best_m:
            best_m = mf; best_taps = used_keys; best_wx = wxf; best_d = d_new.copy(); best_b = b_new
        # Perturb d_cur slightly on every 4th round or keep moving toward best
        if rd % 4 == 3:
            d_cur, b_cur = best_d.copy(), best_b
        else:
            d_cur, b_cur = d_new, b_new

    # Exact fixed-mask 33-rot LP check on best_taps!
    mask = realizable_mask_33(best_d, best_b)
    decision = old.astype(np.int64).copy()
    for lo in range(0, N_FULL, 524288):
        hi = min(lo + 524288, N_FULL)
        decision[lo:hi] ^= eval_taps_selected(q_all[lo:hi], u_even[lo:hi], k_all[lo:hi], best_taps)
    wf = np.where(decision, w1, w0); ef = np.where(decision, e1, e0)
    sign = np.array([(mask >> j) & 1 for j in range(33)], dtype=np.int64)
    const = ((1 << 33) - mask) << 28
    d_m = best_d.copy()
    v = ef + apply_delta_lut(wf, d_m) + (const - int(d_m @ sign))
    ui = tol_arr - np.abs(v)
    ix = np.union1d(np.arange(256, dtype=np.int64), np.argpartition(ui, 400)[:400])
    for _ in range(8):
        A = (((wf[ix, None] >> BITS33) & 1) - sign).astype(np.float64)
        A2 = np.r_[A, -A]
        a_ub = np.column_stack([A2, np.ones(len(A2))])
        b_ub = np.r_[(tol_arr[ix] - ef[ix] - const) / S_UNIT, (tol_arr[ix] + ef[ix] + const) / S_UNIT]
        res = linprog([0.0] * 33 + [-1.0], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not res.success: break
        z = res.x * S_UNIT
        d_m = np.rint(z[:33]).astype(np.int64)
        v = ef + apply_delta_lut(wf, d_m) + (const - int(d_m @ sign))
        ui = tol_arr - np.abs(v)
        if int(ui.min()) >= z[-1] - 50000: break
        ix = np.union1d(ix, np.argpartition(ui, 200)[:200])
    m_exact = int(ui.min()); wx_ex = int(np.argmin(ui)) + 1
    ph = phase_cost(m_exact)
    print(f"  [PASS] {name:34s} | REL33={m_rel/1e6:5.2f}M -> PHYS33={m_exact:10,d} (wx={wx_ex:7d}) | ph33={ph:6.2f} T (d={ph-238.8844:+6.2f}T) | taps={len(best_taps):2d} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return m_exact, ph, mask, best_taps


def main():
    t0 = time.perf_counter()
    find_exact_div1_hit()

    base_ref = np.load(COUNCIL / "base.npy")
    ref_arr = base_ref["ref"].copy(); tol_arr = base_ref["tol"].copy()
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz")
    P_map = {"a15": d5["P"]}
    for au in (16, 17):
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
    h7_00111247 = build_h_custom(7, H6, [0,0,1,1,1,2,4,7], shift=-3)
    h7_00011346 = build_h_custom(7, H6, [0,0,0,1,1,3,4,6], shift=-3)
    h8_00111247 = build_h_custom(8, H5, [0,0,1,1,1,2,4,7], shift=-3, min_h=0)
    h8_00011246 = build_h_custom(8, H5, [0,0,0,1,1,2,4,6], shift=-3, min_h=0)

    print(f"\n=== 2. 33-ROTATION ALL-3,133,452-INPUT CHAMPION SHOOTOUT (12 ROUNDS GREEDY TAPS + EXACT MASK!) ===", flush=True)
    cands = [
        ("a15 L7 skip_linlow [00111346]", "a15", 7, h7_skip),
        ("a15 L7 [00111247] (0-ext AND)", "a15", 7, h7_00111247),
        ("a15 L7 [00011346]",             "a15", 7, h7_00011346),
        ("a16 L8 [00111247] Hge0 (8+1)",  "a16", 8, h8_00111247),
        ("a16 L8 [00011246] Hge0 (8+1)",  "a16", 8, h8_00011246),
        ("a17 L7 [00011346]",             "a17", 7, h7_00011346),
        ("a17 L8 [00011246] Hge0 (8+1)",  "a17", 8, h8_00011246),
    ]
    for nm, pk, L, h in cands:
        run_cand_33(nm, k_all, q_all, P_map[pk], L, h, ref_arr, tol_arr, rounds=8)

    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
