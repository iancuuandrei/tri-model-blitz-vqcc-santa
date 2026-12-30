# SPDX-License-Identifier: Apache-2.0
"""Clean, fast, exact 3,133,452-input diagnostic for Tracks (a), (b), (c) on Q = 36, m = 7 (20-bit U):
  1. Exact Tape(36) NW.game_add costs of BM_HEAD, BM, BM_TAIL at C = 3, 4, 5 (with pay2 + CREDIT!).
  2. Exact END.router free=3 wire-borrow audit: conflicts, care set, essential vars, min_anf_deg of
     v[2] (q17), v[1] (q16), v[0] (q15), reg[0], reg[1] right before END.router!
  3. Exact MAIN C=4 wire-borrow audit: reg[22] (w21) from (v[0..6], reg[21]) AND exact carry[0]
     dependence on L[0..6], T, v.
  4. Exact 3.13M LP check (verifying exact match to skip's 38.67M / 40.03M baseline first!) for:
     - Track (b): BM_TAIL (j3, j6, j7, j2) on skip U AND HYB K5 F6 U!
     - Track (c): DIV2 (mux, m17, m16, dm1, f0) on skip D18 AND HYB K4/K5 D18/D19!
"""
from __future__ import annotations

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
for _p in (HERE, U19_DIR, HYB_DIR, ROUTER_OPT, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, plus, row
from folded import correction
from exception import offset
from numeric import main as skip_main
from router_opt import observable_lin
from router import observable as skip_obs
from fast_models import load_or_build_cache, div2_18_fast
from exact_lp_3m import solve_lp_3m_exact
import bm_opt
import screen_phase1_3m as hyb_s
from probe_abc_exact import anf_summary, _div1_hyb_f6_inline, _div2_d19_inline


def phase_charge(margin: int, rotations: int = 33) -> float:
    if margin <= 0:
        return 999.0
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def measure_exact_game_add_costs():
    """Measure ACTUAL NW.game_add (with pay2 + CREDIT!) expected Toffolis for L = 2..8, C = 3..6."""
    print("=== 1. ACTUAL NW.game_add (pay2 + CREDIT) REVERSE COSTS (Tape) ===", flush=True)
    for L in (2, 3, 4, 5, 6, 7, 8):
        n = L + 3  # src[0] = ONE, cin = None -> free_prefix = 1 -> L = n - 3
        costs = []
        for C in (3, 4, 5, 6):
            c = Tape(36)
            src = [ONE] + list(range(n - 2)) + [ONE]
            tgt = list(range(n - 2, 2 * n - 2))
            c.reclaim(list(range(22, 36 - C)))
            debts = NW.fwd(c, src, tgt, None)
            pos = len(c.ops)
            NW.game_add(c, src, tgt, None, debts, C)
            rev_t = c.toffolis_exp(c.ops[pos:])
            costs.append(f"C={C}:{rev_t:5.2f}")
        print(f"  L={L} (n={n:2d}, fwd={L+1:2d}.00): " + " | ".join(costs), flush=True)

    # Also measure ACTUAL BM_TAIL j = 1..7 reverse costs at C = 3, 4, 5!
    print("\n  Exact BM_TAIL (j = 1..7) reverse costs at C = 3, 4, 5:", flush=True)
    for C in (3, 4, 5):
        c = Tape(36)
        # reg[0..9] (10 wires), v[0..6] (7 wires)
        reg = list(range(10))
        v = list(range(10, 17))
        c.reclaim(list(range(22, 36 - C)))
        src = [ONE] + v + [ONE]
        c.tag("BM_TAIL")
        jt = []
        for j in range(1, 8):
            s = reg[10 - j]
            if j == 2:
                ref = s
            low = int(j == 7)
            win = reg[low : 10 - j]
            sub = src[j + low :]
            p0 = len(c.ops)
            for w in win: c.xor(w, ONE, s)
            if j == 3:
                a, b = src[j - 2], src[j - 1]
                c.xor(s, a, ref)
                plus(c, [a] + sub, [b] + win, s)
                c.xor(s, a, ref); c.xor(b, s, ref)
            else:
                if j == 2: c.x(s)
                plus(c, sub, win, s if j <= 2 else src[j + low - 1])
                if j == 2: c.x(s)
            for w in win: c.xor(w, ONE, s)
            f_ops = c.ops[p0:]
            jt.append((j, c.toffolis_exp(f_ops), c.toffolis_exp(c.rev(f_ops))))
        tot_f = sum(x[1] for x in jt)
        tot_r = sum(x[2] for x in jt)
        det = ", ".join(f"j{j}:{r:.2f}" for j, _, r in jt)
        print(f"    C={C}: fwd={tot_f:5.2f} rev={tot_r:5.2f} ({det})", flush=True)


def main():
    t0 = time.time()
    measure_exact_game_add_costs()

    C = load_or_build_cache()
    x, k_route, q_in, dr_in, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
    off_u = offset(x).astype(np.uint64) << 61
    v_val = q_in - 128
    h_skip = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]

    D_skip = C["D18_a15"] ^ cx
    _, P_skip = div2_18_fast(q_in, D_skip, "s", "mux")
    U_skip = 2 * P_skip + h_skip[(P_skip >> 7) + 2048]
    y_skip, r_skip = bm_opt.adjusted(q_in, U_skip, k_route, taps=bm_opt.DEFAULT_TAPS)

    # First: SANITY CHECK skip baseline margin! (Must match 40,032,813 with skip_obs!)
    print("\n=== 2. BASELINE 3.13M LP SANITY CHECK ===", flush=True)
    w_sk = skip_obs(y_skip, k_route)
    m_sk, wx_sk, _, _, lp_sk, it_sk = solve_lp_3m_exact(w_sk, k_route, target, tol, off_units=off_u)
    print(f"  skip + r160 + skip_obs      : M33={m_sk:+12,d} (wx={wx_sk+1}, gap={lp_sk-m_sk:.1f}, it={it_sk})", flush=True)
    w_lin = observable_lin(y_skip, k_route)
    m_lin, wx_lin, _, _, lp_lin, it_lin = solve_lp_3m_exact(w_lin, k_route, target, tol, off_units=off_u)
    print(f"  skip + r160 + observable_lin: M33={m_lin:+12,d} (wx={wx_lin+1}, gap={lp_lin-m_lin:.1f}, it={it_lin})", flush=True)
    # Diagnose why probe_abc_exact saw -62B earlier!
    y_raw, _ = skip_main(q_in, U_skip)
    w_raw = observable_lin(y_raw, k_route)
    m_raw, wx_raw, _, _, _, _ = solve_lp_3m_exact(w_raw, k_route, target, tol, off_units=off_u)
    print(f"  skip (raw U) + observable_lin: M33={m_raw:+12,d} (wx={wx_raw+1})", flush=True)
    y_raw_ev, _ = skip_main(q_in, U_skip & ~1)
    m_ev, wx_ev, _, _, _, _ = solve_lp_3m_exact(observable_lin(y_raw_ev, k_route), k_route, target, tol, off_units=off_u)
    print(f"  skip (U&~1)  + observable_lin: M33={m_ev:+12,d} (wx={wx_ev+1})", flush=True)
    # Check x = 1..16 y_raw vs y_skip!
    if m_raw < 0:
        err_raw = ((w_raw[:16].astype(np.uint64) << 28) + off_u[:16] - target[:16]).view(np.int64)
        print("  x=1..16 check:", [(int(x[i]), int(k_route[i]), int(U_skip[i]), int(y_raw[i]), int(err_raw[i]), int(tol[i])) for i in range(16)], flush=True)

    # =========================================================================
    # 3. END.router FREE=3 WIRE-BORROW AUDIT (v[2], v[1], v[0], reg[0], reg[1])!
    # =========================================================================
    print("\n=== 3. END.router FREE=3 WIRE-BORROW AUDIT (3,133,452 inputs) ===", flush=True)
    # Wires live entering END.router: word[0..24] (y[0..24]), v[0..2] (q15, q16, q17), reg[0..1] (r_end[0..1]), F[0..3]!
    # 3a. v[2] = q17 from (w19..w25) alone (7 bits) and from (v[0..1], w19..w25) (9 bits) and (v[1], w19..w25) (8 bits)!
    y_hi7 = (y_skip >> 18) & 0x7F   # y[18..24] = w19..w25 (7 bits!)
    y_hi6 = (y_skip >> 19) & 0x3F   # y[19..24] = w20..w25 (6 bits!)
    y_hi8 = (y_skip >> 17) & 0xFF   # y[17..24] = w18..w25 (8 bits!)
    q17 = (v_val >> 2) & 1
    q16 = (v_val >> 1) & 1
    q15 = v_val & 1
    for lbl, nv, xin, yout in [
        ("v[2]=q17 from w20..w25 (6b)",           6, y_hi6, q17),
        ("v[2]=q17 from w19..w25 (7b)",           7, y_hi7, q17),
        ("v[2]=q17 from w18..w25 (8b)",           8, y_hi8, q17),
        ("v[2]=q17 from (v[1], w19..w25) (8b)",   8, (q16 << 7) | y_hi7, q17),
        ("v[2]=q17 from (v[0..1], w19..w25) (9b)",9, ((v_val & 3) << 7) | y_hi7, q17),
        ("v[2]=q17 from (v[0..1], w18..w25)(10b)",10,((v_val & 3) << 8) | y_hi8, q17),
        ("v[1]=q16 from (v[2], w18..w25) (9b)",   9, (q17 << 8) | y_hi8, q16),
        ("v[1]=q16 from (v[2], v[0], w17..25)",  11, ((q17 << 10) | (q15 << 9) | ((y_skip >> 16) & 0x1FF)), q16),
    ]:
        # Skip anf_summary degree if >9 vars (just check conflicts & care!)
        if nv <= 9:
            info = anf_summary(nv, xin, yout)
        else:
            mp = {}; conf = 0
            for a, b in zip(xin.tolist(), yout.tolist()):
                if a in mp and mp[a] != b: conf += 1
                mp[a] = b
            info = dict(conflicts=conf, care=len(mp), total=1 << nv)
        print(f"  {lbl:40s}: {info}", flush=True)

    # Check if r_end[0] or r_end[1] has conflicts on (y_skip, v[0..2])!
    for bit_r in (0, 1):
        rb = (r_skip >> bit_r) & 1
        key_yv = ((y_skip & ((1 << 25) - 1)) << 3) | (v_val & 7)
        o = np.argsort(key_yv)
        ks = key_yv[o]; rs = rb[o]
        conf = int(np.count_nonzero((ks[1:] == ks[:-1]) & (rs[1:] != rs[:-1])))
        print(f"  r_end[{bit_r}] conflicts on (y[0..24], v[0..2]): {conf}", flush=True)

    # Check if q17 + q18 JOINTLY from (v[1], w19..w25) -> Wait: q18 from (w19..w25) directly (NO q17!)!
    q18 = (v_val >> 3) & 1
    for lbl, nv, xin in [
        ("v[3]=q18 from w20..w25 (6b, NO q17!)",  6, y_hi6),
        ("v[3]=q18 from w19..w25 (7b, NO q17!)",  7, y_hi7),
        ("v[3]=q18 from w18..w25 (8b, NO q17!)",  8, y_hi8),
        ("v[3]=q18 from (v[1], w19..w25) (8b)",   8, (q16 << 7) | y_hi7),
    ]:
        print(f"  {lbl:40s}: {anf_summary(nv, xin, q18)}", flush=True)

    # =========================================================================
    # 4. TRACK (b) & TRACK (c) EXACT 3.13M LP SCREEN (FIXED!)
    # =========================================================================
    print("\n=== 4. TRACK (b): EXACT 3.13M BM_TAIL SCREEN (using exact numeric_main logic!) ===", flush=True)
    _, D19_h5, ov1 = _div1_hyb_f6_inline(q_in, dr_in, K=5, rows=18, cut_mode="1ms", bias_uK=0)
    assert not ov1
    P_h5, ov2 = _div2_d19_inline(q_in, D19_h5 ^ cx, mode="f1_dm1_s")
    assert not ov2
    U_h5 = 2 * P_h5 + h_skip[(P_h5 >> 7) + 2048]

    def bm_tail_sim(q, u, j3_mode="mux", j6_low=0, j7_mode="exact"):
        d = 2 * q + 1
        v = (1 << 27) + u
        h = v // (2 * d)
        v = v - (2 * h + 1) * d
        y = 2 * h + (v >= 0)
        for i in range(1, 8):
            s = (v < 0).astype(np.int64)
            if i == 2: ref = s
            a = (d >> (i - 1)) & 1
            b = (d >> max(0, i - 2)) & 1
            if i == 1: c_in = s; p = 0
            elif i == 2: c_in = 1 - s; p = 0
            elif i == 3:
                c_in = np.where(s == ref, b, a) if j3_mode == "mux" else (a if j3_mode == "dm1" else b)
                p = 0
            elif i <= 5: c_in = a; p = 0
            elif i == 6:
                c_in = ((d >> 6) & 1) if j6_low == 1 else a
                p = j6_low
            else:
                if j7_mode == "drop":
                    # No j=7 CCX: reg[2] keeps bit 2 of v (v >= 0 already set!)
                    y = y * 2 + (v >= 0)
                    continue
                c_in = (d >> 7) & 1; p = 1
            v -= (1 - 2 * s) * (((d >> (i + p)) + c_in) << p)
            m = 1 << (10 - i)
            v = v & (m - 1)
            v = np.where(v >= (m >> 1), v - m, v)
            y = y * 2 + (v >= 0)
        return y

    # Verify bm_tail_sim exact matches skip_main bit-for-bit!
    y_chk0, _ = skip_main(q_in[:10000], U_skip[:10000])
    assert np.array_equal(bm_tail_sim(q_in[:10000], U_skip[:10000]), y_chk0), "bm_tail_sim mismatch!"

    def eval_rel_and_fix(label, U_arr, j3m="mux", j6l=0, j7m="exact", use_skip_obs=False, start_ix=0):
        qs = q_in[start_ix:]; ks = k_route[start_ix:]; ts = target[start_ix:]; tols = tol[start_ix:]; offs = off_u[start_ix:]
        Us = U_arr[start_ix:]
        obs = skip_obs if use_skip_obs else observable_lin
        y_orig = bm_tail_sim(qs, Us, j3m, j6l, j7m)
        y0 = bm_tail_sim(qs, Us & ~1, j3m, j6l, j7m)
        y1 = bm_tail_sim(qs, (Us & ~1) | 1, j3m, j6l, j7m)
        w_orig = obs(y_orig, ks); w0 = obs(y0, ks); w1 = obs(y1, ks)
        m_fix, wx_fix, _, _, _, _ = solve_lp_3m_exact(w_orig, ks, ts, tols, off_units=offs)
        e0 = ((w0.astype(np.uint64) << 28) + offs - ts).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) + offs - ts).view(np.int64)
        med = int(np.median(e0))
        pick = np.abs(e1 - med) < np.abs(e0 - med)
        lut_b = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11)[None, :]) & 1)
        for _ in range(3):
            wb = np.where(pick, w1, w0)
            mr, wxr, dr, br, _, _ = solve_lp_3m_exact(wb, ks, ts, tols, off_units=offs)
            L0, L1, L2 = lut_b @ dr[0:11], lut_b @ dr[11:22], lut_b @ dr[22:33]
            z0 = e0 + br + L0[w0 & 0x7FF] + L1[(w0 >> 11) & 0x7FF] + L2[(w0 >> 22) & 0x7FF]
            z1 = e1 + br + L0[w1 & 0x7FF] + L1[(w1 >> 11) & 0x7FF] + L2[(w1 >> 22) & 0x7FF]
            np1 = np.abs(z1) < np.abs(z0)
            if np.array_equal(np1, pick): break
            pick = np1
        print(
            f"  {label:38s} | fix={m_fix:+11,d} ({phase_charge(m_fix):6.2f}T, wx={wx_fix+1+start_ix:7d}) | "
            f"relU0={mr:+11,d} ({phase_charge(mr):6.2f}T, wx={wxr+1+start_ix:7d})",
            flush=True,
        )

    # First check skip_U with skip_obs vs observable_lin on ALL 3.13M AND on x >= 4!
    eval_rel_and_fix("skip_U exact (ALL 3.13M, skip_obs)", U_skip, use_skip_obs=True, start_ix=0)
    eval_rel_and_fix("skip_U exact (ALL 3.13M, obs_lin)",  U_skip, use_skip_obs=False, start_ix=0)
    eval_rel_and_fix("skip_U exact (x>=4,    obs_lin)",  U_skip, use_skip_obs=False, start_ix=3)

    # Now HYB K5 F6 r18 + D2_f1_dm1_s BM_TAIL ablations (x >= 4 and ALL 3.13M)!
    print("\n  [HYB K5 F6 r18 + D2_f1_dm1_s (~490T front!) BM_TAIL ablations (x >= 4, obs_lin)]", flush=True)
    eval_rel_and_fix("HYB_K5_F6 exact BM_TAIL (base)",     U_h5, "mux", 0, "exact", False, start_ix=3)
    eval_rel_and_fix("HYB_K5_F6 j6 low=1 (-2.0 T)",        U_h5, "mux", 1, "exact", False, start_ix=3)
    eval_rel_and_fix("HYB_K5_F6 j3=dm1 (-2.5 T)",          U_h5, "dm1", 0, "exact", False, start_ix=3)
    eval_rel_and_fix("HYB_K5_F6 j3=dm2 (-2.5 T)",          U_h5, "dm2", 0, "exact", False, start_ix=3)
    eval_rel_and_fix("HYB_K5_F6 j3=dm1 + j6 low=1 (-4.5T)",U_h5, "dm1", 1, "exact", False, start_ix=3)
    eval_rel_and_fix("HYB_K5_F6 j7=drop (-2.0 T)",         U_h5, "mux", 0, "drop",  False, start_ix=3)

    # =========================================================================
    # 5. TRACK (c): DIV2 (< 230 T!) ON skip D18 AND HYB K4/K5 D18/D19!
    # =========================================================================
    print("\n=== 5. TRACK (c): EXACT 3.13M DIV2 PARETO (x >= 4, obs_lin) ===", flush=True)
    for lbl, D_raw, d2m, j10 in [
        ("CR_a15 D18 + D2_mux_s (243T)",   C["D18_a15"], "mux", "s"),
        ("CR_a15 D18 + D2_mux_1ms (243T)", C["D18_a15"], "mux", "1ms"),
        ("CR_a15 D18 + D2_m17_s (241T)",   C["D18_a15"], "m17", "s"),
        ("CR_a15 D18 + D2_m17_1ms (241T)", C["D18_a15"], "m17", "1ms"),
        ("CR_a16 D18 + D2_m17_1ms (241T)", C["D18_a16"], "m17", "1ms"),
        ("CR_a16 D18 + D2_dm1_1ms (228T)", C["D18_a16"], "dm1", "1ms"),
    ]:
        _, P19 = div2_18_fast(q_in, D_raw ^ cx, j10_mode=j10, mode=d2m)
        U = 2 * P19 + h_skip[(P19 >> 7) + 2048]
        eval_rel_and_fix(lbl, U, "mux", 0, "exact", False, start_ix=3)

    # Also test HYB K5 F6 r18 + D2_f0_s (~216 T DIV2!) & D2_f1_dm1_s (~228 T DIV2!) & HYB K4 F6 r18!
    for lbl, K_h, cm_h, bu_h, d2_m in [
        ("HYB_K5_F6_1ms + D2_19_f1_dm1_s (~228T)",  5, "1ms",  0, "f1_dm1_s"),
        ("HYB_K5_F6_1ms + D2_19_f0_s (~216T!)",     5, "1ms",  0, "f0_s"),
        ("HYB_K4_F6_1ms_b-1 + D2_19_f1_dm1_1ms",    4, "1ms", -1, "f1_dm1_1ms"),
        ("HYB_K4_F6_1ms_b0  + D2_19_f1_dm1_s",      4, "1ms",  0, "f1_dm1_s"),
    ]:
        _, D19, ov1 = _div1_hyb_f6_inline(q_in, dr_in, K=K_h, rows=18, cut_mode=cm_h, bias_uK=bu_h)
        P19, ov2 = _div2_d19_inline(q_in, D19 ^ cx, mode=d2_m)
        assert not ov1 and not ov2
        U = 2 * P19 + h_skip[(P19 >> 7) + 2048]
        eval_rel_and_fix(lbl, U, "mux", 0, "exact", False, start_ix=3)

    print(f"\nALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
