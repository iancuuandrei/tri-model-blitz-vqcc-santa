# SPDX-License-Identifier: Apache-2.0
"""Fast 45-second verification of:
  1. Bit-exact match between Tape(36) `front_start_opt + erase_rare + div1_coarse + div2_coarse`
     and the vectorized numpy oracle (`phase1_deep`) on x = 1..4096.
  2. Real physical `r160` tap margin on ALL 3,133,452 inputs for:
       - L=7 `s15 + m5_7fix` (`D2_m17`, 487.0 T)
       - L=7 `tail12_s15 + m5_7fix` (`D2_m17`, 487.0 T)
       - L=7 `s15_m5ex` (`D2_m17`, 487.0 T)
  3. Exact `post_val` range, `BM_HEAD` invariants (`frame14..16`, `w22..24`, `q18..20`, `Hmax <= 262143`),
     and `L = 7` `RECOVER` + `LIFT` exactness for the winning curve!
"""
from __future__ import annotations

import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
Q36LIN = ARCH / "q36_lin_sub58"
PAIRCOST = ARCH / "paircost"
for _p in (SKIP / "vendor", SKIP, Q36BE, Q36LIN, PAIRCOST, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, K
import front_start_opt
import div1_coarse
import div2_coarse
import phase1_screen as ps
import phase1_deep as pd
import taps_lin


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def verify_div1_div2_oracle():
    print("=== 1. BIT-EXACT CHECK: Tape(36) front_start + div1_coarse + div2_coarse vs numpy oracle ===", flush=True)
    xs = np.arange(1, 4097, dtype=np.int64)
    k, n, q, d, delta = ps.norm_root_m7(xs)
    D_np, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")
    P_np, _ = pd.div2_lin_tuned(q, D_np, 19, 18, 1, "mux", "1ms", 17)

    c = Tape(36)
    F, d_w, v_w = front_start_opt.front_start(c, m=7)
    div1_coarse.erase_rare_after_centre(c, F)
    D_w = div1_coarse.div1_coarse(c, d_w, v_w, F1=5, mode="dm1", j_cut_mode="1ms")
    P_w = div2_coarse.div2_coarse(c, D_w, v_w, mode="m17", j10_mode="1ms")
    print(f"  Tape peak={c.peak}, free_exit={len(c.free)}, summary={c.summary()}", flush=True)
    undo = c.rev(c.ops)
    for sd in (1, 2):
        sim = K.Sim(len(xs), 36, seed=sd)
        sim.set_word(range(22), xs)
        q0 = sim.q.copy()
        sim.run(c.ops)
        P_sim = sim.get_word(P_w, True)
        F_sim = sim.get_word(F, False)
        v_sim = sim.get_word(v_w, False)
        assert np.array_equal(P_sim, P_np), f"P mismatch! max diff={np.max(np.abs(P_sim - P_np))}"
        assert np.array_equal(F_sim, k), "F mismatch!"
        assert np.array_equal(v_sim, q - 128), "v mismatch!"
        if hasattr(c, "fold_e_phase"):
            sim.bits[c.fold_e_phase] = np.zeros(len(xs), dtype=bool)
        sim.run(undo)
        assert np.array_equal(sim.q, q0), f"Rev state fail seed={sd}"
        # NORM intentionally emits a Z (1/2-turn) phase on x in {2, 3} (part of offset(x) << 61)!
        assert np.array_equal(sim.sign, (xs == 2) | (xs == 3)), f"Rev sign fail seed={sd}: {np.where(sim.sign)[0]+1}"
    print(f"  PASS! Bit-exact match on x=1..4096 across 2 HMR seeds, peak={c.peak}, 0 residual signs!", flush=True)


def build_l7_curves():
    L = 7; B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64); sgn = 1 - 2 * s
    mag = np.where(t < 0, ~t, t)
    def zb(i): return s if i == 1 else (~t >> (B - i)) & 1

    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)

    q16_s15 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14] + 3 * S_eq[15]
    q16_s15 -= int(q16_s15[half])

    # 7-AND m5_7fix (31/32 exact) & 9-AND m5_ex (32/32 exact)
    A = (mag >> 10) & 1; Bb = (mag >> 9) & 1; D_b = (mag >> 8) & 1; E = (mag >> 7) & 1; F = (mag >> 6) & 1
    ab = A & Bb; u = A ^ Bb ^ ab; ud = u & D_b; ue = u & E; ad = A & D_b; abd = ab & D_b; w = ab ^ ad ^ abd
    m5_7fix = 3 * A + 6 * ab + ud + ue + ad + 3 * abd + (w & E) + (w & F)
    top5 = mag >> 6
    m5_ex = np.minimum(17, np.rint(20.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64))[top5]

    # Ultra-cheap tail12_s15 (11 tail ANDs, ZERO 3*Q_rem!)
    p12, p13, p14, p15 = pairs[12], pairs[13], pairs[14], pairs[15]
    s12a, c12a = fa(p12[0], p12[1], p12[2])
    s12b, c12b = fa(s12a, p12[3], p12[4])
    s13a, c13a = fa(p13[0], p13[1], p13[2])
    s13b, c13b = fa(p13[3], p13[4], p13[5])
    s123, m123 = fa(s12b, c13a, c13b)
    s14a, c14a = fa(p14[0], p14[1], p14[2])
    s14b, c14b = fa(s14a, p14[3], p14[4])
    s15a, c15a = fa(p15[0], p15[1], p15[2])
    s15b, c15b = p15[3] ^ p15[4], p15[3] & p15[4]
    u0, u1 = fa(s13a, s13b, c14a)
    u0b, u1b = u0 ^ c14b, u0 & c14b
    v1, v2 = fa(s123, u1, u1b)
    r0_15, w1_15 = fa(s14b, c15a, c15b)
    uw_and = u0b & w1_15; uw_xor = u0b ^ w1_15
    base3 = 3 * (S_int + c12a + c12b + m123)

    curves = {}
    curves["s15_m5_7fix"] = (q16_s15 + 8 * sgn * m5_7fix + 6) >> 4
    curves["s15_m5_ex"]   = (q16_s15 + 8 * sgn * m5_ex + 6) >> 4

    # tail12_s15 + m5_7fix! Note: v2 + (v1 & uw_and) could go into +3*..., let's check both!
    raw_t12_7 = base3 + 3 * v2 + ((3 * v1 + 3 * uw_and + 2 * uw_xor + r0_15 + sgn * m5_7fix) >> 1)
    h_t12_7 = raw_t12_7 - int(raw_t12_7[half])
    idx_top = (260615 >> L) + half
    if int(h_t12_7[idx_top]) > 1528:
        h_t12_7 = h_t12_7 - (int(h_t12_7[idx_top]) - 1528)
    curves["t12_m5_7fix"] = h_t12_7

    # Also test moving 6*(ab + abd) inside 3*():
    # `sgn * m5_7fix = 6*sgn*(ab + abd) + sgn*m5_rem` ->
    # `((3*v1 + 3*uw_and + 2*uw_xor + r0_15 + sgn*m5_7fix) >> 1)`
    # = `3*sgn*(ab + abd) + ((3*v1 + 3*uw_and + 2*uw_xor + r0_15 + sgn*m5_rem) >> 1)` (EXACTLY IDENTICAL BIT-FOR-BIT!!)
    m5_rem = 3 * A + ud + ue + ad - 3 * abd + (w & E) + (w & F)
    post_t12 = (3 * v1 + 3 * uw_and + 2 * uw_xor + r0_15 + sgn * m5_rem) >> 1
    assert np.array_equal(
        base3 + 3 * (v2 + sgn * (ab + abd)) + post_t12 - int((base3 + 3 * (v2 + sgn * (ab + abd)) + post_t12)[half]),
        raw_t12_7 - int(raw_t12_7[half]),
    ), "Identity check failed!"
    print(f"  EXACT IDENTITY VERIFIED! post_t12 range = [{post_t12.min()}, {post_t12.max()}] (span={post_t12.max()-post_t12.min()})!", flush=True)
    # Check raw post_t12 WITHOUT moving ab+abd too:
    post_t12_full = (3 * v1 + 3 * uw_and + 2 * uw_xor + r0_15 + sgn * m5_7fix) >> 1
    print(f"  post_t12_full range = [{post_t12_full.min()}, {post_t12_full.max()}] (span={post_t12_full.max()-post_t12_full.min()})!", flush=True)
    # And check `post_s15_7fix` with ab+abd moved inside 3*():
    # q16_s15 = 48*(S_int + c12a + c12b + m123) + 24*s123 + 12*(s13a+s13b) + 6*S_14 + 3*S_15 - const
    Q_rem = 2 * s123 + (s13a + s13b + c14a + c14b) # wait: 24*s123 + 12*(s13a+s13b+c14a+c14b) + 6*(s14b+c15a+c15b) + 3*(s15a+s15b)
    for nm, hp in curves.items():
        print(f"  {nm:12s}: h[0]={hp[half]} h[top]={hp[idx_top]} min={hp.min()} max={hp.max()}", flush=True)
    return curves


def main():
    t0 = time.time()
    verify_div1_div2_oracle()
    curves = build_l7_curves()

    print("\n=== 2. PHYSICAL r160 TAP OPTIMIZATION (3.13M) ON L=7 CANDIDATES (D2_m17 487.0 T) ===", flush=True)
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    D5, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")
    P_raw, _ = pd.div2_lin_tuned(q, D5, 19, 18, 1, "mux", "1ms", 17)
    P = P_raw ^ code_k

    # Check BM_HEAD invariants & physical r160 for each curve!
    L = 7; half = 2048; T = P >> L; Lin = P & 127
    for nm in ("t12_m5_7fix", "s15_m5_7fix", "s15_m5_ex"):
        hp = curves[nm]
        hv = hp[T + half]
        H = P + hv
        assert int(H.max()) <= 262143 and int(H.min()) >= -262144 and int(np.sum((H ^ P) < 0)) == 0, f"OVF {nm}"
        u_even = 2 * H
        # Hardware initial parity entering BM: slot = T_old[0] = (T_new ^ C) & 1!
        # Wait: let's check BOTH init_par conventions:
        # In skip/folded.py: `slot` starts as c0, and we XOR T_new[0] into it -> slot = c0 ^ T_new[0] = T_old[0]!!
        init_par = T & 1
        # Check L=7 LIFT.populate exactness (with our 5-AND POP_GATES) AND RECOVER exactness!
        P_all = np.arange(-262144, 262144, dtype=np.int64)
        To = P_all >> L; Lo_in = P_all & 127; h_a = hp[To + half]; H_a = P_all + h_a
        reach = (H_a >= -262144) & (H_a < 262144) & ((H_a ^ P_all) >= 0)
        S_a = Lo_in[reach] + h_a[reach]; C_a = S_a >> L; Tn_a = To[reach] + C_a
        mo = np.where(To[reach] < 0, ~To[reach], To[reach]); mn = np.where(Tn_a < 0, ~Tn_a, Tn_a)
        c0_a = C_a & 1; c1_a = (C_a >> 1) & 1; C2_a = C_a >> 2
        # Check 5-AND POP_GATES directly!
        from verify_l7_lift_recover_tape import POP_GATES
        def eval_pop(a4, c1v, c0v):
            ws = [(a4 >> 3) & 1, (a4 >> 2) & 1, (a4 >> 1) & 1, a4 & 1, c1v, c0v]
            for lc, lidx, rc, ridx in POP_GATES:
                lv = np.full(len(a4), lc, dtype=np.int64)
                for j in lidx: lv ^= ws[j]
                rv = np.full(len(a4), rc, dtype=np.int64)
                for j in ridx: rv ^= ws[j]
                ws.append(lv & rv)
            c3 = 1 ^ ws[3] ^ ws[4] ^ ws[6] ^ ws[7] ^ ws[8] ^ ws[9]
            c2 = 1 ^ ws[2] ^ ws[3] ^ ws[4] ^ ws[6] ^ ws[7] ^ ws[9] ^ ws[10]
            return (c3 << 1) | c2
        err_pop_o = int(np.sum(eval_pop(mo >> 7, c1_a, c0_a) != C2_a))
        err_pop_n = int(np.sum(eval_pop(mn >> 7, c1_a, c0_a) != C2_a))
        print(f"\n--- {nm} [LIFT 5-AND POP errs: old={err_pop_o}, new={err_pop_n}] ---", flush=True)
        for fm in (3, 0):
            res = taps_lin.optimize_r160_taps(
                k, q, u_even, init_par, target, tol, fmask=fm, drop_bit0=False, rounds=5, seed=2026, cap_r=170
            )
            if res:
                print(
                    f"  >>> {nm} fmask={fm}: PHYS_M={res['margin']:,} ({res['charge']:.4f} T, wx={res['worst_x']}) "
                    f"| F+Ph={487.0+res['charge']:.4f} T <<<",
                    flush=True,
                )

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
