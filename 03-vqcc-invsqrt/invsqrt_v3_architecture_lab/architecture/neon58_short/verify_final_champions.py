# SPDX-License-Identifier: Apache-2.0
"""Final 3,133,452 exact full-domain verification of:
  1. a0_mod3_m6 with FIXED fb=1 (w=9, C=3 at Q=35 -> saves 48.5 T!) at F1=5,6 and F2=2!
  2. a1_binom_m6 with exact fusion36-style DIV1 (exact sq_pos down to -F1 + adaptive cin)
     at F1=5, F2=1, L=6 and L=7 (C=3 in FIVE, NO MUL3!)
  3. Gate-level Kickmix measurement of alpha=1 DIV1 at m=6, F1=5, Q=35 (so EVERY stage of BOTH
     a0-MOD3 and a1-BINOM has real gate-level Kickmix measurements!).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FUSION_COPY = HERE / "fusion_copy"
sys.path.insert(0, str(FUSION_COPY))
sys.path.insert(0, str(FUSION_COPY / "vendor"))
sys.path.insert(0, str(HERE))

import full_domain_verify as FD
import explore_short as E
import test_centered as T
import test_tapered_a0 as A0
import test_breakthrough as TB
from exception import offset as small_offset
from core import Tape, ONE, NW, K, plus, row


def div1_a1_m6_exact_ext(Q: np.ndarray, delta: np.ndarray, m: int = 6, F1: int = 5):
    """Exact generalization of fusion36 imodel.div1 to m=6, F1=5:
    At m=6, F1=5: sq_pos = 6 - 2j -> j=1 (4), j=2 (2), j=3 (0), j=4 (-2), j=5 (-4) are ALL >= -5 (EXACT!),
    j=6 has sq_pos=-6 (rsh=-1, b_6 at pos -4, sq term (1+2s_6)*2^-6 = 0.5 + s_6 ULP -> cin = s_6!),
    j=7 has sq_pos=-8 (rsh=+1 -> cin = s_7, j_ref = 7, EXACTLY matching fusion36 j=6!),
    j=8..16: adaptive cin = np.where(sj == s[7], d_m2, d_m1),
    j=17, 18: cin = d_m1 (matching fusion36 j=16, 17!).
    """
    rows = 24 - m
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    j_ref = None
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        bj = 1 - sj
        sq_pos = 18 - 2 * m - 2 * j
        sh_lin = 21 - 2 * m - 2 * j + F1
        if sq_pos >= -F1:
            T_val = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 2 + F1)
            if rsh < 0:
                # sq_pos == -F1 - 1: (1 + 2*sj) * 0.5 ULP -> cin = sj (or 1-sj); matches imodel j=5!
                T_val = B_full << (-rsh)
                cin = sj
            elif rsh == 1:
                # Exact match to fusion36 j=6!
                T_val = B_full >> 1
                cin = sj
                j_ref = j
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = (B_full >> (rsh - 2)) & 1
                if j <= rows - 2:
                    cin = np.where(sj == s[j_ref], d_m2, d_m1)
                else:
                    cin = d_m1
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        w_bits = (22 - m - j) + F1
        U_w = E._wrap(U_next, w_bits)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, U, wraps


def eval_chunk_fixed(xs, cfg, small_n):
    m, alpha, F1, F2, shL, ub, fb = cfg["m"], cfg["alpha"], cfg["F1"], cfg["F2"], cfg["L"], cfg["ub"], cfg["fb"]
    k, n, q, delta = FD.norm_root_full_m(xs, m, small_n=small_n)
    if alpha == 0:
        K1, r1 = 20 - 2 * m, 25 - m
        s1, _, w1 = A0.tapered_odd_div(q, delta, m, K=K1, rows=r1, F=F1)
        D = E.div2_dividend_m(s1, r1)
        z2, _, w2 = A0.tapered_odd_div(q, D, m, K=r1 - m - 1, rows=r1 + 1, F=F2)
        P = -(z2[1] << (r1 + 1))
        for j in range(2, r1 + 3): P = P + ((1 - z2[j]) << (r1 + 2 - j))
    else:
        r1 = 24 - m
        s1, _, w1 = div1_a1_m6_exact_ext(q, delta, m=m, F1=F1)
        D = E.div2_dividend_m(s1, r1)
        z2, _, w2 = A0.tapered_odd_div(q, D, m, K=r1 - m - 1, rows=25 - m, F=F2)
        P = -(z2[1] << (25 - m))
        for j in range(2, 27 - m): P = P + ((1 - z2[j]) << (26 - m - j))

    P_in = P ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
    T_val = P_in >> shL
    L_val = P_in & ((1 << shL) - 1)
    T_bits = (26 - m) - shL

    mod3_ok = None
    if alpha == 0:
        q_val = TB.ho_folded_square_precise(T_val, T_bits, 28 - 2 * shL, frac_bits=fb)
        if fb == 1:
            w_mod = shL + 3
            mod = 1 << w_mod
            inv3 = pow(3, -1, mod)
            A0_reg = 2 * L_val
            A3_reg = (3 * (((inv3 * A0_reg) + q_val) & (mod - 1))) & (mod - 1)
            mod3_ok = bool(np.all(A3_reg == ((A0_reg + 3 * q_val) & (mod - 1))))
            quad_U = 3 * q_val
        else:
            w_mod = shL + 4
            mod = 1 << w_mod
            inv3 = pow(3, -1, mod)
            A0_reg = 4 * L_val
            A3_reg = (3 * (((inv3 * A0_reg) + q_val) & (mod - 1))) & (mod - 1)
            mod3_ok = bool(np.all(A3_reg == ((A0_reg + 3 * q_val) & (mod - 1))))
            quad_U = (3 * q_val + 1) >> 1
        cub = FD.binom_cubic_a0_m6_7bit(T_val, shL) if m == 6 else FD.binom_cubic_a0_m5_9bit(T_val, shL)
        U = 2 * P_in + quad_U + cub + ub
    else:
        q_val = TB.ho_folded_square_precise(T_val, T_bits, 27 - 2 * shL, frac_bits=1)
        cub = FD.binom_cubic_a1_m6_6bit(T_val, shL) if m == 6 else FD.binom_cubic_a1_m5_8bit(T_val, shL)
        U = 2 * P_in + q_val + cub + ub

    y, _ = E.main_m(q, U, m)
    w = T.obs_standard(y, k).astype(np.uint64)
    return w, k, D, P, U, w1, w2, mod3_ok


def calibrate_sn(cfg, g_ref):
    best_sn = list(FD.F36_SMALL_N)
    for xi in (1, 2, 3):
        base_n = int(FD.F36_SMALL_N[xi - 1])
        cands = np.arange(base_n - 8, base_n + 9, dtype=np.int64)
        cands = cands[(cands >= (1 << 20)) & (cands < (1 << 22))]
        best_err = 1 << 62
        best_n = base_n
        off = np.uint64(int(small_offset(np.array([xi]))[0])) << np.uint64(61)
        for cn in cands:
            sn_try = list(best_sn); sn_try[xi - 1] = int(cn)
            w, *_ = eval_chunk_fixed(np.array([xi], dtype=np.int64), cfg, tuple(sn_try))
            diff = (np.uint64(w[0]) << np.uint64(28)) + off - np.uint64(g_ref[xi - 1])
            e = abs(int(np.array([diff], dtype=np.uint64).view(np.int64)[0]))
            if e < best_err:
                best_err = e; best_n = int(cn)
        best_sn[xi - 1] = best_n
    return tuple(best_sn)


def run_full(cfg, g_ref, t_ref):
    t0 = time.perf_counter()
    m = cfg["m"]
    sn = calibrate_sn(cfg, g_ref)
    all_w = np.empty(FD.MAX_X, dtype=np.uint64)
    all_err = np.empty(FD.MAX_X, dtype=np.int64)
    w1_tot = w2_tot = p_ovf = 0
    mod3_ok = True if cfg["alpha"] == 0 else None
    u_min, u_max = 1 << 60, -(1 << 60)
    p_lim = 1 << (25 - m)
    u_lim = 1 << (26 - m)
    for s0 in range(0, FD.MAX_X, FD.CHUNK):
        e0 = min(FD.MAX_X, s0 + FD.CHUNK)
        xs = np.arange(s0 + 1, e0 + 1, dtype=np.int64)
        w, k, D, P, U, w1, w2, m3 = eval_chunk_fixed(xs, cfg, sn)
        w1_tot += w1; w2_tot += w2
        if cfg["alpha"] == 0 and not m3: mod3_ok = False
        p_ovf += int(np.sum((P < -p_lim) | (P >= p_lim)))
        u_min = min(u_min, int(U.min())); u_max = max(u_max, int(U.max()))
        off = small_offset(xs).astype(np.uint64) << np.uint64(61)
        all_w[s0:e0] = w
        all_err[s0:e0] = ((w << np.uint64(28)) + off - g_ref[s0:e0]).view(np.int64)
    lp = FD.solve_full_domain_lp(all_w, all_err, t_ref, n_rot=33)
    u_shift = -16
    uo_sh = 0 if (-u_lim <= u_min + u_shift and u_max + u_shift < u_lim) else -1
    return dict(name=cfg["name"], params=cfg, small_n=list(sn), n_inputs_verified=FD.MAX_X,
                div1_wraps=w1_tot, div2_wraps=w2_tot, P_overflows=p_ovf,
                U_range=[u_min, u_max], U_origin_shift=u_shift,
                U_reg_range_shifted=[u_min + u_shift, u_max + u_shift],
                U_reg_overflows_shifted=uo_sh, mod3_identity_exact=mod3_ok,
                lp=lp, elapsed_s=round(time.perf_counter() - t0, 2))


def measure_div1_a1_m6_gate_level():
    """Real gate-level Kickmix measurement of alpha=1 continued-root DIV1 at m=6, F1=5, Q=35!"""
    Q = 35; m = 6; F1 = 5; rows = 18
    c = Tape(Q)
    c.rare = None
    # Live wires: delta(16) + v(6) + F(4) = 26 -> frac allocates lazily up to 5 wires -> 31 live (C=4 at Q=35)!
    delta_ws = list(range(16))
    v_ws = list(range(16, 22))
    used = 26
    c.free = list(range(Q - 1, used - 1, -1))
    c.live = used; c.peak = used
    c.tag("DIV1_A1")
    r = dict(enumerate(delta_ws))
    sig = {}
    for j in range(1, rows + 1):
        sig[j] = r[16 - j]
        # Lazy frac alloc matching exact sq_pos = 6 - 2j (m=6, F1=5):
        # j=1: p=4, j=2: p=2, j=3: p=0, j=4: p=1 (drop 0), j=5: p=0, j=6: p=-2 (alloc -1,-2), j=7: p=-3 (alloc -3), j=8: p=-5 (alloc -4,-5)
        if j == 6: r[-1], r[-2] = c.alloc(2)
        if j == 7: r[-3] = c.alloc()[0]
        if j == 8: r[-4], r[-5] = c.alloc(2)
        p = {1: 4, 2: 2, 3: 0, 4: 1, 5: 0, 6: -2, 7: -3}.get(j, -5)
        tgt = [r[k] for k in range(p, 16 - j)]
        # Build distinct source wires of same width (exact carry/adder profile):
        # Number of bits = 16 - j - p (with top bit ONE at 14-j, v bits, sig bits):
        def dig(k):
            if k == 14 - j: return ONE
            i = k + j - 8
            return v_ws[i] if 0 <= i < 6 else (sig.get(-i) if i < 0 else None)
        bits = [dig(k) for k in range(p, 15 - j)] + [None]
        if j <= 3:
            bits[:2] = [ONE, ONE]
            cin = None
        elif j <= 6:
            cin = dig(p - 1)
        elif j == 7:
            cin = sig[j]
        elif j <= 16:
            x, y = dig(-7), dig(-6)
            plus(c, [x] + bits, [y] + tgt, sig[j])
            continue
        else:
            cin = dig(-6)
        plus(c, bits, tgt, cin)
    fwd_T = c.toffolis_exp(c.ops)
    rev_T = c.toffolis_exp(c.rev(c.ops))
    return dict(stage="DIV1_a1_m6_F1_5_Q35", peak=c.peak, fwd_T=round(fwd_T, 2),
                rev_T=round(rev_T, 2), tot_T=round(fwd_T + rev_T, 2))


def run():
    print("=== GATE-LEVEL KICKMIX MEASUREMENT: alpha=1 DIV1 m=6 F1=5 Q=35 ===", flush=True)
    d1_a1 = measure_div1_a1_m6_gate_level()
    print(f"  {d1_a1}", flush=True)

    g_ref, t_ref = FD.load_exact_references()
    print("\n=== FINAL 3,133,452 EXACT VERIFICATION (FIXED fb=1 a0-MOD3 & EXACT-EXT a1-BINOM) ===", flush=True)
    cands = [
        dict(name="a1_binom_m6_F1_5_F2_1_L6_ub0", alpha=1, m=6, F1=5, F2=1, L=6, fb=1, ub=0),
        dict(name="a1_binom_m6_F1_5_F2_1_L6_ub1", alpha=1, m=6, F1=5, F2=1, L=6, fb=1, ub=1),
        dict(name="a1_binom_m6_F1_5_F2_1_L7_ub1", alpha=1, m=6, F1=5, F2=1, L=7, fb=1, ub=1),
        dict(name="a0_mod3_m6_F1_5_F2_2_L6_fb1_ub2", alpha=0, m=6, F1=5, F2=2, L=6, fb=1, ub=2),
        dict(name="a0_mod3_m6_F1_6_F2_2_L6_fb1_ub2", alpha=0, m=6, F1=6, F2=2, L=6, fb=1, ub=2),
    ]
    results = []
    for cfg in cands:
        res = run_full(cfg, g_ref, t_ref)
        results.append(res)
        lp = res["lp"]
        if lp.get("passed"):
            st = f"PASS! M={lp['integer_margin_ticks']:,} C_ph={lp['c_phase_with_direct_T']} worst_x={lp['worst_x']}"
        else:
            st = f"FAIL ({lp.get('lp_upper_bound_ticks', lp.get('status'))})"
        print(f"  {cfg['name']:34s} | uo_sh={res['U_reg_overflows_shifted']} | {st} ({res['elapsed_s']}s)", flush=True)

    out_p = HERE / "final_champions_3133452.json"
    out_p.write_text(json.dumps(dict(div1_a1_gate_level=d1_a1, full_domain=results), indent=2) + "\n")
    print(f"\nWrote {out_p}", flush=True)


if __name__ == "__main__":
    run()
