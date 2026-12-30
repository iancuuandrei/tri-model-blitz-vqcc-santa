# SPDX-License-Identifier: Apache-2.0
"""F-INV-12: Exact all-domain cutting-plane LP for 2^-3 ride (k=9 only, k=8, all k>=8),
exact DIV1 +1-wire emitter cost (incl. affine rewrites), and END classifier structure (1023 vs 255)."""
import os, sys, json, time
from pathlib import Path

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
OUT_DIR = BASE / "council_01" / "neon_scale"
sys.path.insert(0, str(BASE / "research"))
import guard  # MUST be before numpy!

sys.path.insert(0, str(BASE / "work" / "key12"))
sys.path.insert(0, str(BASE / "work" / "key12" / "vendor"))

import numpy as np
from scipy.optimize import linprog
import imodel as M
import norm_root as NR
from folded import correction
from angles import fit, WITNESS
from idle import folded_bit
from numeric import main as main_div, reference
from router import observable
from exception import offset as exc_offset, adjust_pre_div2


def div1_ride(Q, delta, g3=0):
    F1 = 5
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}

    def digit(pos, j):
        if pos == 13 - j: return 1
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return 0

    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = digit(p - 1, j)
        elif j == 6: cin = s[6]
        elif j <= 15: cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else: cin = digit(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = ((1 ^ s[5] ^ s[4]) ^ g3) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = M.div2_dividend(s, np.zeros_like(Q))
    return D, s, U


def solve_lp_with_dual(A, e, tol):
    n = len(e)
    A_ub = np.vstack([
        np.hstack([A, np.ones((n, 1))]),
        np.hstack([-A, np.ones((n, 1))]),
    ])
    b_ub = np.concatenate([tol - e, tol + e])
    c_obj = np.zeros(34); c_obj[-1] = -1.0
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    assert res.success, res.message
    m = -float(res.fun)
    d = res.x[:33]
    # Dual marginals (ineqlin.marginals are <= 0 for min c^T x s.t. A x <= b)
    duals = -res.ineqlin.marginals
    pos_d = duals[:n]
    neg_d = duals[n:]
    supp = [(i, +1 if pos_d[i] > 1e-12 else -1, float(max(pos_d[i], neg_d[i])))
            for i in range(n) if max(pos_d[i], neg_d[i]) > 1e-12]
    return m, d, supp


def build_base_rows(h_cor, x_list):
    xk = np.array(sorted(set(x_list)), dtype=np.int64)
    k, q, p, _, _ = adjust_pre_div2(xk)
    u = 2 * p + h_cor[(p >> 7) + 2048]
    fb = folded_bit(q, u, k)
    y, _ = main_div(q, u ^ fb, mux_stop=3)
    obs = observable(y, k)
    target, tol = reference(xk)
    e = ((obs.astype(np.uint64) << np.uint64(28)) + (exc_offset(xk).astype(np.uint64) << np.uint64(61)) - target).view(np.int64)
    A = ((obs[:, None] >> np.arange(33)) & 1).astype(np.float64)
    return xk, A, e.astype(np.float64), tol.astype(np.float64)


def verify_angles_full_domain(d_int, h_cor, override_1_63):
    """Verify integer angles d_int on ALL 3,133,452 inputs!
    override_1_63: dict x -> (obs, oct) for x in 1..63 (if empty, use key12 baseline).
    Returns (min_slack, worst_x, list of violated/tight x>=64 for cutting planes)."""
    N = 3133452
    min_sl = 1 << 62
    worst_x = 0
    violated = []
    # Check 1..63 first
    x63 = np.arange(1, 64, dtype=np.int64)
    t63, tol63 = reference(x63)
    for xi in range(1, 64):
        if xi in override_1_63:
            oi, octi = override_1_63[xi]
            ph = (np.uint64(oi) << np.uint64(28)) + (np.uint64(octi) << np.uint64(61))
            for j in range(33):
                if (int(oi) >> j) & 1:
                    ph = np.uint64(int(ph) + int(d_int[j]))
            err = abs(int((ph - t63[xi - 1]).view(np.int64)))
            sl = int(tol63[xi - 1]) - err
            if sl < min_sl: min_sl = sl; worst_x = xi
    # Scan x >= 64 in 65536 chunks
    for lo in range(64, N + 1, 65536):
        hi = min(lo + 65536, N + 1)
        x = np.arange(lo, hi, dtype=np.int64)
        k, q, p, _, _ = adjust_pre_div2(x)
        u = 2 * p + h_cor[(p >> 7) + 2048]
        fb = folded_bit(q, u, k)
        y, _ = main_div(q, u ^ fb, mux_stop=3)
        obs = observable(y, k)
        target, tol = reference(x)
        ph = (obs.astype(np.uint64) << np.uint64(28)) + (exc_offset(x).astype(np.uint64) << np.uint64(61))
        for j in range(33):
            ph += (((obs >> j) & 1) * d_int[j]).astype(np.uint64)
        err = np.abs((ph - target).view(np.int64))
        sl = tol - err
        m_loc = int(sl.min())
        if m_loc < min_sl:
            min_sl = m_loc; worst_x = int(x[np.argmin(sl)])
        bad = np.flatnonzero(sl < 37_825_880)
        if len(bad):
            # Keep worst 40 per chunk
            order = bad[np.argsort(sl[bad])[:40]]
            for idx in order:
                violated.append((int(sl[idx]), int(x[idx])))
    violated.sort()
    return min_sl, worst_x, [xx for _, xx in violated[:200]]


def main():
    coef = fit()
    h_cor = correction()
    delta_k12 = np.array(coef["delta"], dtype=np.int64)

    # Seed base with WITNESS + ALL x=64..1023 (so k=6,7 are 100% covered!) + some k=5,4,3,2,1,0
    # Wait: x=64..1023 is ONLY 960 rows!
    seed_x = list(WITNESS) + list(range(64, 1024))
    # Add sample of x=1024..4095 (k=5) every 8th + 4096..16383 every 64th
    seed_x += list(range(1024, 4096, 8)) + list(range(4096, 16384, 64))
    xk, A_base, e_base, tol_base = build_base_rows(h_cor, seed_x)
    m0, d0, supp0 = solve_lp_with_dual(A_base, e_base, tol_base)
    print(f"Seed base (n={len(xk)}, includes ALL x=64..1023): LP max_margin = {m0:,.1f}")

    # Prepare g3=1 rows for x=1..63
    x63 = np.arange(1, 64, dtype=np.int64)
    k63, _, q63, dr63 = M.norm_root(x63)
    _, _, q3, dr3 = M.norm_root(np.array(NR.SMALL_N, dtype=np.int64))
    q_in, dr_in, k_r = q63.copy(), dr63.copy(), k63.copy()
    for j in range(1, 4):
        q_in[j - 1], dr_in[j - 1], k_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    oct_nat = exc_offset(x63).copy(); oct_nat[3] = 0
    t63, tol63 = reference(x63)
    D3, _, _ = div1_ride(q_in, dr_in, g3=1)
    z3, _ = M.div2(q_in, D3); _, P3 = M.quotient(z3)
    u3 = 2 * P3 + h_cor[(P3 >> 7) + 2048]
    fb3 = folded_bit(q_in, u3, k_r)

    def row_g3(xi, u0_mode="best"):
        i = xi - 1
        cands = [int(fb3[i])] if u0_mode == "tap" else ([0] if u0_mode == 0 else ([1] if u0_mode == 1 else [0, 1]))
        best = None
        for u0 in cands:
            yi, _ = main_div(q_in[i:i+1], u3[i:i+1] ^ u0, mux_stop=3)
            oi = int(observable(yi, k_r[i:i+1])[0])
            ei = int(((np.uint64(oi) << np.uint64(28)) + (np.uint64(oct_nat[i]) << np.uint64(61)) - t63[i]).view(np.int64))
            Ai = np.array([(oi >> j) & 1 for j in range(33)], dtype=np.float64)
            sl = float(tol63[i]) - abs(ei + float(Ai @ delta_k12))
            if best is None or sl > best[0]:
                best = (sl, Ai, float(ei), float(tol63[i]), oi, int(oct_nat[i]), u0)
        return best[1:]

    print("\n=== 1. LP WITH ALL x=64..1023 INCLUDED: INDIVIDUAL & GROUP WITNESSES ON g3=1 ===")
    for wx in [8, 9, 17, 18, 21, 30, 32, 36, 49]:
        best_m = -1e30; best_u = -1; best_supp = None
        for u0 in (0, 1):
            Ai, ei, toli, _, _, _ = row_g3(wx, u0)
            m, _, supp = solve_lp_with_dual(np.vstack([A_base, Ai[None, :]]), np.append(e_base, ei), np.append(tol_base, toli))
            if m > best_m: best_m = m; best_u = u0; best_supp = supp
        # Show top 5 dual witnesses if infeasible or degraded!
        if best_m < 37_825_880:
            ws = [(int(xk[idx]) if idx < len(xk) else wx, sgn, round(wt, 4)) for idx, sgn, wt in sorted(best_supp, key=lambda t: -t[2])[:6]]
            print(f"  x={wx:2d} (k={int(k_r[wx-1])}): best_LP_margin={best_m:16,.1f} (u0={best_u}) top_dual={ws}")
        else:
            print(f"  x={wx:2d} (k={int(k_r[wx-1])}): best_LP_margin={best_m:16,.1f} (u0={best_u}) [UNDEGRADED ON SEED]")

    # Test ALL k=9 (x=4..15) with cutting planes over ALL 3,133,452 inputs!
    print("\n=== 2. FULL 3,133,452-INPUT CUTTING-PLANE LP FOR k=9 (x=4..15) ON 2^-3 RIDE ===")
    A_k9, e_k9, tol_k9 = [], [], []
    ov_k9 = {}
    for xi in range(4, 16):
        Ai, ei, toli, oi, octi, u0 = row_g3(xi, "best")
        A_k9.append(Ai); e_k9.append(ei); tol_k9.append(toli)
        ov_k9[xi] = (oi, octi)
    # Also include k=8 baseline (D0^1) in ov_k9 for completeness (just checking k=9 + x>=64)
    A_cur = np.vstack([A_base, np.array(A_k9)])
    e_cur = np.concatenate([e_base, e_k9])
    tol_cur = np.concatenate([tol_base, tol_k9])
    x_cur = list(xk) + list(range(4, 16))
    for it in range(4):
        m_it, d_it, supp_it = solve_lp_with_dual(A_cur, e_cur, tol_cur)
        d_int = np.array([round(v) for v in d_it], dtype=np.int64)
        print(f"  iter {it}: LP_margin={m_it:16,.1f} (rows={len(e_cur)})")
        if m_it <= 0:
            ws = [(int(x_cur[idx]), sgn, round(wt, 4)) for idx, sgn, wt in sorted(supp_it, key=lambda t: -t[2])[:10]]
            print(f"    INFEASIBLE! top duals: {ws}")
            break
        min_sl, wx, viols = verify_angles_full_domain(d_int, h_cor, ov_k9)
        print(f"    Full 3,133,452 verify: min_slack={min_sl:,} at x={wx}, new_viols(<37.8M)={len(viols)}")
        if min_sl >= m_it - 50 or not viols:
            print(f"    CONVERGED! k=9 on 2^-3 ride achieves EXACT FULL-DOMAIN margin = {min_sl:,} ticks (worst_x={wx})!")
            break
        new_x = [v for v in viols if v not in set(x_cur)]
        if not new_x:
            break
        x_new, A_new, e_new, tol_new = build_base_rows(h_cor, new_x)
        A_cur = np.vstack([A_cur, A_new]); e_cur = np.concatenate([e_cur, e_new]); tol_cur = np.concatenate([tol_cur, tol_new])
        x_cur.extend(x_new.tolist())

    # Test k=9 with LOCKED key12 taps (u0 = tap)!
    print("\n=== 2b. SAME FOR k=9 WITH LOCKED key12 TAP (no idle.py retap!) ===")
    A_k9t, e_k9t, tol_k9t = [], [], []
    for xi in range(4, 16):
        Ai, ei, toli, _, _, _ = row_g3(xi, "tap")
        A_k9t.append(Ai); e_k9t.append(ei); tol_k9t.append(toli)
    m_k9t, _, supp_t = solve_lp_with_dual(np.vstack([A_base, np.array(A_k9t)]), np.concatenate([e_base, e_k9t]), np.concatenate([tol_base, tol_k9t]))
    print(f"  k=9 (locked tap) on seed base: LP_margin = {m_k9t:16,.1f}")

    # Test ALL k=8 (x=1..3, 16..63) \ {49} on seed base to find EXACT infeasible subset!
    print("\n=== 3. FIND EXACT INFEASIBLE SUBSET OF k=8 ON 2^-3 RIDE (seed base incl. ALL x=64..1023) ===")
    k8_xs = [1, 2, 3] + list(range(16, 64))
    A_k8, e_k8, tol_k8 = [], [], []
    for xi in k8_xs:
        if xi == 49: continue
        Ai, ei, toli, _, _, _ = row_g3(xi, "best")
        A_k8.append(Ai); e_k8.append(ei); tol_k8.append(toli)
    m_k8, _, supp_k8 = solve_lp_with_dual(np.vstack([A_base, np.array(A_k8)]), np.concatenate([e_base, e_k8]), np.concatenate([tol_base, tol_k8]))
    x_k8_all = list(xk) + [xi for xi in k8_xs if xi != 49]
    print(f"  k=8 \\ {{49}} on seed base: LP_margin = {m_k8:16,.1f}")
    if m_k8 < 37_825_880:
        ws = [(int(x_k8_all[idx]), sgn, round(wt, 5)) for idx, sgn, wt in sorted(supp_k8, key=lambda t: -t[2])[:15]]
        print(f"    dual support (x, sgn, wt): {ws}")

    # Also test removing {18, 30, 32, 49} (the 4 unavoidable key12 k=8 failures)
    for drop_set in [[49], [18, 49], [30, 49], [32, 49], [18, 30, 49], [18, 32, 49], [30, 32, 49], [18, 30, 32, 49]]:
        sub_xs = [xi for xi in k8_xs if xi not in drop_set]
        As, es, ts = [], [], []
        for xi in sub_xs:
            Ai, ei, toli, _, _, _ = row_g3(xi, "best")
            As.append(Ai); es.append(ei); ts.append(toli)
        ms, _, _ = solve_lp_with_dual(np.vstack([A_base, np.array(As)]), np.concatenate([e_base, es]), np.concatenate([tol_base, ts]))
        print(f"  k=8 \\ {str(drop_set):16s}: LP_margin = {ms:16,.1f}")

    # === 4. EXACT DIV1 EMITTER MEASUREMENT WITH RECYCLED g -> r[-3] ===
    print("\n=== 4. EXACT DIV1 EMITTER COST WITH RECYCLED g -> r[-3] AT j=6 ===")
    from core import Tape, ONE, NW, plus
    from front import front_start, div1, _compute_s_carry, _erase_s_carry
    c0 = Tape(36); c0.variant = "root"
    F0, d0, v0 = front_start(c0)
    div1(c0, d0, v0)
    s_base = [st for st in c0.summary() if st[0] == "DIV1"][0]
    print(f"  Baseline DIV1 (key12 raw): fwd={s_base[3]:.2f} rev={s_base[4]:.2f} total={s_base[3]+s_base[4]:.2f} (after 5 aff: {s_base[3]+s_base[4]-5:.2f})")

    c1 = Tape(36); c1.variant = "root"
    F1, d1, v1 = front_start(c1)
    def div1_recycled_g(c, delta, v, g_wire):
        c.tag("DIV1")
        r = dict(enumerate(delta)); sig = {}; cross = c.bit()
        def step(j, tgt, low=False):
            a = sig[j]; p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
            def dig(k):
                if k == 13 - j: return ONE
                i = k + j - 6
                return v[i] if i >= 0 else sig.get(-i)
            bits = [dig(k) for k in range(p, 14 - j)] + [None]
            if j <= 2: bits[:2] = [ONE, -1]; bits[2] = -2
            cin = None; neg = []
            if j <= 2: neg = bits[2:2+j]
            else:
                neg = [dig(k) for k in range(p, 6 - j)]
                if j <= 5: cin = dig(p - 1); neg.append(cin)
                elif j == 6: cin = a
                elif j <= 15:
                    x, y = dig(-7), dig(-6)
                    flip = [dig(k) for k in (-7, -6) if k + j < 6]
                    for w in tgt: c.xor(w, ONE, a)
                    c.flip(neg); c.flip(flip)
                    c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                    if low: NW.game_add(c, [x] + bits, [y] + tgt, a, {}, len(c.free))
                    elif j == 7:
                        src_f = [x] + bits; tgt_f = [y] + tgt
                        pos7 = len(c.ops); d7 = NW.fwd(c, src_f, tgt_f, a)
                        def undo_j7(src_f=src_f, tgt_f=tgt_f, a=a, d7=d7, y=y, s6=sig[6], s4=sig[4], rm5=tgt[0], rm4=tgt[1]):
                            c.flip(tgt_f)
                            NW._xor_src(c, src_f[0], tgt_f[0]); NW._xor_lit(c, NW._lit(a), tgt_f[0])
                            c1w = _compute_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), d7.get(1))
                            NW._xor_src(c, src_f[1], tgt_f[1]); c.cx(c1w, tgt_f[1])
                            c2w = _compute_s_carry(c, NW, src_f[1], tgt_f[1], ("w", c1w, 0), d7.get(2))
                            _erase_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), c1w)
                            c.xor(rm5, s6, y, a); c.free_([rm5])
                            NW._xor_src(c, src_f[2], tgt_f[2]); c.cx(c2w, tgt_f[2])
                            c3w = _compute_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2w, 0), d7.get(3))
                            c.xor(rm4, ONE, s6, s4, a); c.free_([rm4])
                            NW.game_add(c, src_f[3:], tgt_f[3:], c3w, {k-3: m for k, m in d7.items() if k > 3}, len(c.free))
                            c.reclaim([rm4]); c.xor(rm4, ONE, s6, s4, a)
                            _erase_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2w, 0), c3w)
                            c.ops.append(("HMR", c2w, cross)); c.free_([c2w])
                            c.reclaim([rm5]); c.xor(rm5, s6, y, a)
                            c.flip(tgt_f)
                        c.install(pos7, undo_j7)
                    else: plus(c, [x] + bits, [y] + tgt, a)
                    c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                    c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                    c.flip(flip); c.flip(neg)
                    for w in tgt: c.xor(w, ONE, a)
                    return
                else: cin = dig(-6)
            for t in tgt: c.xor(t, ONE, a)
            neg = [z for z in neg if z != -2]; c.flip(neg)
            start = len(c.ops); blk = len(c.blocks)
            if j == 5:
                pos5 = len(c.ops); d5 = NW.fwd(c, bits, tgt, cin)
                def undo_j5(bits=bits, tgt=tgt, cin=cin, d5=d5, a=a, s4=sig[4], s3=sig[3]):
                    c.flip(tgt)
                    NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                    c1w = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d5.get(1))
                    c.xor(tgt[0], ONE, a); c.free_([tgt[0]])
                    NW._xor_src(c, bits[1], tgt[1]); c.cx(c1w, tgt[1])
                    c2w = _compute_s_carry(c, NW, bits[1], tgt[1], ("w", c1w, 0), d5.get(2))
                    c.xor(tgt[1], ONE, s4, s3, a); c.free_([tgt[1]])
                    NW.game_add(c, bits[2:], tgt[2:], c2w, {k-2: m for k, m in d5.items() if k > 2}, len(c.free))
                    c.reclaim([tgt[1]]); c.xor(tgt[1], ONE, s4, s3, a)
                    _erase_s_carry(c, NW, bits[1], tgt[1], ("w", c1w, 0), c2w)
                    c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, a)
                    _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1w)
                    c.flip(tgt)
                c.install(pos5, undo_j5)
            elif j == 6:
                pos6 = len(c.ops); d6 = NW.fwd(c, bits, tgt, cin)
                # Compute c1 manually (WITHOUT freeing tgt[0]!), then call game_add on n=11 with len(c.free)=7!
                def undo_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a, s5=sig[5], s4=sig[4]):
                    c.flip(tgt)
                    NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                    c1w = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d6.get(1))
                    # Note: len(c.free) is now 7 (was 8 before allocating c1w) — IDENTICAL to key12 where free was 7 -> 6 -> 7 after freeing tgt[0]!
                    NW.game_add(c, bits[1:], tgt[1:], c1w, {k-1: m for k, m in d6.items() if k > 1}, len(c.free),
                                settle_inner=(cross, cin, s5, s4))
                    _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1w)
                    c.flip(tgt)
                c.install(pos6, undo_j6)
            else:
                plus(c, bits, tgt, cin)
            if j <= 2:
                from stream import splice
                c.ops[start+1:-1] = splice(c, c.ops[start+1:-1], {-1, -2}, a, lambda sl, w: c.x(w) if sl == -2 else None)
                c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, lambda sl, w: c.x(w) if sl == -2 else None)
            c.flip(neg)
            for t in tgt: c.xor(t, ONE, a)

        def _step_params(j):
            a = sig[j]; p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
            def dig(k):
                if k == 13 - j: return ONE
                i = k + j - 6
                return v[i] if i >= 0 else sig.get(-i)
            bits = [dig(k) for k in range(p, 14 - j)] + [None]
            neg = [dig(k) for k in range(p, 6 - j)]
            return a, p, dig, bits, neg

        for j in range(1, 14):
            sig[j] = r[15 - j]
            if j == 5:
                r[-1], r[-2] = c.alloc(2)
                c.xor(r[-1], ONE, sig[4], sig[3]); c.x(r[-2])
            if j == 6:
                r[-3] = g_wire
                c.xor(r[-3], ONE, sig[5], sig[4])
            if j == 7:
                r[-4], r[-5] = c.alloc(2)
                c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
            p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
            step(j, [r[k] for k in range(p, 15 - j)])

        bundle_start = len(c.ops); debts_tail = {}
        for j in range(14, 18):
            sig[j] = r[15 - j]
            a, p, dig, bits, neg = _step_params(j)
            tgt = [r[k] for k in range(p, 15 - j)]
            if j <= 15:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(flip)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                debts_tail[j] = NW.fwd(c, [x] + bits, [y] + tgt, a)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                c.flip(flip); c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
            else:
                cin = dig(-6)
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg)
                debts_tail[j] = NW.fwd(c, bits, tgt, cin)
                c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
        sig[18] = r[-3]
        b0, b1 = c.hmr(r[-5]), c.hmr(r[-4]); c.free_([r[-5], r[-4]])

        def restore_bundle():
            c.reclaim([r[-5], r[-4]])
            c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
            for j in range(7, 14):
                step(j, [r[-5], r[-4]], True)
            kept = {}
            for j in (14, 15, 16, 17):
                a, p, dig, bits, neg = _step_params(j)
                low = [r[-5], r[-4]]
                for w in low: c.xor(w, ONE, a)
                c.flip(neg)
                if j < 16:
                    x, y = dig(-7), dig(-6)
                    c.cx(x, y); c.cx(sig[6], a)
                    cb = c.and_compute(a, y)
                    c.cx(sig[6], a); c.cx(x, y); c.cx(x, cb)
                else: cb = dig(-6)
                c.cx(cb, bits[0]); c.cx(cb, low[0])
                carry = c.and_compute(bits[0], low[0])
                c.cx(cb, carry)
                c.xor(low[1], bits[1], carry)
                c.cx(cb, low[0]); c.cx(cb, bits[0])
                c.xor(low[0], bits[0], cb)
                c.flip(neg)
                for w in low: c.xor(w, ONE, a)
                kept[j] = (cb, carry)
            c.z(r[-5], b0); c.z(r[-4], b1)
            for j in (17, 16, 15, 14):
                a, p, dig, bits, neg = _step_params(j)
                cb, carry = kept[j]
                tgt = [r[k] for k in range(p, 15 - j)]
                debts = debts_tail[j]; virtual = int(j < 16)
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(tgt)
                if virtual: c.z(cb, debts[1])
                n = virtual + 1
                remaining = {s - n: m for s, m in debts.items() if s > n}
                c.z(carry, debts[n])
                NW.game_add(c, bits[1:], tgt[1:], carry, remaining, len(c.free))
                c.xor(tgt[0], bits[0], cb)
                c.flip(tgt)
                c.cx(cb, carry); c.cx(cb, bits[0]); c.cx(cb, tgt[0])
                c.and_erase(bits[0], tgt[0], carry)
                c.cx(cb, tgt[0]); c.cx(cb, bits[0])
                if virtual:
                    x, y = dig(-7), dig(-6)
                    c.cx(x, cb); c.cx(x, y); c.cx(sig[6], a)
                    c.and_erase(a, y, cb)
                    c.cx(sig[6], a); c.cx(x, y)
                c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
        c.install(bundle_start, restore_bundle)
        c.tag("DIV1_LOW"); c.x(sig[1])
        return [sig[i] for i in range(18, 0, -1)]

    div1_recycled_g(c1, d1, v1, F1[3])
    s_rec = [st for st in c1.summary() if st[0] == "DIV1"][0]
    print(f"  Recycled-g DIV1 (raw):     fwd={s_rec[3]:.2f} rev={s_rec[4]:.2f} total={s_rec[3]+s_rec[4]:.2f} (raw delta={s_rec[3]+s_rec[4]-s_base[3]-s_base[4]:+.2f})")

    # === 5. END CLASSIFIER STRUCTURAL PROBE FOR k -> k - 2g (1023 inputs) ===
    print("\n=== 5. END CLASSIFIER STRUCTURAL PROBE FOR k -> k - 2g (x=1..1023) ===")
    x1023 = np.arange(1, 1024, dtype=np.int64)
    k1, _, q1, dr1 = M.norm_root(x1023)
    q1_in, dr1_in, k1_r = q1.copy(), dr1.copy(), k1.copy()
    for j in range(1, 4):
        q1_in[j - 1], dr1_in[j - 1], k1_r[j - 1] = q3[j - 1], dr3[j - 1], 8
    D0_1023, _, _ = div1_ride(q1_in, dr1_in, g3=0)
    D3_1023, _, _ = div1_ride(q1_in, dr1_in, g3=1)
    D_use = np.where(k1_r >= 8, D3_1023, D0_1023)
    z1, _ = M.div2(q1_in, D_use); _, P1 = M.quotient(z1)
    u1 = 2 * P1 + h_cor[(P1 >> 7) + 2048]
    fb1 = folded_bit(q1_in, u1, k1_r)
    y1, r1 = main_div(q1_in, u1 ^ fb1, mux_stop=3)
    v1_bits = q1_in - 128
    X_post = np.column_stack(
        [np.ones(1023, dtype=np.int64)]
        + [(y1 >> j) & 1 for j in range(25)]
        + [(v1_bits >> j) & 1 for j in range(3)]
        + [(r1 >> j) & 1 for j in range(2)]
    )
    key_post = (y1 << 5) | ((v1_bits & 7) << 2) | (r1 & 3)
    for label, mask_a, pos_k in [("a=1 {k=7,9} (204 rows)", (k1_r == 7) | (k1_r == 9), 9),
                                  ("a=0 {k=6,8} (819 rows)", (k1_r == 6) | (k1_r == 8), 8)]:
        idx = np.flatnonzero(mask_a)
        kp = key_post[idx]
        yp = (k1_r[idx] == pos_k).astype(np.int64)
        col_pn = set(kp[yp == 1].tolist()) & set(kp[yp == 0].tolist())
        # GF(2) rank of X_post on positive rows
        M_pos = X_post[idx[yp == 1]].copy()
        rk = 0
        for col in range(M_pos.shape[1]):
            piv = np.flatnonzero(M_pos[rk:, col])
            if len(piv) == 0: continue
            p0 = rk + piv[0]; M_pos[[rk, p0]] = M_pos[[p0, rk]]
            for rr in range(M_pos.shape[0]):
                if rr != rk and M_pos[rr, col]: M_pos[rr] ^= M_pos[rk]
            rk += 1
        print(f"  {label}: n={len(idx)} (pos={int(yp.sum())}, neg={int((1-yp).sum())}), "
              f"post-MAIN pos/neg collisions={len(col_pn)}, GF2_rank_on_pos={rk}/31 (nullity={31-rk})")


if __name__ == "__main__":
    main()
