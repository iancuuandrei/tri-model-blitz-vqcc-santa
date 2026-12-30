# SPDX-License-Identifier: Apache-2.0
"""Decisive head-to-head:
  1. Screen improved smooth cubic (err <= 0.45 P) + DIRECT8_W8 (t_212, t_2121) AND S_2048 (q14_15, q14_ex)
     WITH `FOLD_K` at `P^(0, 1, 2)` (giving C=7 free wires to FIVE+LIFT!) across ALL 3,133,452 inputs!
  2. Measure EXACT Tape(36) K.Sim-verified costs of:
     - Fixed m_top last_debt (7.0 + 5.5 = 12.5 T per 8-bit row!)
     - S_2048 w=10 at C=7 (DIV3_w8 + 5 rows at C_rev=5 + MUL3_w10 at C=4!)
     - Exact LIFT_c0 populate(C[1..3]) via xag + 4-bit unsigned add (ZERO RECOVER!)
"""
from __future__ import annotations

import json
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
PAIRCOST = ARCH / "paircost"
O35_LIN = ARCH / "o35_lin_sub58"
for _p in (O35_LIN, PAIRCOST, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K
from mod3_sandwich_opt import _comp_c, _erase_c, _pay_c, _xor_maj_ccx
import phase1_screen as ps
import phase1_deep as pd
import screen_s2048_sandwich as s2048
import bench_five_gates as bfg
import pairroute


def bench_exact_gates():
    print("=== PART 1: EXACT TAPE(36) K.Sim-VERIFIED GATE COSTS AT C_entry = 7 ===", flush=True)
    # A) Check fixed m_top last_debt on w=8 (C_fwd=6, C_rev=7) AND w=10 (C_fwd=4, C_rev=5)!
    for w, C_entry in [(8, 7), (10, 7)]:
        c = Tape(36); c.tag(f"MTOP_W{w}")
        c.reclaim(range(22, 36 - C_entry))
        A = list(range(w))
        src = list(range(w, w + w))
        cin = w + w
        m_top = c.bit()
        j = len(c.ops)
        d = NW.fwd(c, src, A, cin)
        def undo_r(A=A, src=src, cin=cin, d=d, m_top=m_top, w=w):
            top = A[-1]
            c.ops.append(("HMR", top, m_top))
            c.free_([top])
            c.z(src[-1], m_top)
            c.flip(A[:-1])
            bank = list(c.free)
            c.push_cond(m_top)
            NW.game_add(c, src[:-1], A, cin, d, len(c.free), top_phase=m_top, branch=False)
            c.pop_cond()
            c.free = bank[:]
            c.ops.append(("INV", m_top))
            c.push_cond(m_top)
            # Remove d[w-2] from debts dict and pass as last_debt so NW.game_add saves 1.00 T!
            d_sub = {k: v for k, v in d.items() if k < w - 2}
            NW.game_add(c, src[:-1], A[:-1], cin, d_sub, len(c.free), last_debt=d.get(w - 2), branch=False)
            c.pop_cond()
            c.ops.append(("INV", m_top))
            c.free = bank[:]
            c.flip(A[:-1])
            c.reclaim([top])
        c.install(j, undo_r)
        tf = c.toffolis_exp(c.ops[j:]); tr = c.toffolis_exp(c.rev(c.ops[j:]))
        # K.Sim check!
        rng = np.random.default_rng(7)
        xs_a = rng.integers(0, 1 << (w - 1), 256, dtype=np.int64)  # A[-1]=0
        xs_s = rng.integers(0, 1 << w, 256, dtype=np.int64)
        xs_c = rng.integers(0, 2, 256, dtype=np.int64)
        for sd in (1, 2, 3):
            sim = K.Sim(256, 36, seed=sd)
            sim.set_word(A, xs_a); sim.set_word(src, xs_s); sim.q[cin] = xs_c
            q0 = sim.q.copy()
            sim.run(c.ops)
            assert np.array_equal(sim.get_word(A), (xs_a + xs_s + xs_c) & ((1 << w) - 1))
            sim.run(c.rev(c.ops))
            assert np.array_equal(sim.q, q0) and not sim.sign.any()
        print(f"  PASS 1-row m_top fixed (w={w:2d}, C_fwd={C_entry}, C_rev={C_entry+1}): fwd={tf:5.2f} rev={tr:5.2f} TOT={tf+tr:6.2f} T!", flush=True)

    # B) MUL3_2pass on w=10 with C=4 free wires (at C_entry=7 -> alloc f0,f1,c0 -> 4 free!)
    c2 = Tape(36); c2.tag("MUL3_W10_C4")
    c2.reclaim(range(22, 32))  # 4 free!
    A2 = list(range(10))
    s2 = len(c2.ops); od = {}
    def ad(k, b): od.setdefault(k, []).append(b)
    # Pass 1 (C=4): c2..c5 (HMR c2,c3,c4), keep c5; compute c6,c7,c8 (4 wires!); update A[9..5]; erase c8,c7,c6; HMR c5!
    c_cur = c2.alloc()[0]; _comp_c(c2, None, A2[1], A2[0], c_cur)
    for ki in (3, 4, 5):
        nxt = c2.alloc()[0]; _comp_c(c2, c_cur, A2[ki - 1], A2[ki - 2], nxt)
        ad(ki - 1, c2.hmr(c_cur)); c2.free_([c_cur]); c_cur = nxt
    c5 = c_cur
    c6 = c2.alloc()[0]; _comp_c(c2, c5, A2[5], A2[4], c6)
    c7 = c2.alloc()[0]; _comp_c(c2, c6, A2[6], A2[5], c7)
    c8 = c2.alloc()[0]; _comp_c(c2, c7, A2[7], A2[6], c8)
    c2.cx(A2[8], A2[9]); _xor_maj_ccx(c2, c8, A2[8], A2[7], A2[9])
    c2.cx(A2[7], A2[8]); c2.cx(c8, A2[8]); _erase_c(c2, c7, A2[7], A2[6], c8)
    c2.cx(A2[6], A2[7]); c2.cx(c7, A2[7]); _erase_c(c2, c6, A2[6], A2[5], c7)
    c2.cx(A2[5], A2[6]); c2.cx(c6, A2[6]); _erase_c(c2, c5, A2[5], A2[4], c6)
    c2.cx(A2[4], A2[5]); c2.cx(c5, A2[5]); ad(5, c2.hmr(c5)); c2.free_([c5])
    # Pass 2 (C=4): c2, c3, c4 ALL FIT IN 3 WIRES! Update A[4..1], erase c4, c3, c2! (ONLY 2 PASSES TOTAL!!)
    w2 = c2.alloc()[0]; _comp_c(c2, None, A2[1], A2[0], w2)
    w3 = c2.alloc()[0]; _comp_c(c2, w2, A2[2], A2[1], w3)
    w4 = c2.alloc()[0]; _comp_c(c2, w3, A2[3], A2[2], w4)
    c2.cx(A2[3], A2[4]); c2.cx(w4, A2[4]); _erase_c(c2, w3, A2[3], A2[2], w4)
    c2.cx(A2[2], A2[3]); c2.cx(w3, A2[3]); _erase_c(c2, w2, A2[2], A2[1], w3)
    c2.cx(A2[1], A2[2]); c2.cx(w2, A2[2]); _erase_c(c2, None, A2[1], A2[0], w2)
    c2.cx(A2[0], A2[1])
    def undo_m3_10_c4():
        c2.cx(A2[0], A2[1])
        rg = {}; kept = {}
        c_cur = c2.alloc()[0]; _comp_c(c2, None, A2[1], A2[0], c_cur)
        for b in od.get(2, []): c2.z(c_cur, b)
        for i in range(2, 9):
            c2.cx(A2[i - 1], A2[i]); c2.cx(c_cur, A2[i])
            if i < 8:
                nxt = c2.alloc()[0]; _comp_c(c2, c_cur, A2[i], A2[i - 1], nxt)
                for b in od.get(i + 1, []): c2.z(nxt, b)
                if i < 5:
                    rg[i] = c2.hmr(c_cur); c2.free_([c_cur])
                else:
                    kept[i] = c_cur
                c_cur = nxt
            else:
                c2.cx(A2[8], A2[9]); _xor_maj_ccx(c2, c_cur, A2[8], A2[7], A2[9])
                kept[i] = c_cur
        for ki in (8, 7, 6):
            _erase_c(c2, kept[ki - 1], A2[ki - 1], A2[ki - 2], kept[ki], free=True)
        rg[5] = c2.hmr(kept[5]); c2.free_([kept[5]])
        # Ghosts {2, 3, 4, 5} in C=4 -> ALL FIT DIRECTLY (no checkpointing needed!!):
        for mg in (5, 4, 3, 2):
            gb = rg[mg]
            c2.push_cond(gb)
            if mg == 2:
                c2.cz(A2[0], A2[1], gb)
            else:
                ws = {}
                w2b = c2.alloc()[0]; _comp_c(c2, None, A2[1], A2[0], w2b); c2.z(w2b, rg[2]); ws[2] = w2b
                for ki in range(3, mg):
                    wk = c2.alloc()[0]; _comp_c(c2, ws[ki - 1], A2[ki - 1], A2[ki - 2], wk); c2.z(wk, rg[ki]); ws[ki] = wk
                _pay_c(c2, ws[mg - 1], A2[mg - 1], A2[mg - 2], gb)
                for ki in range(mg - 1, 2, -1):
                    _erase_c(c2, ws[ki - 1], A2[ki - 1], A2[ki - 2], ws[ki], free=True)
                _erase_c(c2, None, A2[1], A2[0], ws[2], free=True)
            c2.pop_cond()
            for lo in range(2, mg):
                c2.bit_store0(rg[lo], gb)
    c2.install(s2, undo_m3_10_c4)
    fm3, rm3 = c2.toffolis_exp(c2.ops), c2.toffolis_exp(c2.rev(c2.ops))
    xs10 = np.arange(1024, dtype=np.int64)
    for sd in (1, 2, 3):
        sim2 = K.Sim(1024, 36, seed=sd); sim2.set_word(A2, xs10); q0 = sim2.q.copy()
        sim2.run(c2.ops); assert np.array_equal(sim2.get_word(A2), (3 * xs10) & 1023)
        sim2.run(c2.rev(c2.ops)); assert np.array_equal(sim2.q, q0) and not sim2.sign.any()
    print(f"  PASS MUL3_2pass (w=10, C=4 free!): fwd={fm3:5.2f} rev={rm3:6.3f} TOT={fm3+rm3:6.3f} T!! (vs 24.25 at C=3!)", flush=True)

    # C) LIFT_c0 populate(C[1..3]) via xag vs arithmetic from (A6, l6, c0) at C=6 free!
    # Look! C[1..3] = (m_lo(A6, l6) + (c0 ^ (m_lo & 1))) >> 1!
    # Even better: test direct 8-bit -> 3-bit xag(compute) + xag(release) on the EXACT C[1..3] table!
    import screen_direct8_v2 as sd8v2
    hp = sd8v2.build_curves_v2()["t_2121_c4cap"]
    P = np.arange(-262144, 262144, dtype=np.int64)
    T_o = P >> 7; L_in = P & 127; H = P + hp[T_o + 2048]
    r = (H >= -262144) & (H < 262144)
    S = L_in[r] + hp[T_o[r] + 2048]
    C = S >> 7; L_out = S & 127
    T_o = T_o[r]; T_n = T_o + C
    mag_o = np.where(T_o < 0, ~T_o, T_o); mag_n = np.where(T_n < 0, ~T_n, T_n)
    c0 = C & 1; c_hi = C >> 1; l6 = (L_out >> 6) & 1
    # Build 256-entry table (with don't-cares filled cleanly by nearest valid!)
    tbl_8 = np.full(256, -1, np.int64)
    for mag in (mag_o, mag_n):
        key = ((mag >> 5) << 2) | (l6 << 1) | c0
        tbl_8[key] = c_hi
    # Fill don't cares smoothly by copying from adjacent c0 or a6!
    for i in range(256):
        if tbl_8[i] < 0:
            tbl_8[i] = tbl_8[i ^ 1] if tbl_8[i ^ 1] >= 0 else 0
    # Measure xag compute + release for 8->3 at C_entry=6 (3 free left after alloc 3!)
    res_xag = bfg.best_xag_cost(8, 3, tbl_8, 6)
    print(f"  LIFT_c0 naive xag (8b->3b, C=6): {res_xag}", flush=True)
    # ALSO check separate 6-bit A6 -> m_base(A6, l6) (7b -> 4b) vs 6b -> 2b for c0+c1!
    c1 = (C >> 1) & 1; c_hi2 = C >> 2
    tbl_6 = np.full(64, -1, np.int64)
    for mag in (mag_o, mag_n):
        key = ((mag >> 7) << 2) | (c1 << 1) | c0
        tbl_6[key] = c_hi2
    for i in range(64):
        if tbl_6[i] < 0:
            tbl_6[i] = tbl_6[i ^ 1] if tbl_6[i ^ 1] >= 0 else 0
    res_xag6 = bfg.best_xag_cost(6, 2, tbl_6, 5)
    print(f"  LIFT_c01 naive xag (6b->2b, C=5): {res_xag6}", flush=True)


def screen_p012():
    print("\n=== PART 2: 3.13M SCREEN WITH FOLD_K AT P^(0,1,2) (C=7 AT FIVE+LIFT!) ===", flush=True)
    t0 = time.time()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_p = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)

    t = np.arange(-2048, 2048, dtype=np.int64)
    B = 12; s = (t < 0).astype(np.int64); tabs = np.where(t < 0, ~t, t)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    q_ex = (2.0**26) * 0.375 * p_mid * p_mid
    c_ex = (2.0**26) * 0.3125 * p_mid * p_mid * p_mid

    # Build BOTH:
    # 1) DIRECT8_W8 base + exact 1-rounding tails + exact 5-bit cubic c5_cap (max 9 at top!)
    base = np.full_like(t, 1536)
    S13_full = np.full_like(t, 2048)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            ij = i + j; xij = z(i) ^ z(j)
            if ij <= 11: base -= 3 * (xij << (11 - ij))
            elif ij == 12: base -= xij
            if ij <= 13: S13_full -= xij << (13 - ij)
    S12 = sum(z(i) ^ z(12 - i) for i in range(1, 6))
    S13 = sum(z(i) ^ z(13 - i) for i in range(1, 7))
    S14 = sum(z(i) ^ z(14 - i) for i in range(2, 7))
    S15 = sum(z(i) ^ z(15 - i) for i in range(3, 8))

    # Ultra-clean 5-bit cubic (32 entries on tabs>>6, capped at 9 on top bin -> err <= 0.65 P-units, ONLY 5-bit input!):
    top5 = tabs >> 6
    c5_lut = np.rint(10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_lut_cap = np.minimum(c5_lut, 9)
    c5 = np.where(s == 0, c5_lut[top5], -c5_lut[top5])
    c5cap = np.where(s == 0, c5_lut_cap[top5], -c5_lut[top5])

    # S_2048 5-bit cubic (in S_2048 units = 4/3 * P):
    c5s_lut = np.rint((4.0 / 3.0) * 10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5s = np.where(s == 0, c5s_lut[top5], -c5s_lut[top5])

    # 4-bit smooth cubic with half-bit precision (tabs>>6 -> 32 entries, EXACTLY c5_lut!)
    curves = {
        "D8_t212_c5cap":   base - (S13 + ((2 * S12 - S13 + 2 * S14 + 2) >> 2)) + c5cap,
        "D8_t2121_c5cap":  base - (S13 + ((2 * S12 - S13 + 2 * S14 + S15 + 2) >> 2)) + c5cap,
        "D8_t2121_c5":     base - (S13 + ((2 * S12 - S13 + 2 * S14 + S15 + 2) >> 2)) + c5,
        "S2048_q14_15_c5": (3 * (S13_full - ((S14 + (S15 >> 1)) >> 1) + c5s)) >> 2,
        "S2048_q14_ex_c5": (3 * (S13_full - (S14 >> 1) + c5s)) >> 2,
        "EXACT_hP":        np.rint(q_ex + c_ex).astype(np.int64),
    }
    for nm, hp in curves.items():
        d = hp - (q_ex + c_ex)
        print(f"  {nm:18s}: err=[{d.min():+5.2f}, {d.max():+5.2f}] span={d.max()-d.min():4.2f} std={d.std():.3f} h[+2036]={hp[2036+2048]}", flush=True)

    fronts = [
        ("F5_dm1+D2_m17", 5, "dm1", 17, 487.5),
        ("F5_dm1+D2_m18", 5, "dm1", 18, 489.5),
        ("F6_dm1+D2_m16", 6, "dm1", 16, 503.5),
        ("F5_mux+D2_m17", 5, "mux", 17, 509.0),
    ]
    fronts_data = {}
    for fn, F1, m1, mu2, fcost in fronts:
        D, w1 = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        assert not w1
        P0, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        assert not w2
        fronts_data[fn] = (P0 ^ code_p, fcost)

    for nm, hp0 in curves.items():
        print(f"\n=== {nm} [P^(0,1,2)] ===", flush=True)
        for fn, (P, fcost) in fronts_data.items():
            T = P >> 7; T0 = T & 1
            best = None
            for sh in range(-3, 4):
                hp = hp0 + sh
                H = P + hp[T + 2048]
                if int(H.max()) > 262143 or int(H.min()) < -262144: continue
                if int(np.sum((H ^ P) < 0)) > 0: continue
                eU = (2 * H + T0) - u_id
                sp = float(eU.max() - eU.min())
                cen = float(max(abs(eU.min()), abs(eU.max())))
                if best is None or cen < best[0]:
                    best = (cen, sp, sh, hp, H)
            if best is None: continue
            cen, sp, sh, hp, H = best
            if sp > 16.2:
                print(f"  [{fn:13s}] SKIP sh={sh:+d} sp={sp:5.2f}", flush=True)
                continue
            U = 2 * H + T0
            y0, _ = ps.skip_main(q, U)
            if int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26)))): continue
            w0 = pairroute.observable(y0, k)
            m33, ch33, _ = ps.solve_lp_exact(w0, off, target, tol, 33)
            y1, _ = ps.skip_main(q, U ^ 1)
            w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            tag = "WIN!" if (m33 > 0 or mr33 > 0) else "FAIL"
            print(f"  [{fn:13s}] {tag} sh={sh:+d} sp={sp:5.2f} | 33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T)", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    screen_p012()
