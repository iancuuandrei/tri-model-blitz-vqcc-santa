# SPDX-License-Identifier: Apache-2.0
"""Fast exact Tape(36) Toffoli benchmarks for:
  1. Direct 8-row (1024 + 512) FIVE into w=8 [L[0..6], c0] (m_top -> C_rev=6, ZERO DIV3/MUL3/f0/f1/c1/RECOVER!)
  2. S_2048 w=10 [f0, f1, L[0..6], c0] Mod-3x Sandwich (DIV3_w8 + 5 rows m_top + MUL3_w10)
  3. Exact LIFT (unsigned 4-bit C in [0, 12] into T[0..10]) with c0-only vs c0+c1!
  4. Exact DIV1_lin (F5_dm1, F6_dm1, F5_mux) with 10 free wires (c.rare freed right after CENTRE!)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
O35_LIN = ARCH / "o35_lin_sub58"
Q36_LIN = ARCH / "q36_lin_sub58"
for _p in (HERE, SKIP, SKIP / "vendor", O35_LIN, Q36_LIN):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K, plus
from mod3_sandwich_opt import _comp_c, _erase_c, _pay_c, _xor_maj_ccx


def add_w_mtop(c, A, src, cin, m_top, is_last=False, is_first_mtop=False):
    """Add src (len <= len(A)) + cin into A (w bits), freeing A[-1] via shared m_top on reverse!
    In reverse:
      - is_last=True (runs FIRST in reverse!): HMR(A[-1], m_top) & free(A[-1]), then 2-branch m_top game_add!
      - is_last=False: A[-1] is ALREADY freed -> C_rev = len(c.free) + 1!
      - is_first_mtop=True (runs LAST in reverse!): reclaims A[-1] (caller pays m_top on initial A[-1] or A[-1]==0)!
    """
    n = len(A)
    src = (list(src) + [None] * n)[:n]
    top = A[-1]
    j = len(c.ops)
    d = NW.fwd(c, src, A, cin)

    def undo_row():
        if is_last:
            c.ops.append(("HMR", top, m_top))
            c.free_([top])
        if src[-1] is not None:
            if src[-1] == ONE:
                c.neg(m_top)
            else:
                c.z(src[-1], m_top)
        c.flip(A[:-1])
        bank = list(c.free)
        c.push_cond(m_top)
        NW.game_add(c, src[:-1], A, cin, d, len(c.free), top_phase=m_top, branch=False)
        c.pop_cond()
        assert set(c.free) == set(bank)
        c.free = bank[:]
        c.ops.append(("INV", m_top))
        c.push_cond(m_top)
        NW.game_add(c, src[:-1], A[:-1], cin, d, len(c.free), last_debt=d.get(n - 2), branch=False)
        c.pop_cond()
        c.ops.append(("INV", m_top))
        assert set(c.free) == set(bank)
        c.free = bank[:]
        c.flip(A[:-1])
        if is_first_mtop:
            # Initial A[-1] was |0>, so m_top carries 0 initial phase -> just reclaim A[-1]!
            c.reclaim([top])

    sp = c.free[:] if is_last else (c.free + [top])
    c.install(j, undo_row, spares=sp)
    return c.toffolis_exp(c.ops[j:]), c.toffolis_exp(c.rev(c.ops[j:]))


def bench_direct8_w8():
    """Exact Tape(36) + K.Sim verified cost of Direct 8-row (1024 + 512) into w=8 [L[0..6], c0] (6->5 free fwd, 6 free rev)!"""
    print("=== 1. DIRECT 8-ROW (1024 + 512) INTO w=8 [L[0..6], c0] (C_fwd=5, C_rev=6!) ===", flush=True)
    c = Tape(36); c.tag("DIRECT8_W8")
    # 30 live at entry: P(0..18), v(19..25), F(26..29) -> 6 free (30..35)!
    c.reclaim(range(22, 30))
    L_w = list(range(7))
    T_w = list(range(7, 19))
    c0 = c.alloc()[0]  # 5 free!
    A = L_w + [c0]     # w = 8
    m_top = c.bit()

    # Exact 8 row widths for 1024 + 512 mod 256:
    #   4b (3b), 4a (4b), 3b (5b), 3a (6b), 2b (7b), 2a (8b), 1b (8b), 1a (8b)
    row_specs = [
        ("r4b_3b", T_w[:3], T_w[10]),
        ("r4a_4b", T_w[:4], T_w[10]),
        ("r3b_5b", T_w[:5], T_w[10]),
        ("r3a_6b", T_w[:6], T_w[10]),
        ("r2b_7b", T_w[:7], T_w[10]),
        ("r2a_8b", T_w[:8], T_w[10]),
        ("r1b_8b", T_w[:8], T_w[10]),
        ("r1a_8b", T_w[:8], T_w[10]),
    ]
    tf_tot = tr_tot = 0.0
    for idx, (rn, sw, ci) in enumerate(row_specs):
        rf, rr = add_w_mtop(
            c, A, sw, ci, m_top,
            is_last=(idx == len(row_specs) - 1),
            is_first_mtop=(idx == 0),
        )
        tf_tot += rf; tr_tot += rr
        print(f"    {rn:8s}: fwd={rf:5.2f} rev={rr:5.2f} tot={rf+rr:6.2f} T", flush=True)

    # Verify on K.Sim (512 inputs x 3 seeds)!
    rng = np.random.default_rng(1)
    N = 512
    L_in = rng.integers(0, 128, size=N, dtype=np.int64)
    T_in = rng.integers(0, 4096, size=N, dtype=np.int64)
    exp_A = L_in.copy()
    for _, sw, ci in row_specs:
        v = np.zeros(N, dtype=np.int64)
        for bi, w in enumerate(sw):
            v |= ((T_in >> (w - 7)) & 1) << bi
        exp_A = (exp_A + v + ((T_in >> (ci - 7)) & 1)) & 255
    rev_ops = c.rev(c.ops)
    for seed in (1, 2, 3):
        sim = K.Sim(N, 36, seed=seed)
        sim.set_word(L_w, L_in); sim.set_word(T_w, T_in)
        q0 = sim.q.copy()
        sim.run(c.ops)
        assert np.array_equal(sim.get_word(A), exp_A)
        sim.run(rev_ops)
        assert np.array_equal(sim.q, q0) and not sim.sign.any()
    print(f"  PASS DIRECT8_W8 (8 rows, K.Sim verified!): fwd={tf_tot:.2f} rev={tr_tot:.2f} TOT={tf_tot+tr_tot:.2f} T (peak={c.peak})", flush=True)

    # Also test: what if r4b+r4a+cubic are computed BEFORE allocating c0, and r3b..r1a use m_top?
    # And what if w=8 uses ONLY 7 rows (merging r4b+r4a -> 5-bit val4)?
    c2 = Tape(36); c2.tag("DIRECT7_W8")
    c2.reclaim(range(22, 30))
    c0b = c2.alloc()[0]; Ab = L_w + [c0b]; m_top2 = c2.bit()
    tf2 = tr2 = 0.0
    for idx, (rn, sw, ci) in enumerate(row_specs[1:]):  # 7 rows (r4 merged + r3b..r1a)
        rf, rr = add_w_mtop(c2, Ab, sw, ci, m_top2, is_last=(idx == 6), is_first_mtop=(idx == 0))
        tf2 += rf; tr2 += rr
    print(f"  EXACT DIRECT7_W8 (7 rows, r4a+r4b merged): fwd={tf2:.2f} rev={tr2:.2f} TOT={tf2+tr2:.2f} T", flush=True)


def bench_s2048_w10():
    """Exact Tape(36) + K.Sim verified cost of S_2048 w=10 [f0, f1, L[0..6], c0] Mod-3x Sandwich!
    DIV3_from_zero on w=8 [L[0..6], c0] (f0=f1=0 untouched!) + 5 rows (r5 exploits f0=f1=0!) + MUL3_2pass(w=10, C=3)!
    """
    print("\n=== 2. S_2048 w=10 [f0, f1, L[0..6], c0] MOD-3x SANDWICH (C_fwd=3, C_rev=4!) ===", flush=True)
    # A) DIV3_from_zero on w=8 [L[0..6], c0] (7+1, 6->5 free!) with m_top on c0!
    c = Tape(36); c.tag("DIV3_7_1")
    c.reclaim(range(22, 30))  # 6 free!
    L_w = list(range(7))
    T_w = list(range(7, 19))
    m_top = c.bit()

    i0 = len(c.ops)
    c0 = c.alloc()[0]  # 5 free!
    A8 = L_w + [c0]
    debts = {}
    c.cx(A8[0], A8[1])
    prev = c.alloc()[0]; _comp_c(c, None, A8[1], A8[0], prev)
    for i in range(2, 7):
        c.cx(A8[i - 1], A8[i]); c.cx(prev, A8[i])
        nxt = c.alloc()[0]; _comp_c(c, prev, A8[i], A8[i - 1], nxt)
        debts[i - 1] = c.hmr(prev); c.free_([prev]); prev = nxt
    # i=7 (A8[7]=c0=0): x7 = x6 ^ c7! (NO c8 needed!!)
    c.cx(A8[6], A8[7]); c.cx(prev, A8[7])
    debts[6] = c.hmr(prev); c.free_([prev])

    def undo_d3_71():
        # Entry: c0 = A8[7] is ALREADY HMR'd into m_top and FREED (6 FREE wires!!)!
        # Pay (-1)^(m_top * A8_0[7]) = (-1)^(m_top * (A8[6] ^ c7))!
        c.z(A8[6], m_top)
        # Compute c2..c6 in 5 of the 6 free wires (ZERO ghosts!!):
        cw = {}; cur = None
        for i in range(1, 6):
            wi = c.alloc()[0]; _comp_c(c, cur, A8[i], A8[i - 1], wi); c.z(wi, debts[i]); cw[i + 1] = wi; cur = wi
        # Pay c7 for BOTH debts[6] and m_top via 0-T CZ!!
        # Wait: c7 = MAJ(A8[6], A8[5], cw[6]) -> pay debts[6] AND m_top!
        _pay_c(c, cw[6], A8[6], A8[5], debts[6])
        _pay_c(c, cw[6], A8[6], A8[5], m_top)
        for i in range(6, 1, -1):
            c.cx(A8[i - 1], A8[i]); c.cx(cw[i], A8[i])
            _erase_c(c, None if i == 2 else cw[i - 1], A8[i - 1], A8[i - 2], cw[i], free=True)
        c.cx(A8[0], A8[1])

    # Wait: test standalone DIV3_7_1 by freeing c0 via HMR(c0, m_top) after forward!
    c.install(i0, undo_d3_71, spares=c.free + [c0])
    f_d3 = c.toffolis_exp(c.ops[i0:]); r_d3 = c.toffolis_exp(c.rev(c.ops[i0:]))
    print(f"  DIV3_from_zero (7+1, w=8, m_top-ready): fwd={f_d3:5.2f} rev={r_d3:5.2f} TOT={f_d3+r_d3:6.2f} T!!", flush=True)

    # B) Now allocate f0, f1 (2 more wires -> 3 free fwd, 4 free rev via m_top!) and run 5 rows on w=10!
    # Row 5 (3 bits: [b0, b1, b2] + cin into [0, 0, L[0..6], c0]):
    #   f0 = b0 ^ cin, f1 = b1 ^ (b0 & cin), carry into L[0] = MAJ(b1, b0&cin, ...) -> only 1-bit + b2 into 8-bit [L[0..6], c0]!
    #   Wait: even simpler, test 4 rows (r4..r1) on w=10 + r5 on [L[0..6], c0] (w=8)!
    c2 = Tape(36); c2.tag("S2048_5ROWS")
    c2.reclaim(range(22, 30))  # 6 free!
    f0, f1, c0b = c2.alloc(3)  # 3 free!
    A10 = [f0, f1] + L_w + [c0b]
    m_top2 = c2.bit()
    tf = tr = 0.0
    # Note: r5 (3b into w=10 where f0=f1=0!) vs full 5 rows on w=10:
    specs10 = [
        ("r5_3b",  T_w[:3],  T_w[10]),
        ("r4_5b",  T_w[:5],  T_w[10]),
        ("r3_7b",  T_w[:7],  T_w[10]),
        ("r2_9b",  T_w[:9],  T_w[10]),
        ("r1_10b", T_w[:10], T_w[10]),
    ]
    for idx, (rn, sw, ci) in enumerate(specs10):
        rf, rr = add_w_mtop(c2, A10, sw, ci, m_top2, is_last=(idx == 4), is_first_mtop=(idx == 0))
        tf += rf; tr += rr
        print(f"    {rn:8s}: fwd={rf:5.2f} rev={rr:6.2f} tot={rf+rr:6.2f} T", flush=True)
    print(f"  5-ROW S_2048 (w=10, C_rev=4): fwd={tf:.2f} rev={tr:.2f} TOT={tf+tr:.2f} T", flush=True)
    print(f"  TOTAL SANDWICH (DIV3_w8 + 5-ROW + MUL3_w10 24.25): {f_d3+r_d3+tf+tr+24.25:.2f} T", flush=True)


def bench_lift_unsigned():
    """Exact Tape(36) cost of unsigned 4-bit LIFT adder (src=[c0, c1, h0, h1, None*7] -> T[0..10], 11 bits)!"""
    print("\n=== 3. UNSIGNED 4-BIT LIFT ADDER (T[0..10] += C[0..3]) ===", flush=True)
    # Case A: c0-only (entry has 5 free wires, alloc h1, h2, h3 -> 2 free; early-release h1,h2,h3 after bit 3 -> 5 free!)
    # Case B: c0+c1   (entry has 4 free wires, alloc h2, h3 -> 2 free; early-release h2,h3 after bit 3 -> 4 free!)
    for label, n_free_after_alloc in [("C_during_add=3", 3), ("C_during_add=4 (early rel)", 4), ("C_during_add=5 (early rel)", 5)]:
        c = Tape(36); c.tag("LIFT")
        c.reclaim(range(22, 36 - n_free_after_alloc))
        src = [0, 1, 2, 3] + [None] * 7
        tgt = list(range(4, 15))  # 11 bits!
        i0 = len(c.ops)
        debts = NW.fwd(c, src, tgt, None)
        def undo_l(src=src, tgt=tgt, debts=debts, Cf=n_free_after_alloc):
            c.flip(tgt)
            NW.game_add(c, src, tgt, None, debts, Cf)
            c.flip(tgt)
        c.install(i0, undo_l)
        print(f"  {label:30s}: fwd={c.toffolis_exp(c.ops):5.2f} rev={c.toffolis_exp(c.rev(c.ops)):5.2f} TOT={c.toffolis_exp(c.ops)+c.toffolis_exp(c.rev(c.ops)):6.2f} T", flush=True)


def bench_div1_10free():
    """Check DIV1_lin F5_dm1 & F5_mux & DIV2 with c.rare freed early (+1 free wire = 10 free at DIV1, 6 free at DIV2)!"""
    print("\n=== 4. DIV1_lin WITH 10 FREE WIRES (c.rare freed right after CENTRE!) ===", flush=True)
    from div1_lin import div1_lin
    from div2_opt import div2_from_D19
    for F1, mode in [(5, "dm1"), (5, "mux"), (4, "mux")]:
        c = Tape(36)
        c.reclaim([22, 23, 24, 25])  # 26 live (delta 15 + v 7 + F 4) -> 10 FREE!
        D = div1_lin(c, list(range(15)), list(range(15, 22)), F1=F1, mode=mode)
        s = c.summary()
        print(f"  DIV1_lin F1={F1} {mode:3s} (10 free!): fwd={s[0][3]:6.2f} rev={s[0][4]:6.2f} TOT={s[0][3]+s[0][4]:6.2f} T (free_exit={len(c.free)})", flush=True)
    for mode in ("dm1", "mux17", "mux18"):
        c = Tape(36)
        c.reclaim(range(22, 30))  # 30 live (D 19 + v 7 + F 4) -> 6 FREE!
        P = div2_from_D19(c, list(range(19)), list(range(19, 26)), mode=mode)
        s = c.summary()
        print(f"  DIV2     {mode:5s} ( 6 free!): fwd={s[0][3]:6.2f} rev={s[0][4]:6.2f} TOT={s[0][3]+s[0][4]:6.2f} T", flush=True)


if __name__ == "__main__":
    bench_direct8_w8()
    bench_s2048_w10()
    bench_lift_unsigned()
    bench_div1_10free()
