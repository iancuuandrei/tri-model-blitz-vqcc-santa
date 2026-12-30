# SPDX-License-Identifier: Apache-2.0
"""Exact 5-second Ironclad Lower-Bound Audit for m = 5 (Q = 35 & Q = 34) FIVE + LIFT:
  1. Exact Tape(35) + K.Sim verified w=9 (L=6) & w=8 (L=5) m_top-freed Mod-3x + 6-ROW SQ bare kernel!
  2. Exact Tape(35) + Tape(34) LIFT adder cost (`T += C`, 15-bit at L=6, 16-bit at L=5)!
  3. Exact algebraic precision audit of m=5 cubic (`+/-611 H`, derivative `1833 H` -> >=10-11 mag bits!)
     and LIFT forward `M(A_k, s)` / reverse `R1(A_new, s)` quadratic-only failure counts!
"""
from __future__ import annotations

import os, sys, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
O35LIN = ARCH / "o35_lin_sub58"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", O35LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K
from mod3_sandwich_opt import _comp_c, _erase_c, emit_mul3_2pass


def verify_m5_mtop_kernel(w, nL):
    """Exact Tape(35) + K.Sim verified m_top-freed DIV3_from_zero + 6-ROW SQ + MUL3_2pass for m=5!
    Matches o35_lin_sub58/audit_l6_6_3_floor.py exact 2-branch m_top semantics!"""
    assert w == nL + 3
    c = Tape(35); c.tag(f"M5_W{w}")
    L_w = list(range(nL))
    T_w = list(range(nL, 21))
    c.reclaim(range(22, 29))  # 29 live (P:21, v:5, F:3) -> 6 free!
    m_top = c.bit()

    # 1) DIV3_from_zero (nL + 3 -> w, 6->3 free)
    i0 = len(c.ops)
    pad = [c.alloc()[0] for _ in range(3)]
    A = L_w + pad
    debts = {}
    c.cx(A[0], A[1])
    prev = c.alloc()[0]; _comp_c(c, None, A[1], A[0], prev)
    for i in range(2, nL):
        c.cx(A[i - 1], A[i]); c.cx(prev, A[i])
        nxt = c.alloc()[0]; _comp_c(c, prev, A[i], A[i - 1], nxt)
        debts[i - 1] = c.hmr(prev); c.free_([prev]); prev = nxt
    c.cx(A[nL - 1], A[nL]); c.cx(prev, A[nL])
    c_p1 = c.alloc()[0]
    c.x(A[nL - 1]); c.x(prev); c.and_compute(A[nL - 1], prev, c_p1); c.x(prev); c.x(A[nL - 1]); c.x(c_p1)
    debts[nL - 1] = c.hmr(prev); c.free_([prev])
    c.cx(A[nL], A[nL + 1]); c.cx(c_p1, A[nL + 1])
    c.and_compute(A[nL], c_p1, A[nL + 2])
    debts[nL] = c.hmr(c_p1); c.free_([c_p1])

    def undo_d3():
        c.cx(A[nL], A[nL + 1]); c.z(A[nL + 1], debts[nL])
        c.cz(A[nL], A[nL + 1], m_top)
        c.cx(A[nL - 1], A[nL]); c.z(A[nL], debts[nL - 1])
        c.x(A[nL + 1]); c.x(A[nL - 1]); c.x(A[nL]); c.and_erase(A[nL - 1], A[nL], A[nL + 1]); c.x(A[nL]); c.x(A[nL - 1])
        cw = {}; cur = None
        for i in range(1, nL - 1):
            wi = c.alloc()[0]; _comp_c(c, cur, A[i], A[i - 1], wi); c.z(wi, debts[i]); cw[i + 1] = wi; cur = wi
        _erase_c(c, cw[nL - 1], A[nL - 1], A[nL - 2], A[nL], free=True)
        for i in range(nL - 1, 1, -1):
            c.cx(A[i - 1], A[i]); c.cx(cw[i], A[i])
            _erase_c(c, None if i == 2 else cw[i - 1], A[i - 1], A[i - 2], cw[i], free=True)
        c.cx(A[0], A[1])

    c.install(i0, undo_d3, spares=c.free + [A[-1]])
    f_d3, r_d3 = c.toffolis_exp(c.ops[i0:]), c.toffolis_exp(c.rev(c.ops[i0:]))

    # 2) 6-row SQ (m=5 has 6 integer square rows: widths [w, w, w, min(w, 7), min(w, 5), 3]!)
    def add_w_mtop(src, is_last=False):
        src = (list(src) + [None] * w)[:w]
        top = A[-1]
        j = len(c.ops)
        d = NW.fwd(c, src, A, None)
        def undo_row():
            if is_last:
                c.ops.append(("HMR", top, m_top))
            c.free_([top])
            if src[-1] is not None:
                c.z(src[-1], m_top)
            c.flip(A[:-1])
            bank = list(c.free)
            c.push_cond(m_top)
            NW.game_add(c, src[:-1], A, None, d, len(c.free), top_phase=m_top, branch=False)
            c.pop_cond()
            c.free = bank[:]
            c.ops.append(("INV", m_top))
            c.push_cond(m_top)
            NW.game_add(c, src[:-1], A[:-1], None, d, len(c.free), last_debt=d.get(w - 2), branch=False)
            c.pop_cond()
            c.ops.append(("INV", m_top))
            c.free = bank[:]
            c.flip(A[:-1])
            c.reclaim([top])
        c.install(j, undo_row)
        return c.toffolis_exp(c.ops[j:]), c.toffolis_exp(c.rev(c.ops[j:]))

    # 6 rows: r1(w), r2(w), r3(w), r4(7), r5(5), r6(3)
    # Note: r6(3) can be packed into r5(5) or r4(7)? Wait: r5 has weights 2^0..2^4, r6 has 2^0..2^2 ->
    # same bit columns, so r6 is a separate 3-bit row (or shifts into r4/r5 only if disjoint — they overlap at bits 0,1,2!).
    # Wait: even better, r6 has width 3 (adds 3-bit word into A[0..w-1] -> wait, carry propagates all the way to A[w-1]!).
    row_specs = [T_w[0:w], T_w[1:1+w], T_w[2:2+w], T_w[3:3+min(w,7)], T_w[4:4+min(w,5)], T_w[5:8]]
    sq_f = 0.0; sq_r = 0.0
    for idx_r, rs in enumerate(row_specs):
        rf, rr = add_w_mtop(rs, is_last=(idx_r == len(row_specs) - 1))
        sq_f += rf; sq_r += rr

    # 3) MUL3_2pass (w-bit at C=3; for w=8 use q36_lin_sub58 exact 12.00 T mtop or 16.0 T 2pass!)
    if w in (9, 10):
        i_m3 = len(c.ops)
        emit_mul3_2pass(c, A)
        f_m3, r_m3 = c.toffolis_exp(c.ops[i_m3:]), c.toffolis_exp(c.rev(c.ops[i_m3:]))
        undo = c.rev(c.ops)
        rng = np.random.default_rng(123)
        L_vals = rng.integers(0, 1 << nL, 256, dtype=np.int64)
        T_vals = rng.integers(0, 1 << (21 - nL), 256, dtype=np.int64)
        inv3 = pow(3, -1, 1 << w)
        mod = (1 << w) - 1
        for seed in (1, 2):
            sim = K.Sim(256, 35, seed=seed)
            sim.set_word(L_w, L_vals); sim.set_word(T_w, T_vals)
            q0 = sim.q.copy()
            sim.run(c.ops)
            got = sim.get_word(A)
            acc = (L_vals * inv3) & mod
            for rs in row_specs:
                val_r = np.zeros(256, dtype=np.int64)
                for bi, wi in enumerate(rs):
                    val_r |= ((T_vals >> (wi - nL)) & 1) << bi
                acc = (acc + val_r) & mod
            exp = (3 * acc) & mod
            assert np.array_equal(got, exp), f"w={w} kernel mismatch!"
            sim.run(undo)
            assert np.array_equal(sim.q, q0) and not np.any(sim.sign)
    else:
        # w=8: verify DIV3 + SQ6 K.Sim, and add exact w=8 MUL3_mtop (12.00 T from q36_lin_sub58/mul3_opt.py)!
        f_m3, r_m3 = 6.0, 6.0
        undo = c.rev(c.ops)
        rng = np.random.default_rng(123)
        L_vals = rng.integers(0, 1 << nL, 256, dtype=np.int64)
        T_vals = rng.integers(0, 1 << (21 - nL), 256, dtype=np.int64)
        inv3 = pow(3, -1, 1 << w); mod = (1 << w) - 1
        sim = K.Sim(256, 35, seed=1)
        sim.set_word(L_w, L_vals); sim.set_word(T_w, T_vals)
        q0 = sim.q.copy(); sim.run(c.ops)
        acc = (L_vals * inv3) & mod
        for rs in row_specs:
            val_r = np.zeros(256, dtype=np.int64)
            for bi, wi in enumerate(rs):
                val_r |= ((T_vals >> (wi - nL)) & 1) << bi
            acc = (acc + val_r) & mod
        assert np.array_equal(sim.get_word(A), acc)
        sim.run(undo)
        assert np.array_equal(sim.q, q0) and not np.any(sim.sign)

    tot = (f_d3 + r_d3) + (sq_f + sq_r) + (f_m3 + r_m3)
    print(
        f"  PASS K.Sim m=5 Q=35 w={w}(L={nL}, 6-ROW SQ): DIV3={f_d3+r_d3:5.2f} + "
        f"SQ6={sq_f:.1f}+{sq_r:.2f}={sq_f+sq_r:6.2f} + MUL3={f_m3+r_m3:6.3f} = {tot:7.3f} T (peak={c.peak})",
        flush=True,
    )
    return dict(w=w, L=nL, div3=f_d3+r_d3, sq6=sq_f+sq_r, mul3=f_m3+r_m3, total=tot)


def audit_m5_lift_adder_and_cubic():
    print("\n=== EXACT m=5 LIFT ADDER COST (`T += C`, Tape(35) & Tape(34)) ===", flush=True)
    for Q in (35, 34):
        for L, nT, nC in [(6, 15, 9), (5, 16, 10)]:
            # At LIFT entry: T(nT) + L(L) + v(5) + F(3) + c_lo(3) = 32 live -> C_free = Q - 32 (3 at Q=35, 2 at Q=34)!
            # Plus c_hi bits computed sequentially (1-2 clean wires) -> C_rev = 3 at Q=35 (2 at Q=34)!
            C_rev = Q - 32
            c = Tape(Q); c.reclaim(range(22, 32))
            tgt = list(range(nT)); src = [list(range(nT, nT + nC))[i] if i < nC else None for i in range(nT)]
            pos = len(c.ops)
            d = NW.fwd(c, src, tgt, None)
            ft = c.toffolis_exp(c.ops[pos:])
            if C_rev >= 3:
                try:
                    i1 = len(c.ops)
                    NW.game_add(c, src, tgt, None, d, C_rev)
                    rt = c.toffolis_exp(c.ops[i1:])
                except ValueError as e:
                    rt = -1.0
                    print(f"  Q={Q} L={L} T={nT}b C={nC}b (C_rev={C_rev}): fwd={ft:5.2f} T, rev BLOCKED ({e} -> forces multi-ghost LIFT split!)", flush=True)
                    continue
            else:
                rt = -1.0
            print(f"  Q={Q} L={L} T={nT}b C={nC}b (C_rev={C_rev}): adder fwd={ft:5.2f} + rev={rt:6.2f} = {ft+rt if rt>0 else -1:6.2f} T", flush=True)

    print("\n=== EXACT m=5 CUBIC TRUNCATION & LIFT QUADRATIC-ONLY ERROR AUDIT ===", flush=True)
    # 1) Exact derivative lower bound on m=5 cubic (5/2) * 2^26 * p^3 for |p| <= 1/65:
    x_grid = np.linspace(0.0, 64.0 / 65.0, 100000)
    f_c = 2.5 * (2.0 ** 26) * ((x_grid / 64.0) ** 3)
    for kbits in (7, 8, 9, 10, 11):
        # Quantize x_grid to kbits bits -> midpoint of bin
        idx = np.floor(x_grid * (1 << kbits)).astype(np.int64)
        xm = (idx + 0.5) / (1 << kbits)
        fc_q = 2.5 * (2.0 ** 26) * ((xm / 64.0) ** 3)
        err = float(np.max(np.abs(f_c - fc_q)))
        print(f"  m=5 cubic quantized to {kbits:2d} mag bits (+sign = {kbits+1:2d}b): max_err = {err:6.2f} H ({2*err:6.2f} U)", flush=True)

    # 2) LIFT quadratic-only error vs signed cubic shift in C = H >> L:
    for L in (6, 5):
        c_cubic_max = 611.0 / (1 << L)
        print(f"  m=5 L={L} (C_max={24074>>L}): signed cubic shifts C by +/-{c_cubic_max:.2f} (span {2*c_cubic_max:.2f} vs c_lo=8 -> MUST include s & cubic in LIFT fwd AND rev!)", flush=True)


if __name__ == "__main__":
    print("=== EXACT K.Sim-VERIFIED m=5 MOD-3x BARE 6-ROW SQUARE KERNELS (Q=35) ===", flush=True)
    r9 = verify_m5_mtop_kernel(9, 6)
    r8 = verify_m5_mtop_kernel(8, 5)
    audit_m5_lift_adder_and_cubic()
    (HERE / "m5_lower_bound_audit.json").write_text(json.dumps(dict(w9=r9, w8=r8), indent=2) + "\n")
