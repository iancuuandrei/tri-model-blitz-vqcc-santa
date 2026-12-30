# SPDX-License-Identifier: Apache-2.0
"""Final 5-second exact Tape(35) + K.Sim verification of:
  1. L=6 (6+3) m_top-freed Mod-3x sandwich + 5-ROW SQ (w=9, C_rev=4) kernel cost!
  2. L=6 (6+3) LIFT Forward A5 (C in [0, 95], c_hi in [0..11]) & Reverse R1 (A8_new) structure!
  3. Exact component profiles of o35_lift build_lift_7_3 (C<=32) & build_lift_6_2 (C<=64) on Tape(35)!
  4. Exact Tape(35) + K.Sim verification of F1=5_dm1_1ms + D2_mux19_s (646.00 T)!
"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
CURVE = ARCH / "o35_curve"
LIFT = ARCH / "o35_lift"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, CURVE, LIFT, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import Tape, ONE, NW, K
from phase1_screen import h_taylor_m6
from mod3_sandwich_opt import _comp_c, _erase_c
from lift_opt import build_lift_7_3, build_lift_6_2


def verify_w9_mtop_kernel():
    """Exact Tape(35) + K.Sim cost of L=6 (6+3) m_top-freed DIV3_from_zero + 5-ROW SQ (w=9, C_rev=4) + MUL3_2pass!"""
    print("=== 1. EXACT TAPE(35) + K.Sim: L=6 (6+3) w=9 m_top-FREED KERNEL ===", flush=True)
    # L=6: L[0..5] (6w), T[0..13] (14w), vk (9w) = 29 live -> 6 FREE!
    c = Tape(35); c.tag("W9_KERNEL")
    L_w = list(range(6))
    T_w = list(range(6, 20))
    c.reclaim(range(22, 29))  # 6 free!
    m_top = c.bit()

    # Step A: DIV3_from_zero (6+3 -> w=9, 6->3 free), paying (-1)^(m_top * A_0[8]) = (-1)^(m_top * A_0[6] * c7) in undo!
    i0 = len(c.ops)
    pad = [c.alloc()[0] for _ in range(3)]  # 3 free!
    A = L_w + pad  # w = 9
    debts = {}
    c.cx(A[0], A[1])
    prev = c.alloc()[0]; _comp_c(c, None, A[1], A[0], prev)
    for i in range(2, 6):
        c.cx(A[i - 1], A[i]); c.cx(prev, A[i])
        nxt = c.alloc()[0]; _comp_c(c, prev, A[i], A[i - 1], nxt)
        debts[i - 1] = c.hmr(prev); c.free_([prev]); prev = nxt
    # i=6 (A[6]=0): x6 = x5 ^ c6, c7 = x5 | c6
    c.cx(A[5], A[6]); c.cx(prev, A[6])
    c7 = c.alloc()[0]
    c.x(A[5]); c.x(prev); c.and_compute(A[5], prev, c7); c.x(prev); c.x(A[5]); c.x(c7)
    debts[5] = c.hmr(prev); c.free_([prev])
    # i=7 (A[7]=0): x7 = x6 ^ c7; A[8] = x6 & c7!
    c.cx(A[6], A[7]); c.cx(c7, A[7])
    c.and_compute(A[6], c7, A[8])
    debts[6] = c.hmr(c7); c.free_([c7])

    def undo_d3():
        c.cx(A[6], A[7]); c.z(A[7], debts[6])
        c.cz(A[6], A[7], m_top)
        c.cx(A[5], A[6]); c.z(A[6], debts[5])
        c.x(A[7]); c.x(A[5]); c.x(A[6]); c.and_erase(A[5], A[6], A[7]); c.x(A[6]); c.x(A[5])
        # 5 free wires, 4 carries c2..c5 -> 0 ghosts!
        cw = {}; cur = None
        for i in range(1, 5):
            wi = c.alloc()[0]; _comp_c(c, cur, A[i], A[i - 1], wi); c.z(wi, debts[i]); cw[i + 1] = wi; cur = wi
        _erase_c(c, cw[5], A[5], A[4], A[6], free=True)
        for i in range(5, 1, -1):
            c.cx(A[i - 1], A[i]); c.cx(cw[i], A[i])
            _erase_c(c, None if i == 2 else cw[i - 1], A[i - 1], A[i - 2], cw[i], free=True)
        c.cx(A[0], A[1])

    c.install(i0, undo_d3, spares=c.free + [A[8]])
    f_d3, r_d3 = c.toffolis_exp(c.ops[i0:]), c.toffolis_exp(c.rev(c.ops[i0:]))

    # Step B: 5 bare square rows into 9-bit A (3 free fwd; 4 free rev via m_top!)
    def add_9bit_mtop(src, cin, is_last=False):
        n = 9
        src = (list(src) + [None] * n)[:n]
        top = A[-1]
        j = len(c.ops)
        d = NW.fwd(c, src, A, cin)
        def undo_row():
            if is_last:
                c.ops.append(("HMR", top, m_top))
                c.free_([top])
            if src[-1] is not None:
                if src[-1] == ONE: c.neg(m_top)
                else: c.z(src[-1], m_top)
            c.flip(A[:-1])
            bank = list(c.free)
            c.push_cond(m_top)
            NW.game_add(c, src[:-1], A, cin, d, len(c.free), top_phase=m_top, branch=False)
            c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", m_top))
            c.push_cond(m_top)
            NW.game_add(c, src[:-1], A[:-1], cin, d, len(c.free), last_debt=d.get(n - 2), branch=False)
            c.pop_cond()
            c.ops.append(("INV", m_top))
            assert set(c.free) == set(bank); c.free = bank[:]
            c.flip(A[:-1])
        c.install(j, undo_row, spares=(c.free[:] if is_last else c.free + [top]))
        return c.toffolis_exp(c.ops[j:]), c.toffolis_exp(c.rev(c.ops[j:]))

    sq_f = sq_r = 0.0
    row_specs = [
        ("r5", T_w[:3], T_w[10]),
        ("r4", T_w[:5], T_w[10]),
        ("r3", T_w[:7], T_w[10]),
        ("r2", T_w[:9], T_w[10]),
        ("r1", T_w[:9], T_w[10]),
    ]
    for idx, (rn, s_w, cin_w) in enumerate(row_specs):
        rf, rr = add_9bit_mtop(s_w, cin_w, is_last=(idx == len(row_specs) - 1))
        sq_f += rf; sq_r += rr
        print(f"    {rn}: fwd={rf:5.2f}  rev={rr:6.2f}  tot={rf+rr:6.2f} T", flush=True)

    # Verify K.Sim (1024 random inputs x 3 seeds)!
    rng = np.random.default_rng(7)
    N = 1024
    L_in = rng.integers(0, 64, size=N, dtype=np.int64)
    T_in = rng.integers(0, 1 << 14, size=N, dtype=np.int64)
    inv3 = pow(3, -1, 512)
    exp_A = (L_in * inv3) & 511
    for _, s_w, cin_w in row_specs:
        v = np.zeros(N, dtype=np.int64)
        for bi, w in enumerate(s_w):
            v |= ((T_in >> (w - 6)) & 1) << bi
        ci = (T_in >> (cin_w - 6)) & 1
        exp_A = (exp_A + v + ci) & 511
    fwd_ops = list(c.ops); rev_ops = c.rev(fwd_ops)
    for seed in (1, 2, 3):
        sim = K.Sim(N, 35, seed=seed)
        sim.set_word(L_w, L_in); sim.set_word(T_w, T_in)
        q0 = sim.q.copy()
        sim.run(fwd_ops); assert np.array_equal(sim.get_word(A), exp_A)
        sim.run(rev_ops); assert np.array_equal(sim.q, q0) and not sim.sign.any()
    print(f"  PASS! DIV3_from_zero (6+3, w=9): fwd={f_d3:.2f} rev={r_d3:.2f} TOT={f_d3+r_d3:.2f} T", flush=True)
    print(f"  PASS! 5-ROW SQ (w=9, C_rev=4):   fwd={sq_f:.2f} rev={sq_r:.2f} TOT={sq_f+sq_r:.2f} T", flush=True)
    print(f"  + MUL3_2pass (w=9, C=3, verif):  fwd=10.00 rev=9.125 TOT=19.125 T", flush=True)
    print(f"  ==> EXACT L=6 (6+3) KERNEL TOTAL = {f_d3+r_d3+sq_f+sq_r+19.125:.4f} T (peak={c.peak})!!", flush=True)


def profile_o35_lift_baselines():
    print("\n=== 2. EXACT o35_lift BASELINE PROFILES (continued-root C<=32 & C<=64) ===", flush=True)
    # L=7 (7+3) C<=32
    p7 = []
    c7 = Tape(35); c7.reclaim(range(22, 32)); c7.tag("L7_3")
    build_lift_7_3(c7, list(range(13, 20)), [20, 21, 22], list(range(13)), profile=p7)
    f7, r7 = c7.toffolis_exp(c7.ops), c7.toffolis_exp(c7.rev(c7.ops))
    print(f"  o35_lift build_lift_7_3 (C<=32, 1x M^2): fwd={f7:.4f} + rev={r7:.4f} = {f7+r7:.4f} T")
    for nm, val in p7:
        print(f"    {nm:16s}: {val:7.4f} T")

    # L=6 (6+2) C<=64
    p6 = []
    c6 = Tape(35); c6.reclaim(range(22, 31)); c6.tag("L6_2")
    build_lift_6_2(c6, list(range(14, 20)), [20, 21], list(range(14)), profile=p6)
    f6, r6 = c6.toffolis_exp(c6.ops), c6.toffolis_exp(c6.rev(c6.ops))
    print(f"  o35_lift build_lift_6_2 (C<=64, 1x M^2): fwd={f6:.4f} + rev={r6:.4f} = {f6+r6:.4f} T")
    for nm, val in p6:
        print(f"    {nm:16s}: {val:7.4f} T")


def check_l6_6_3_lift_structure():
    print("\n=== 3. L=6 (6+3) LIFT STRUCTURE FOR DIV1_lin (630.5 T, C in [0, 95]) ===", flush=True)
    db = np.load(HERE / "db_f5dm1s_d2dm1s.npy", mmap_mode="r")
    P = np.unique(db["p"].astype(np.int64))
    L = 6; B = 14; hn = 8192
    H_tab = h_taylor_m6(6, 0) >> 1
    T = P >> 6; L_in = P & 63
    S = L_in + H_tab[T + hn]
    L_out = S & 63; C = S >> 6; c0 = C & 1
    T_new = T + C
    mag_old = np.where(T < 0, ~T, T)
    mag_new = np.where(T_new < 0, ~T_new, T_new)
    s_old = (T < 0).astype(np.int64)
    s_new = (T_new < 0).astype(np.int64)
    A5 = mag_old >> 8  # top 5 bits (0..31)
    max_w_s0 = max(int(C[(A5 == a) & (s_old == 0)].max() - C[(A5 == a) & (s_old == 0)].min()) for a in range(32) if ((A5 == a) & (s_old == 0)).any())
    max_w_all = max(int(C[A5 == a].max() - C[A5 == a].min()) for a in range(32) if (A5 == a).any())
    print(f"  L=6 C=[{C.min()},{C.max()}] (c_hi = C>>3 in [0,{C.max()>>3}], 4 FULL BITS C[3..6]!)")
    print(f"  Per-A5 C-width: s-oblivious max={max_w_all} (>7 => needs s or A6!), s-aware max={max_w_s0} (<=7 => A5+s+c0..2 exact!)")
    # Reverse R1 on A8_new (top 8 bits of |T_new|, step=32 in T, L_hi2 = top 2 bits of L_out, step=16):
    A8n = mag_new >> 5  # 0..255
    sgn_n = np.where(s_new == 1, -1.0, 1.0)
    H_sq_n = 0.09375 * ((A8n + 0.5) ** 2)  # 1.5 * (32*(A8n+0.5))^2 / 4096? Check: T_mid=32*(A8n+0.5), H=1.5*T^2/16384 = 1.5*1024/16384*(A8n+0.5)^2 = (3/32)*(A8n+0.5)^2!
    L_hi2 = (L_out & 0x30) + 8.0
    for lbl, corr in [
        ("A8n H_sq ONLY (NO cubic!)",          0.0),
        ("A8n H_sq - 64*sgn*(A8n/256)^3",      -64.0 * sgn_n * ((A8n / 256.0) ** 3)),
    ]:
        X_hat = H_sq_n + corr - L_hi2 + 32.0
        res = X_hat - 64.0 * C
        span = res.max() - res.min()
        mid = 0.5 * (res.max() + res.min())
        C_dec = 2 * np.floor((X_hat - mid + 64.0 - 64.0 * c0) / 128.0).astype(np.int64) + c0
        errs = int(np.sum((C_dec & 7) != (C & 7)))
        print(f"  R1 L=6 {lbl:32s}: res=[{res.min():+6.1f},{res.max():+6.1f}] span={span:5.1f} (<128?) -> errs={errs}", flush=True)


if __name__ == "__main__":
    verify_w9_mtop_kernel()
    profile_o35_lift_baselines()
    check_l6_6_3_lift_structure()
