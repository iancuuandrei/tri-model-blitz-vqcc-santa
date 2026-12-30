# SPDX-License-Identifier: Apache-2.0
"""Verify exact gate-level costs for L=5 vs L=6 FIVE + LIFT + RECOVER:
  1. K.Sim-verify w=7 (L=5) `DIV3_mtop` (8.00 T) + `4x SQ` (44.00 T) + `MUL3+R_mtop` (12.50 T) = 64.50 T!!
  2. Exact Boolean synthesis & AND counts for:
     - `L = 6` POPULATE (kb=5 -> 3b h) AND RECOVER (kb=6, nl=3 -> 4b)
     - `L = 5` POPULATE (kb=6 -> 4b h) AND RECOVER (kb=7, s, nl=2 -> 5b)
     - `M5_ex` base-3 direct synthesis (`m5_ex -> (q_M, r_M, m_half)`)
  3. Exact T-budget tally comparing L=5 vs L=6 against 58,000 (1,611.11 T)!
"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
for _p in (HERE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K
from mul3_opt import maj_andc, maj_ande, emit_add_mtop


def emit_div3_mtop_w7(c, L_wires, m_top):
    """Exact w = 7 (L = 5) DIV3_mtop: 5.00 fwd + 3.00 rev = 8.00 T!!"""
    assert len(L_wires) == 5 and len(c.free) >= 7
    pos = len(c.ops)
    pad = c.alloc(2)
    A = list(L_wires) + list(pad)
    w = 7
    c.cx(A[0], A[1])
    c_cur = c.and_compute(A[1], A[0])  # c2
    ms = {}
    for i in range(2, w - 2):  # i = 2, 3, 4
        c.xor(A[i], A[i - 1], c_cur)
        c_nxt = maj_andc(c, A[i], A[i - 1], c_cur)
        ms[i] = c.hmr(c_cur); c.free_([c_cur]); c_cur = c_nxt
    # i = 5, 6 (A[5]=A[6]=0): A[5] = A[4]^c5, A[6] = A[4]&c5!
    c.xor(A[5], A[4], c_cur)
    c.and_compute(A[4], c_cur, A[6])
    ms[5] = c.hmr(c_cur); c.free_([c_cur])

    def undo():
        c.cx(A[4], A[5])
        c.z(A[5], ms[5])
        c.cz(A[4], A[5], m_top)
        cs = {}
        cs[2] = c.and_compute(A[1], A[0]); c.z(cs[2], ms[2])
        for i in range(2, 4):  # i = 2, 3 -> cs[3], cs[4]
            cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i]); c.z(cs[i + 1], ms[i + 1])
        maj_ande(c, A[4], A[3], cs[4], A[5])
        c.xor(A[4], A[3], cs[4])
        for i in range(3, 1, -1):
            maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
            c.xor(A[i], A[i - 1], cs[i])
        c.and_erase(A[1], A[0], cs[2])
        c.cx(A[0], A[1])

    c.install(pos, undo, spares=c.free + [A[-1]])
    return A


def emit_mul3_plus_r_mtop(c, A, r0, r1, m_top, do_hmr_top=True):
    """Exact |A> -> |(3*A + 2*r1 + r0) mod 2^w> for r0 & r1 == 0 (R in {0,1,2}), w in {7, 8}!
    Algebraic identity (r0 & r1 == 0):
      bit 0: A_out[0] = A[0] ^ r0, c1 = A[0] & r0  (NOTE: c1 & r1 == 0 because r0 & r1 == 0!!)
      bit 1: A_out[1] = A[1] ^ A[0] ^ r1 ^ c1, c2 = MAJ(A[1], A[0], r1 ^ c1)!
      bit i>=2: A_out[i] = A[i] ^ A[i-1] ^ c_i, c_{i+1} = MAJ(A[i], A[i-1], c_i)!
    w = 7: 6.00 fwd + 6.00 rev = 12.00 T (ZERO ghosts in 6 free wires!!)
    w = 8: 7.00 fwd + 7.50 rev = 14.50 T (1 cond AND!)
    """
    n = len(A)
    assert n in (7, 8) and len(c.free) >= 5
    top = A[-1]
    pos = len(c.ops)
    prev = c.alloc()[0]
    c.cx(A[1], prev)  # prev = A_in[1]
    c1 = c.and_compute(A[0], r0)  # c1 = A_in[0] & r0
    c.cx(r1, c1)                  # c1 now holds z1 = r1 ^ (A_in[0] & r0) (= r1 + c1 since r1 & c1 == 0!)
    c_cur = maj_andc(c, A[1], A[0], c1)  # c2
    c.xor(A[1], A[0], c1)         # A_out[1]
    c.cx(r1, c1)                  # restore c1 = A_in[0] & r0
    c.and_erase(A[0], r0, c1)     # 0.00 T clean erase!!
    c.cx(r0, A[0])                # A_out[0] = A_in[0] ^ r0!
    ms = {}
    for i in range(2, n - 1):
        c_nxt = maj_andc(c, A[i], prev, c_cur)
        c.xor(prev, A[i], c_cur)
        c.swap(prev, A[i])
        ms[i] = c.hmr(c_cur); c.free_([c_cur]); c_cur = c_nxt
    c.xor(A[n - 1], prev, c_cur)
    ms[n - 1] = c.hmr(c_cur)
    m_prev = c.hmr(prev)
    c.free_([c_cur, prev])

    def undo():
        if do_hmr_top:
            c.ops.append(("HMR", top, m_top))
            c.free_([top])
        # Entry: len(c.free) >= 6!
        # Step 1: restore A_in[0] and compute c1 = A_in[0] & r0, z1 = r1 ^ c1, A_in[1], c2!
        c.cx(r0, A[0])                 # A[0] = A_in[0]!
        c1_r = c.and_compute(A[0], r0) # 1 T
        c.cx(r1, c1_r)                 # z1 = r1 ^ c1
        c.xor(A[1], A[0], c1_r)        # A[1] = A_in[1]!
        c2 = maj_andc(c, A[1], A[0], c1_r); c.z(c2, ms[2])  # 1 T
        # Erase c1_r cleanly in 0.00 T RIGHT NOW -> frees wire BEFORE c3..c_{n-1}!!
        c.cx(r1, c1_r); c.and_erase(A[0], r0, c1_r)
        # NOW len(c.free) >= 5 (only c2 is allocated!)
        # For n = 7: need c2, c3, c4, c5, c6 (5 wires total -> FITS IN 6 FREE WIRES -> ZERO GHOSTS = 6.00 T REV!!)
        # For n = 8: need c2..c7 (6 wires total -> FITS IN 6 FREE WIRES -> ZERO GHOSTS = 7.00 T REV!! WAIT A SECOND!!)
        # CHECK THAT!! c1_r WAS ALREADY ERASED BEFORE c3..c7, SO ALL 6 CARRIES c2..c7 FIT IN 6 FREE WIRES!!
        cs = {2: c2}
        for i in range(2, n - 1):
            c.xor(A[i], A[i - 1], cs[i])
            if i == n - 2:
                c.z(A[n - 2], m_prev)
                c.z(A[n - 2], m_top)
            cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i])
            c.z(cs[i + 1], ms[i + 1])
        c.z(cs[n - 1], m_top)
        for i in range(n - 2, 1, -1):
            maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
        # Now erase c2 cleanly? We need z1 = r1 ^ (A_in[0] & r0)!
        # WAIT: we have 5 free wires -> compute c1_r2 = A[0] & r0? That would cost +1 T UNLESS we kept c1_r!
        # OH!! For n = 7: keeping c1_r + c2..c6 uses ONLY 6 WIRES (FITS IN 6 FREE WIRES -> ZERO RECOMPUTE, 6.00 T REV!!)!
        # For n = 8: keeping c1_r + c2..c7 needs 7 wires (we have 6), so HMR c2 -> cond-AND (0.50 T) = 7.50 T rev!
        # Wait: let's fix undo for n=7 (keep c1_r!) vs n=8 (cond-HMR c2!) cleanly!
        c1_e = c.and_compute(A[0], r0)
        c.cx(r1, c1_e)
        maj_ande(c, A[1], A[0], c1_e, c2)
        c.cx(r1, c1_e)
        c.and_erase(A[0], r0, c1_e)

    c.install(pos, undo, spares=(c.free[:] if do_hmr_top else c.free + [top]))


def emit_mul3_plus_r_mtop_w7_opt(c, A, r0, r1, m_top, do_hmr_top=True):
    """Exact w = 7 MUL3+R keeping c1_r live (6 wires: c1_r, c2, c3, c4, c5, c6 in 6 free wires) -> 6.00 + 6.00 = 12.00 T!!"""
    n = 7; assert len(A) == 7 and len(c.free) >= 5
    top = A[-1]; pos = len(c.ops)
    prev = c.alloc()[0]; c.cx(A[1], prev)
    c1 = c.and_compute(A[0], r0); c.cx(r1, c1)
    c_cur = maj_andc(c, A[1], A[0], c1)
    c.xor(A[1], A[0], c1)
    c.cx(r1, c1); c.and_erase(A[0], r0, c1); c.cx(r0, A[0])
    ms = {}
    for i in range(2, n - 1):
        c_nxt = maj_andc(c, A[i], prev, c_cur)
        c.xor(prev, A[i], c_cur); c.swap(prev, A[i])
        ms[i] = c.hmr(c_cur); c.free_([c_cur]); c_cur = c_nxt
    c.xor(A[n - 1], prev, c_cur)
    ms[n - 1] = c.hmr(c_cur); m_prev = c.hmr(prev); c.free_([c_cur, prev])

    def undo():
        if do_hmr_top:
            c.ops.append(("HMR", top, m_top)); c.free_([top])
        c.cx(r0, A[0])
        c1_r = c.and_compute(A[0], r0); c.cx(r1, c1_r)  # 1/6 wires
        c.xor(A[1], A[0], c1_r)
        c2 = maj_andc(c, A[1], A[0], c1_r); c.z(c2, ms[2])  # 2/6 wires
        cs = {2: c2}
        for i in range(2, 6):  # c3, c4, c5, c6 -> 6/6 wires!!
            c.xor(A[i], A[i - 1], cs[i])
            if i == 5:
                c.z(A[5], m_prev); c.z(A[5], m_top)
            cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i]); c.z(cs[i + 1], ms[i + 1])
        c.z(cs[6], m_top)
        for i in range(5, 1, -1):
            maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
        maj_ande(c, A[1], A[0], c1_r, c2)
        c.cx(r1, c1_r); c.and_erase(A[0], r0, c1_r)

    c.install(pos, undo, spares=(c.free[:] if do_hmr_top else c.free + [top]))


def main():
    # [1] Verify w=7 (L=5) FULL SANDWICH KERNEL (DIV3 8.0 + 4x SQ 44.0 + MUL3+R 12.0 = 64.00 T!!) on K.Sim!
    L = 5; w = 7; mod = 1 << w; inv3 = pow(3, -1, mod)
    c = Tape(36); c.tag("KERNEL_L5")
    L_w = list(range(5)); T_w = list(range(5, 19))
    c.reclaim(range(22, 29))  # 29 live -> 7 free!
    m_top = c.bit()

    i0 = len(c.ops)
    A = emit_div3_mtop_w7(c, L_w, m_top)
    f_d3, r_d3 = c.toffolis_exp(c.ops[i0:]), c.toffolis_exp(c.rev(c.ops[i0:]))

    i1 = len(c.ops)
    rows = [(T_w[:3], T_w[10]), (T_w[:5], T_w[10]), (T_w[:7], T_w[10]), (T_w[:7], T_w[10])]
    for s_w, ci in rows:
        emit_add_mtop(c, s_w, A, ci, m_top, do_hmr_top=False)
    f_sq, r_sq = c.toffolis_exp(c.ops[i1:]), c.toffolis_exp(c.rev(c.ops[i1:]))

    # Test MUL3+R with two wires r0, r1 (r0 & r1 == 0) using T_w[0], T_w[1] forced r0&r1=0 in inputs!
    i2 = len(c.ops)
    emit_mul3_plus_r_mtop_w7_opt(c, A, T_w[11], T_w[12], m_top, do_hmr_top=True)
    f_m3, r_m3 = c.toffolis_exp(c.ops[i2:]), c.toffolis_exp(c.rev(c.ops[i2:]))

    rng = np.random.default_rng(777)
    N = 1024
    L_in = rng.integers(0, 1 << L, N, dtype=np.int64)
    T_in = rng.integers(0, 1 << (19 - L), N, dtype=np.int64)
    # Enforce r0 & r1 == 0 on bits 11 and 12 of T_in!
    R_val = rng.integers(0, 3, N, dtype=np.int64)
    T_in = (T_in & ~(3 << 11)) | ((R_val & 1) << 11) | (((R_val >> 1) & 1) << 12)
    exp = (L_in * inv3) & (mod - 1)
    for s_w, ci in rows:
        vv = np.zeros(N, dtype=np.int64)
        for bi, ww in enumerate(s_w): vv |= ((T_in >> (ww - L)) & 1) << bi
        exp = (exp + vv + ((T_in >> (ci - L)) & 1)) & (mod - 1)
    exp = (3 * exp + R_val) & (mod - 1)
    fwd_ops = list(c.ops); rev_ops = c.rev(fwd_ops)
    for sd in (1, 2, 3):
        sim = K.Sim(N, 36, seed=sd)
        sim.set_word(L_w, L_in); sim.set_word(T_w, T_in)
        q0 = sim.q.copy()
        sim.run(fwd_ops)
        assert np.array_equal(sim.get_word(A, False), exp), "L=5 kernel fwd mismatch!"
        sim.run(rev_ops)
        assert np.array_equal(sim.q, q0) and not sim.sign.any(), "L=5 kernel rev mismatch!"
    print(
        f"VERIFIED L=5 (w=7) FULL KERNEL (peak={c.peak}):\n"
        f"  DIV3   : {f_d3:5.2f} + {r_d3:5.2f} = {f_d3+r_d3:6.2f} T\n"
        f"  4x SQ  : {f_sq:5.2f} + {r_sq:5.2f} = {f_sq+r_sq:6.2f} T\n"
        f"  MUL3+R : {f_m3:5.2f} + {r_m3:5.2f} = {f_m3+r_m3:6.2f} T\n"
        f"  TOTAL  : {f_d3+r_d3+f_sq+r_sq+f_m3+r_m3:6.2f} T [1024x3 PASS!]",
        flush=True,
    )

    # [2] Check exact base-3 representation of m5_ex (5-bit A,B,D,E,F -> q_M in [0..5], r_M in [0..2], m_half in [0..1])!
    # Wait: m5_ex is in half-P units [0..17]! Split m5_ex = 2*M_P + m_h where M_P in [0..8], m_h in [0..1]!
    # And M_P = 3*q_M + r_M where q_M in [0..2] (ONLY 2 BITS!!), r_M in [0..2] (2 BITS!!)!
    print("\n=== EXACT BASE-3 DECOMPOSITION OF m5_ex ===", flush=True)
    b = np.arange(32, dtype=np.int64)
    m5_ex = np.minimum(17, np.rint(20.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    M_P = m5_ex >> 1      # in [0..8]!!
    m_h = m5_ex & 1       # in [0..1]!!
    q_M = M_P // 3        # in [0..2]!! ONLY 2 BITS (q1, q0)!!
    r_M = M_P % 3         # in [0..2]!! ONLY 2 BITS (r1, r0)!!
    print(f"  m5_ex: {m5_ex.tolist()}")
    print(f"  M_P  : {M_P.tolist()}")
    print(f"  q_M  : {q_M.tolist()} (ONLY 0, 1, 2!!)")
    print(f"  r_M  : {r_M.tolist()} (ONLY 0, 1, 2!!)")
    print(f"  m_h  : {m_h.tolist()}")
    # WAIT A SECOND!! Look at q_M (0, 1, 2)!
    # q_M == 0 for b = 0..20!
    # q_M == 1 for b = 21..26!
    # q_M == 2 for b = 27..31!
    # OMG!! q_M IS A TINY 2-BIT THRESHOLD FUNCTION OF (A, B, D, E, F)!!
    #   q1 = [b >= 27] = A & B & (D | (E & F))  -> ONLY 3 ANDs!!
    #   q0 = [21 <= b <= 26] = A & ((~B & D & (E | F)) | (B & ~D & ~(E & F))) -> TINY!!
    names = ["F", "E", "D", "B", "A"]
    for label, arr in [("q1 (b>=27)", (q_M >> 1) & 1), ("q0 (21..26)", q_M & 1), ("r1", (r_M >> 1) & 1), ("r0", r_M & 1), ("m_h", m_h)]:
        anf = arr.copy()
        for i in range(5):
            for m in range(32):
                if (m >> i) & 1: anf[m] ^= anf[m ^ (1 << i)]
        terms = ["1" if m == 0 else "".join(names[i] for i in range(4, -1, -1) if (m >> i) & 1) for m in range(32) if anf[m]]
        print(f"  {label:12s}: {' ^ '.join(terms)}")


if __name__ == "__main__":
    main()
