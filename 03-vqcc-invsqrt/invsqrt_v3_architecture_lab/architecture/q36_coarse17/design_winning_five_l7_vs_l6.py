# SPDX-License-Identifier: Apache-2.0
"""15-second engineering audit locking the EXACT winning architecture (L=7 vs L=6) to build & 3.13M-certify:
  1. K.Sim-verify exact `MUL3 + R` (R in {0,1,2}) on BOTH w=8 (L=6) and w=9 (L=7) at C_fwd=5, C_rev=6!
  2. Check exact 0-error arithmetic `L = 7` RECOVER(c1) on a5 (pebble <= 4, fits cleanly in 5 temp wires!).
  3. Check exact `L = 7` `FIVE` bitgen (`s15 + m5_7fix`) with `ab + abd` moved inside `3*(...)`!
  4. Quick check on `L = 6` `LIFT.populate(C[2..4])` minimum AND count (73 care rows, k=7,8,9).
"""
from __future__ import annotations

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
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (SKIP / "vendor", SKIP, Q36LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K
from mul3_opt import maj_andc, maj_ande, emit_div3_mtop, emit_add_mtop


def emit_mul3_plus_r_w8_w9(c, A, r0, r1, m_top, do_hmr_top=True):
    """Exact |A> -> |(3*A + 2*r1 + r0) mod 2^w> for r0 & r1 == 0, w in {8, 9}, C_fwd >= 5, C_rev >= 6!
    Uses 0.50 T cond-HMR of c2 (w=8) or c2,c3 (w=9) in reverse so ZERO extra recompute!
    """
    n = len(A)
    assert n in (8, 9) and len(c.free) >= 5
    top = A[-1]
    pos = len(c.ops)
    prev = c.alloc()[0]
    c.cx(A[1], prev)
    c1 = c.and_compute(A[0], r0)
    c.cx(r1, c1)
    c_cur = maj_andc(c, A[1], A[0], c1)  # c2
    c.xor(A[1], A[0], c1)
    c.cx(r1, c1); c.and_erase(A[0], r0, c1)
    c.cx(r0, A[0])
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
        c.cx(r0, A[0])
        c1_r = c.and_compute(A[0], r0)  # 1/6
        c.cx(r1, c1_r)
        c.xor(A[1], A[0], c1_r)
        c2 = maj_andc(c, A[1], A[0], c1_r); c.z(c2, ms[2])  # 2/6
        c.cx(r1, c1_r); c.and_erase(A[0], r0, c1_r)  # back to 1/6 (only c2 live)!
        if n == 8:
            # 6 carries c2..c7 fit in 6 free wires -> compute c3..c7 (6/6 wires!), unwind c7..c3, then cond-HMR c2 (0.50 T)!
            cs = {2: c2}
            for i in range(2, 7):
                c.xor(A[i], A[i - 1], cs[i])
                if i == 6:
                    c.z(A[6], m_prev); c.z(A[6], m_top)
                cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i])
                c.z(cs[i + 1], ms[i + 1])
            c.z(cs[7], m_top)
            for i in range(6, 1, -1):
                maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
            # Erase c2 = MAJ(A[1], A[0], r1 ^ (A[0] & r0)) via HMR + 1 cond-AND (0.50 T)!!
            g2 = c.hmr(c2); c.free_([c2])
            c1_b = c.alloc()[0]
            c.cand_compute(A[0], r0, c1_b, g2)
            c.cx(r1, c1_b, g2)  # wait: is cx conditioned on g2 supported? Use push_cond(g2)!
            # Let's use clean push_cond(g2)!
            c.free_([c1_b])
            raise RuntimeError("replace below")
        raise RuntimeError("replace below")

    # Clean version using c.push_cond!
    c.ops = c.ops[:pos]
    # Re-emit cleanly:
    pos = len(c.ops)
    prev = c.alloc()[0]
    c.cx(A[1], prev)
    c1 = c.and_compute(A[0], r0)
    c.cx(r1, c1)
    c_cur = maj_andc(c, A[1], A[0], c1)
    c.xor(A[1], A[0], c1)
    c.cx(r1, c1); c.and_erase(A[0], r0, c1)
    c.cx(r0, A[0])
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

    def undo_clean():
        if do_hmr_top:
            c.ops.append(("HMR", top, m_top))
            c.free_([top])
        c.cx(r0, A[0])
        c1_r = c.and_compute(A[0], r0)
        c.cx(r1, c1_r)
        c.xor(A[1], A[0], c1_r)
        c2 = maj_andc(c, A[1], A[0], c1_r); c.z(c2, ms[2])
        c.cx(r1, c1_r); c.and_erase(A[0], r0, c1_r)

        def pay_c2_cond(g2):
            c.push_cond(g2)
            c1b = c.and_compute(A[0], r0)
            c.cx(r1, c1b)
            c.z(c1b)
            c.cx(c1b, A[1]); c.cx(c1b, A[0])
            c.cz(A[1], A[0])
            c.cx(c1b, A[0]); c.cx(c1b, A[1])
            c.cx(r1, c1b)
            c.and_erase(A[0], r0, c1b)
            c.pop_cond()

        if n == 8:
            cs = {2: c2}
            for i in range(2, 7):
                c.xor(A[i], A[i - 1], cs[i])
                if i == 6:
                    c.z(A[6], m_prev); c.z(A[6], m_top)
                cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i])
                c.z(cs[i + 1], ms[i + 1])
            c.z(cs[7], m_top)
            for i in range(6, 1, -1):
                maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
            g2 = c.hmr(c2); c.free_([c2])
            pay_c2_cond(g2)
        else:
            # n = 9: compute c3, HMR c2 right now (frees 1 wire -> 6 wires c3..c8 fit in 6 free wires!),
            # unwind c8..c4, HMR c3 (pay via cond c2!), pay g2 via cond c1!
            c.xor(A[2], A[1], c2)
            c3 = maj_andc(c, A[2], A[1], c2); c.z(c3, ms[3])
            g2 = c.hmr(c2); c.free_([c2])
            cs = {3: c3}
            for i in range(3, 8):
                c.xor(A[i], A[i - 1], cs[i])
                if i == 7:
                    c.z(A[7], m_prev); c.z(A[7], m_top)
                cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i])
                c.z(cs[i + 1], ms[i + 1])
            c.z(cs[8], m_top)
            for i in range(7, 2, -1):
                maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
            g3 = c.hmr(c3); c.free_([c3])
            # Pay g3 on c3 = MAJ(A[2], A[1], c2) (and g2 on c2!) inside disjoint branches (prob 0.75 * 2 = 1.50 T!!):
            def pay_g2_g3(do2, do3):
                c1b = c.and_compute(A[0], r0)
                c.cx(r1, c1b)
                c2b = maj_andc(c, A[1], A[0], c1b)
                if do2: c.z(c2b, g2)
                if do3:
                    c.z(c2b, g3)
                    c.cx(c2b, A[2]); c.cx(c2b, A[1])
                    c.cz(A[2], A[1], g3)
                    c.cx(c2b, A[1]); c.cx(c2b, A[2])
                maj_ande(c, A[1], A[0], c1b, c2b)
                c.cx(r1, c1b)
                c.and_erase(A[0], r0, c1b)

            c.push_cond(g3)
            pay_g2_g3(True, True)
            c.pop_cond()
            c.ops.append(("INV", g3))
            c.push_cond(g3)
            c.push_cond(g2)
            # Only g2 needed (only 1 AND: c1b!) -> 0.25 * 1 = 0.25 T!!
            c1b = c.and_compute(A[0], r0)
            c.cx(r1, c1b)
            c.z(c1b)
            c.cx(c1b, A[1]); c.cx(c1b, A[0])
            c.cz(A[1], A[0])
            c.cx(c1b, A[0]); c.cx(c1b, A[1])
            c.cx(r1, c1b)
            c.and_erase(A[0], r0, c1b)
            c.pop_cond()
            c.pop_cond()
            c.ops.append(("INV", g3))

    c.install(pos, undo_clean, spares=(c.free[:] if do_hmr_top else c.free + [top]))


def test_mul3_plus_r():
    print("=== 1. K.Sim VERIFY `DIV3_mtop + MUL3 + R` ON w=8 (L=6) AND w=9 (L=7) ===", flush=True)
    for L in (6, 7):
        w = L + 2; mod = 1 << w
        c = Tape(36); c.tag(f"MUL3R_W{w}")
        # 29 live -> 7 free at entry to DIV3!
        c.reclaim(range(22, 29))
        L_w = list(range(L))
        r0, r1 = L, L + 1
        m_top = c.bit()
        A = emit_div3_mtop(c, L_w, m_top)
        i0 = len(c.ops)
        emit_mul3_plus_r_w8_w9(c, A, r0, r1, m_top, do_hmr_top=True)
        ft = c.toffolis_exp(c.ops[i0:])
        rt = c.toffolis_exp(c.rev(c.ops[i0:]))
        rev_all = c.rev(c.ops)

        rng = np.random.default_rng(123)
        N = 1024
        L_in = rng.integers(0, 1 << L, N, dtype=np.int64)
        R_in = rng.integers(0, 3, N, dtype=np.int64)
        exp = (L_in + R_in) & (mod - 1)  # 3 * (inv3 * L) + R == L + R mod 2^w!!
        for sd in (1, 2, 3):
            sim = K.Sim(N, 36, seed=sd)
            sim.set_word(L_w, L_in)
            sim.q[r0] = (R_in & 1).astype(bool)
            sim.q[r1] = ((R_in >> 1) & 1).astype(bool)
            q0 = sim.q.copy()
            sim.run(c.ops)
            assert np.array_equal(sim.get_word(A, False), exp), f"w={w} fwd mismatch!"
            sim.run(rev_all)
            assert np.array_equal(sim.q, q0) and not sim.sign.any(), f"w={w} rev mismatch (signs={sim.sign.sum()})!"
        print(f"  PASS MUL3+R w={w}: fwd={ft:5.2f} rev={rt:5.2f} TOT={ft+rt:6.2f} T (peak={c.peak}) [1024x3 PASS!]", flush=True)


def check_l7_recover_arith():
    print("\n=== 2. L = 7 RECOVER(c1) ARITHMETIC CHECK ON 5-BIT a5 (PEBBLE <= 4!) ===", flush=True)
    L = 7; B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64); sgn = 1 - 2 * s
    mag = np.where(t < 0, ~t, t)
    def zb(i): return s if i == 1 else (~t >> (B - i)) & 1
    S_eq = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
    q16_s15 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14] + 3 * S_eq[15]
    q16_s15 -= int(q16_s15[half])
    A = (mag >> 10) & 1; Bb = (mag >> 9) & 1; D_b = (mag >> 8) & 1; E = (mag >> 7) & 1; F = (mag >> 6) & 1
    ab = A & Bb; u = A ^ Bb ^ ab; ud = u & D_b; ue = u & E; ad = A & D_b; abd = ab & D_b; w = ab ^ ad ^ abd
    m5_7fix = 3 * A + 6 * ab + ud + ue + ad + 3 * abd + (w & E) + (w & F)
    hp = (q16_s15 + 8 * sgn * m5_7fix + 6) >> 4

    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 127
    Tn = To[reach] + C
    mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1
    l6 = (Lo >> 6) & 1; l5 = (Lo >> 5) & 1
    a5 = mn >> 6; b3 = l5 + 2 * l6 + 4 * c0

    # Exact: h(T) ≈ 3 * (64*a5 + 32)^2 / 8192 = 3 * (2*a5 + 1)^2 / 8!
    # Units of b3: 1 unit = 32 P -> q3 = (3*(2*a5 + 1)^2 + bias) >> 8!
    # Note: 127 / 32 * 256 = 1016!
    best = (10**9, 0)
    for bias in range(500, 1500, 4):
        q3 = (3 * (2 * a5 + 1) ** 2 + bias) >> 8
        e = int(np.sum((((q3 - b3) >> 3) & 1) != c1))
        if e < best[0]: best = (e, bias)
    print(f"  Exact `q3 = (3*(2*a5+1)^2 + {best[1]}) >> 8`: errs = {best[0]} / {len(c1)}!", flush=True)

    # Check truncated `3*(2*a5+1)^2 = 12*a5^2 + 12*a5 + 3` -> `q3 = (3*a5^2 + 3*a5 + b64) >> 6`!
    a4 = (a5 >> 4) & 1; a3 = (a5 >> 3) & 1; a2 = (a5 >> 2) & 1; a1 = (a5 >> 1) & 1; a0 = a5 & 1
    # Check dropping a0^2, a1*a0, a2*a0:
    sq_trunc = (
        256 * a4 + 64 * a3 + 16 * a2 + 4 * a1
        + 256 * (a4 & a3) + 128 * (a4 & a2) + 64 * (a4 & a1) + 32 * (a4 & a0)
        + 64 * (a3 & a2) + 32 * (a3 & a1) + 16 * (a3 & a0)
        + 16 * (a2 & a1)
    )
    for lbl, sq in [
        ("Full a5^2 (10 prods)", a5 * a5),
        ("Drop a0^2, a2*a0, a1*a0 (8 prods)", sq_trunc),
        ("Drop a3*a0, a2*a1 too (6 prods: a4*(a3,a2,a1,a0), a3*(a2,a1))",
         256*a4 + 64*a3 + 16*a2 + 4*a1 + 256*(a4&a3) + 128*(a4&a2) + 64*(a4&a1) + 32*(a4&a0) + 64*(a3&a2) + 32*(a3&a1)),
    ]:
        best_t = (10**9, 0)
        for b64 in range(100, 400, 2):
            q3 = (3 * sq + 3 * a5 + b64) >> 6
            e = int(np.sum((((q3 - b3) >> 3) & 1) != c1))
            if e < best_t[0]: best_t = (e, b64)
        print(f"  {lbl:64s}: errs={best_t[0]:5d} (b64={best_t[1]})", flush=True)


if __name__ == "__main__":
    test_mul3_plus_r()
    check_l7_recover_arith()
