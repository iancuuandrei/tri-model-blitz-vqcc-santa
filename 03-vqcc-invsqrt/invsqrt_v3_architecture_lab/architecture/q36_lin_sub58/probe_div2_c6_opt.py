# SPDX-License-Identifier: Apache-2.0
"""Quick K.Sim-verified gate-level probe of:
  1. DIV2_mux17@C6 optimization: keep [16,15,14,13] + unkeep j=17 vs keep [17,16,15,14] + unkeep j=13!
  2. DIV3_cov_mtop (C_rem BEFORE DIV3 -> 7 free wires for bitgen, ZERO W4+Q, ZERO mod3!) for L=6 (w=8) & L=5 (w=7)!
  3. Exact L=5 (w=7) m_top Mod-3x Sandwich core cost!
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

from core import Tape, ONE, NW, K, plus, row
from mul3_opt import maj_andc, maj_ande, emit_add_mtop, emit_mul3_mtop


def div2_mux17_c6_opt(c, D, v):
    """Test DIV2_mux17 at C_entry=6 keeping w_13..w_16 (4 wires) and unkeeping j=17 (3-bit window!)."""
    c.tag("DIV2_OPT")
    u = dict(enumerate(D))
    div = [ONE] + list(v) + [ONE]
    for j in range(1, 12):
        t = 9 - j
        lo = t if j <= 9 else 0
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        cin = None if j <= 9 else (s if j == 10 else v[0])
        row(c, s, div[lo - t :], win, cin)

    u8 = u[8]
    u[-1] = c.alloc()[0]
    c.xor(u[-1], u8, v[0])
    # j = 12 unbundled (L=7, C=5)
    for j_pre in [12]:
        t = 9 - j_pre
        s = u[19 - j_pre]
        win = [u[i] for i in range(-1, 19 - j_pre)]
        a, b = div[-3 - t : -1 - t]
        sub = div[-1 - t :]
        for w in win: c.xor(w, ONE, s)
        c.xor(s, a)
        plus(c, [a] + sub, [b] + win, s)
        c.xor(s, a); c.cx(s, b)
        for w in win: c.xor(w, ONE, s)

    # Bundle j = 13, 14, 15, 16, 17, 18 + erase(u[-1])!
    # Keep ALL FIVE w_13, w_14, w_15, w_16, w_17 on the 5 free wires!
    # Undo j=17 with 0 free wires via 1-step in-place Cuccaro MAJ/UMA on v[5] (+1.00 T on j=17, saves -3.50 T on j=13!!).
    keep_js = [17, 16, 15, 14, 13]
    bundle_start = len(c.ops)
    debts2 = {}
    for j in (13, 14, 15, 16, 17):
        t = 9 - j
        s = u[19 - j]
        win = [u[i] for i in range(-1, 19 - j)]
        a, b = div[-3 - t : -1 - t]
        sub = div[-1 - t :]
        for w in win: c.xor(w, ONE, s)
        c.xor(s, a)
        debts2[j] = NW.fwd(c, [a] + sub, [b] + win, s)
        c.xor(s, a); c.cx(s, b)
        for w in win: c.xor(w, ONE, s)

    s18 = u[1]; x18, y18 = u[-1], u[0]; b18 = div[7]
    def do_j18():
        c.xor(x18, ONE, s18)
        c.xor(y18, x18, b18)
        c.ccx(x18, b18, y18)
        c.xor(x18, ONE, s18)

    do_j18()
    b_um1 = c.hmr(u[-1])
    c.free_([u[-1]])

    def restore_opt():
        c.reclaim([u[-1]])
        c.xor(u[-1], u8, v[0])
        kept = {}
        for j in range(12, 18):
            pos = j - 10
            a, b = div[pos - 2], div[pos - 1]
            sj = u[19 - j]
            if j in keep_js:
                c.xor(b, a); wj = c.and_compute(sj, b); c.xor(b, a); c.xor(wj, a)
                c.xor(u[-1], wj, div[pos]); kept[j] = wj
            else:
                c.xor(u[-1], a, div[pos]); c.xor(b, a); c.ccx(sj, b, u[-1]); c.xor(b, a)
        c.z(u[-1], b_um1)
        do_j18()
        # Undo j = 17 WITH 0 FREE WIRES via 1-step in-place Cuccaro MAJ/UMA on sub[0]=v[6]!
        # j=17: win=[u[-1], u[0], u[1]], sub=[v[6], ONE, None], cin=w17 (kept[17]), debts=debts2[17]
        j = 17; t = 9 - j; s = u[19 - j]
        win = [u[i] for i in range(-1, 19 - j)]  # [u[-1], u[0], u[1]]
        a, b = div[-3 - t : -1 - t]; sub = div[-1 - t :]  # [v[6], ONE]
        w17 = kept[17]; d17 = debts2[17]
        for w in win: c.xor(w, ONE, s)
        c.flip(win)
        if 1 in d17: c.z(w17, d17[1])
        # Cuccaro MAJ(sub[0]=v[6], win[0]=u[-1], w17) -> sub[0] becomes c2 = MAJ(v6, u[-1], w17)!
        x0, y0, z0 = sub[0], win[0], w17
        c.cx(x0, y0); c.cx(x0, z0); c.ccx(z0, y0, x0)
        if 2 in d17: c.z(x0, d17[2])
        # Bit 1 (win[1]=u[0], src=ONE, cin=x0): carry into win[2]=u[1] (src=None) is MAJ(1, u[0], x0) = u[0] | x0 = 1 ^ (~u[0] & ~x0)!
        c.x(x0); c.x(win[1]); c.ccx(x0, win[1], win[2]); c.x(win[2]); c.x(win[1]); c.x(x0)
        c.x(win[1]); c.cx(x0, win[1])  # win[1] ^= 1 ^ c2!
        # Cuccaro UMA(x0, y0, z0) -> restores x0=v[6] and updates y0=win[0]!
        c.ccx(z0, y0, x0); c.cx(x0, z0); c.cx(z0, y0)
        c.flip(win)
        for w in win: c.xor(w, ONE, s)
        c.xor(w17, a); c.xor(b, a); c.and_erase(s, b, w17); c.xor(b, a)  # frees 1st wire!
        # Undo j = 16, 15, 14, 13 consuming kept[j]!
        for j in (16, 15, 14, 13):
            t = 9 - j; s = u[19 - j]
            win = [u[i] for i in range(-1, 19 - j)]
            a, b = div[-3 - t : -1 - t]; sub = div[-1 - t :]
            wj = kept[j]; dj = debts2[j]
            for w in win: c.xor(w, ONE, s)
            c.flip(win)
            if 1 in dj: c.z(wj, dj[1])
            if j == 16 and len(c.free) == 1:
                # 1-free-wire hybrid for j=16 (4-bit win, sub=[v5, v6, ONE, None], cin=w16):
                # c1 on free wire (1 T), c2 via Cuccaro MAJ on v6 (1 T), top CCX (1 T), UMA (1 T), and_erase c1 (0 T) = 4.00 T!
                c1 = maj_andc(c, sub[0], win[0], wj)
                if 2 in dj: c.z(c1, dj[2])
                x1, y1, z1 = sub[1], win[1], c1
                c.cx(x1, y1); c.cx(x1, z1); c.ccx(z1, y1, x1)  # x1 = c2!
                if 3 in dj: c.z(x1, dj[3])
                # Bit 2: src=ONE, win[2], cin=x1 -> carry into win[3] (src=None) is win[2] | x1!
                c.x(x1); c.x(win[2]); c.ccx(x1, win[2], win[3]); c.x(win[3]); c.x(win[2]); c.x(x1)
                c.x(win[2]); c.cx(x1, win[2])
                c.ccx(z1, y1, x1); c.cx(x1, z1); c.cx(z1, y1)  # UMA restores x1=v6, updates win[1]!
                maj_ande(c, sub[0], win[0], wj, c1)
                c.cx(sub[0], win[0]); c.cx(wj, win[0])
            else:
                NW.game_add(c, sub, win, wj, {k - 1: m for k, m in dj.items() if k > 1}, len(c.free))
            c.flip(win)
            for w in win: c.xor(w, ONE, s)
            c.xor(wj, a); c.xor(b, a); c.and_erase(s, b, wj); c.xor(b, a)

    c.install(bundle_start, restore_opt)
    c.flip(D[:-1])
    return list(D)


def emit_div3_cov_mtop(c, A_lo, m_top):
    """Exact DIV3_mtop when A = A_lo + [pad1] where A_lo has len w-1 (A[0..w-2] arbitrary, A[w-1] == 0)!
    Works for w = 7 (L=5, len(A_lo)=6) AND w = 8 (L=6, len(A_lo)=7)!
    Entry: len(c.free) >= 6 (pad0 already allocated by C_rem!).
    Allocates pad1 -> A = A_lo + [pad1] (len w, len(c.free) >= 5).
    In reverse: A[-1] already HMR'd into m_top and freed (len(c.free) >= 6)!
    """
    pos = len(c.ops)
    pad1 = c.alloc(1)[0]
    A = list(A_lo) + [pad1]
    w = len(A)
    c.cx(A[0], A[1])
    c_cur = c.and_compute(A[1], A[0])  # c2
    ms = {}
    for i in range(2, w - 1):
        c.xor(A[i], A[i - 1], c_cur)
        c_nxt = maj_andc(c, A[i], A[i - 1], c_cur)
        ms[i] = c.hmr(c_cur)
        c.free_([c_cur])
        c_cur = c_nxt
    # Now c_cur holds c_{w-1}, A[w-1] == 0 -> A[w-1] = A[w-2] ^ c_{w-1}!
    c.xor(A[w - 1], A[w - 2], c_cur)
    ms[w - 1] = c.hmr(c_cur)
    c.free_([c_cur])

    def undo():
        # Entry: A[w-1] ALREADY freed, phase (-1)^(m_top * (A_out[w-2] ^ c_{w-1})) pending!
        # Wait: A[0..w-2] currently holds Y[0..w-2] = (3^-1 * X)[0..w-2]!
        # Recompute c_2..c_{w-2} on free wires (need w - 3 wires: 4 wires for w=7, 5 wires for w=8 -> fits in 6 free wires!)
        cs = {}
        cs[2] = c.and_compute(A[1], A[0]); c.z(cs[2], ms[2])
        for i in range(2, w - 2):
            cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i]); c.z(cs[i + 1], ms[i + 1])
        # Pay ms[w-1] AND m_top on c_{w-1} = MAJ(A[w-2], A[w-3], cs[w-2]), plus Z(A[w-2], m_top)!
        c.z(A[w - 2], m_top)
        for bit in (ms[w - 1], m_top):
            c.z(cs[w - 2], bit)
            c.cx(cs[w - 2], A[w - 2]); c.cx(cs[w - 2], A[w - 3])
            c.cz(A[w - 2], A[w - 3], bit)
            c.cx(cs[w - 2], A[w - 3]); c.cx(cs[w - 2], A[w - 2])
        # Restore X[w-2] = Y[w-2] ^ Y[w-3] ^ c_{w-2} and uncompute cs down to c2 in 0 T!
        c.xor(A[w - 2], A[w - 3], cs[w - 2])
        for i in range(w - 3, 1, -1):
            maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
            c.xor(A[i], A[i - 1], cs[i])
        c.and_erase(A[1], A[0], cs[2])
        c.cx(A[0], A[1])

    c.install(pos, undo, spares=c.free + [pad1])
    return A


def emit_mul3_mtop_w7(c, A, m_top, do_hmr_top=False):
    """Exact w = 7 MUL3_mtop (5.00 fwd + 5.00 rev = 10.00 T!!)."""
    n = len(A)
    assert n == 7 and len(c.free) >= 5
    top = A[-1]
    pos = len(c.ops)
    prev = c.alloc()[0]
    c.cx(A[1], prev)
    c_cur = c.and_compute(A[1], A[0])  # c2
    c.cx(A[0], A[1])
    ms = {}
    for i in range(2, n - 1):
        c_nxt = maj_andc(c, A[i], prev, c_cur)
        c.xor(prev, A[i], c_cur)
        c.swap(prev, A[i])
        ms[i] = c.hmr(c_cur)
        c.free_([c_cur])
        c_cur = c_nxt
    c.xor(A[n - 1], prev, c_cur)
    ms[n - 1] = c.hmr(c_cur)
    m_prev = c.hmr(prev)
    c.free_([c_cur, prev])

    def undo():
        if do_hmr_top:
            c.ops.append(("HMR", top, m_top))
            c.free_([top])
        c.cx(A[0], A[1])
        c2 = c.and_compute(A[1], A[0]); c.z(c2, ms[2])
        c.xor(A[2], A[1], c2)
        cs = {2: c2}
        for i in range(2, 6):
            if i > 2:
                c.xor(A[i], A[i - 1], cs[i])
            if i == 5:
                c.z(A[5], m_prev)
                c.z(A[5], m_top)
            cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i])
            c.z(cs[i + 1], ms[i + 1])
        c.z(cs[6], m_top)
        for i in range(5, 1, -1):
            maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
        c.and_erase(A[1], A[0], c2)

    c.install(pos, undo, spares=(c.free[:] if do_hmr_top else c.free + [top]))


def main():
    # [1] Test DIV2_mux17@C6 opt vs original!
    from screen_front import norm_root_m7_full, div2_m7_from_D19
    from screen_sandwich_3m import div1_f5_dm1
    from div2_opt import div2_from_D19

    rng = np.random.default_rng(99)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(1, 3133453, 1000, dtype=np.int64)])
    k, q, dl = norm_root_m7_full(xs)
    D_in = div1_f5_dm1(q, dl, "1ms")
    _, P_ref, _ = div2_m7_from_D19(q, D_in, F2=1, mux_upto=17)
    v_val = q - 128

    for name, fn in [
        ("orig_mux17@C6", lambda c, Dw, vw: div2_from_D19(c, Dw, vw, mode="mux17")),
        ("opt_mux17@C6 ", div2_mux17_c6_opt),
    ]:
        c = Tape(36)
        c.reclaim(range(22, 30))  # 30 live -> 6 free!
        Dw = list(range(19)); vw = list(range(19, 26))
        Pw = fn(c, Dw, vw)
        assert len(c.free) == 6 and c.peak <= 36
        s = c.summary()[0]
        undo = c.rev(c.ops)
        for sd in (1, 2, 3):
            sim = K.Sim(len(xs), 36, seed=sd)
            sim.set_word(Dw, D_in & ((1 << 19) - 1)); sim.set_word(vw, v_val)
            q0 = sim.q.copy()
            sim.run(c.ops)
            assert np.array_equal(sim.get_word(Pw, True), P_ref), f"{name} fwd mismatch!"
            sim.run(undo)
            assert np.array_equal(sim.q, q0) and not sim.sign.any(), f"{name} rev mismatch!"
        print(f"VERIFIED {name}: peak={c.peak} fwd={s[3]:.2f} rev={s[4]:.2f} TOT={s[3]+s[4]:.2f} T [3 seeds PASS!]", flush=True)

    # [2] Test C_rem-before-DIV3 + DIV3_cov_mtop + 4x SQ + MUL3_mtop for L=6 (w=8) AND L=5 (w=7)!
    for L in (6, 5):
        w = L + 2; mod = 1 << w; inv3 = pow(3, -1, mod)
        c = Tape(36); c.tag(f"PRE_CREM_L{L}")
        L_w = list(range(L)); T_w = list(range(L, 19))
        c.reclaim(range(22, 29))  # 29 live -> 7 free!
        m_top = c.bit()

        # Step 1: C_rem (5-bit unsigned added into [L_w, pad0], pad0 starts 0!)
        i0 = len(c.ops)
        pad0 = c.alloc(1)[0]
        A_lo = L_w + [pad0]  # len w-1 = L+1 (6 for L=5, 7 for L=6)
        # Overflow adder (top bit pad0 starts 0 -> NW.fwd with overflow-free reverse!)
        src_cr = T_w[:5] + [None] * (len(A_lo) - 5)
        pos_cr = len(c.ops)
        d_cr = NW.fwd(c, src_cr, A_lo, T_w[9])
        def undo_cr(A_lo=A_lo, src_cr=src_cr, d_cr=d_cr, ci=T_w[9]):
            top0 = A_lo[-1]
            m0 = c.hmr(top0); c.free_([top0])
            c.flip(A_lo[:-1])
            NW.game_add(c, src_cr, A_lo, ci, d_cr, len(c.free), top_phase=m0)
            c.flip(A_lo[:-1])
            c.reclaim([top0])
        c.install(pos_cr, undo_cr)
        f_cr, r_cr = c.toffolis_exp(c.ops[i0:]), c.toffolis_exp(c.rev(c.ops[i0:]))

        # Step 2: DIV3_cov_mtop
        i1 = len(c.ops)
        A = emit_div3_cov_mtop(c, A_lo, m_top)
        f_d3, r_d3 = c.toffolis_exp(c.ops[i1:]), c.toffolis_exp(c.rev(c.ops[i1:]))

        # Step 3: 4x SQ
        i2 = len(c.ops)
        rows = [(T_w[:3], T_w[10]), (T_w[:5], T_w[10]), (T_w[:min(7, w)], T_w[10]), (T_w[:w], T_w[10])]
        for s_w, ci in rows:
            emit_add_mtop(c, s_w, A, ci, m_top, do_hmr_top=False)
        f_sq, r_sq = c.toffolis_exp(c.ops[i2:]), c.toffolis_exp(c.rev(c.ops[i2:]))

        # Step 4: MUL3_mtop (do_hmr_top=True!)
        i3 = len(c.ops)
        if w == 8:
            emit_mul3_mtop(c, A, m_top, do_hmr_top=True)
        else:
            emit_mul3_mtop_w7(c, A, m_top, do_hmr_top=True)
        f_m3, r_m3 = c.toffolis_exp(c.ops[i3:]), c.toffolis_exp(c.rev(c.ops[i3:]))

        # Verify on K.Sim (1024 random inputs x 3 seeds)!
        N = 1024
        L_in = rng.integers(0, 1 << L, N, dtype=np.int64)
        T_in = rng.integers(0, 1 << (19 - L), N, dtype=np.int64)
        v_cr = np.zeros(N, dtype=np.int64)
        for bi in range(5): v_cr |= ((T_in >> bi) & 1) << bi
        ci_cr = (T_in >> 9) & 1
        # Make sure L_in + v_cr + ci_cr < 2^(L+1) (pad0 captures carry, pad1 == 0!)
        # For L=5 (L_in <= 31), v_cr <= 31, ci_cr <= 1 -> sum <= 63 < 64 = 2^6! Always holds!
        exp = ((L_in + v_cr + ci_cr) * inv3) & (mod - 1)
        for s_w, ci in rows:
            vv = np.zeros(N, dtype=np.int64)
            for bi, ww in enumerate(s_w): vv |= ((T_in >> (ww - L)) & 1) << bi
            exp = (exp + vv + ((T_in >> (ci - L)) & 1)) & (mod - 1)
        exp = (3 * exp) & (mod - 1)
        fwd_ops = list(c.ops); rev_ops = c.rev(fwd_ops)
        for sd in (11, 22, 33):
            sim = K.Sim(N, 36, seed=sd)
            sim.set_word(L_w, L_in); sim.set_word(T_w, T_in)
            q0 = sim.q.copy()
            sim.run(fwd_ops)
            assert np.array_equal(sim.get_word(A, False), exp), f"L={L} fwd mismatch!"
            sim.run(rev_ops)
            assert np.array_equal(sim.q, q0) and not sim.sign.any(), f"L={L} rev mismatch!"
        tot = f_cr + r_cr + f_d3 + r_d3 + f_sq + r_sq + f_m3 + r_m3
        print(
            f"VERIFIED PRE-C_rem SANDWICH L={L} (w={w}, peak={c.peak}):\n"
            f"  C_rem : {f_cr:5.2f} + {r_cr:5.2f} = {f_cr+r_cr:6.2f} T\n"
            f"  DIV3  : {f_d3:5.2f} + {r_d3:5.2f} = {f_d3+r_d3:6.2f} T\n"
            f"  4x SQ : {f_sq:5.2f} + {r_sq:5.2f} = {f_sq+r_sq:6.2f} T\n"
            f"  MUL3  : {f_m3:5.2f} + {r_m3:5.2f} = {f_m3+r_m3:6.2f} T\n"
            f"  TOTAL : {tot:6.2f} T (ZERO W4+Q, ZERO mod3, 7 FREE WIRES FOR BITGEN!) [1024x3 PASS!]",
            flush=True,
        )


if __name__ == "__main__":
    main()
