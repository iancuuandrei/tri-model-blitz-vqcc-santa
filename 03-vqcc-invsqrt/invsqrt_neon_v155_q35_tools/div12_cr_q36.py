#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Peak-36 Continued-Root DIV1 (17 rows) + DIV2 (18 rows -> P19, live=30)!

Assembles on V155's fast native K.Circ + NW.block:
  1. NORM_q34  (peak 34, 94.5 Tof, F[0..3] exact 4-bit binary k = 0..10)
  2. ROOT      (peak 35, 70.0 Tof, v[0..6] = Q - 128)
  3. CENTRE    (peak 35/36, 18.0 Tof, delta[0..14] on X[0..14])
  4. DIV1_CR   (exact imodel.div1(Q, delta, rows=17), F1=5, 4..9 free wires, HMR+2b-replay on b0/b1 -> live=29!)
  5. DIV2_CR   (exact imodel.div2(Q, D_div2, rows=18), F2=1, 4..7 free wires, HMR+1b-replay on bot -> live=30, P19[0..18]!)

Usage:
  python div12_cr_q36.py
"""
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TOOLS) not in sys.path:
    sys.path.append(str(TOOLS))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import invsqrt_fc_g8 as F8
import invsqrt_fw_fcpol as FCP
import invsqrt_fc2_patch_norm as PN
from test_main_end_m6_q36 import st_norm_q34


def _reclaim(c, w):
    assert w in c.free, f"wire {w} not in c.free={c.free}"
    c.free.remove(w)
    c.live += 1
    c.peak = max(c.peak, c.live)
    if c.tags:
        nm = c.tags[-1][1]
        c.stage_peaks[nm] = max(c.stage_peaks.get(nm, 0), c.live)
    return w


# BitSpec helpers on K.Circ: spec is None (0) | A.ONE (1) | int (wire w) | ("inv", w)
def _xor_spec(c, sp, dst):
    if sp is None:
        return
    if sp == A.ONE:
        c.x(dst)
    elif isinstance(sp, int):
        c.cx(sp, dst)
    else:
        assert sp[0] == "inv"
        c.cx(sp[1], dst); c.x(dst)


def _mux_cin_compute(c, sel_eq_a, sel_eq_b, d_eq, d_neq, dst):
    """dst ^= (d_eq if sel_eq_a == sel_eq_b else d_neq) in <= 1 CCX (sel_eq_b=None means sel_eq_a == 1!)."""
    if d_eq == d_neq:
        _xor_spec(c, d_eq, dst)
        return
    def _unp(sp):
        if sp is None: return None, 0
        if sp == A.ONE: return None, 1
        if isinstance(sp, int): return sp, 0
        return sp[1], 1
    q1, c1 = _unp(d_eq)
    q2, c2 = _unp(d_neq)
    xc = c1 ^ c2
    if q1 == q2:
        # d_eq ^ d_neq == xc (constant!)
        _xor_spec(c, d_neq, dst)
        if xc:
            if sel_eq_b is None:
                c.cx(sel_eq_a, dst)
            else:
                c.x(dst); c.cx(sel_eq_a, dst); c.cx(sel_eq_b, dst)
        return
    # Compute eq_bit on sel_eq_a
    if sel_eq_b is not None:
        c.cx(sel_eq_b, sel_eq_a); c.x(sel_eq_a)
    if q1 is not None and q2 is not None:
        c.cx(q1, q2)
        if xc: c.x(q2)
        c.ccx(sel_eq_a, q2, dst)
        if xc: c.x(q2)
        c.cx(q1, q2)
    else:
        qb = q1 if q1 is not None else q2
        if xc: c.x(qb)
        c.ccx(sel_eq_a, qb, dst)
        if xc: c.x(qb)
    if sel_eq_b is not None:
        c.x(sel_eq_a); c.cx(sel_eq_b, sel_eq_a)
    _xor_spec(c, d_neq, dst)


def _mux_cin_erase_hmr(c, sel_eq_a, sel_eq_b, d_eq, d_neq, dst):
    """0-Toffoli HMR + CZ erasure of dst computed by _mux_cin_compute! (Wrapped in BBEG/BEND for mirror_blocks!)"""
    if d_eq == d_neq:
        _xor_spec(c, d_eq, dst)
        c.free_([dst])
        return
    def _unp(sp):
        if sp is None: return None, 0
        if sp == A.ONE: return None, 1
        if isinstance(sp, int): return sp, 0
        return sp[1], 1
    q1, c1 = _unp(d_eq)
    q2, c2 = _unp(d_neq)
    xc = c1 ^ c2
    if q1 == q2:
        _mux_cin_compute(c, sel_eq_a, sel_eq_b, d_eq, d_neq, dst)
        c.free_([dst])
        return
    # BBEG/BEND: fwd erases dst by HMR+CZ (0 Tof!), undo recomputes dst cleanly via _mux_cin_compute (<=1 Tof)!
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    _xor_spec(c, d_neq, dst)
    m = c.hmr(dst)
    c.free_([dst])
    if sel_eq_b is not None:
        c.cx(sel_eq_b, sel_eq_a); c.x(sel_eq_a)
    if q1 is not None and q2 is not None:
        c.cx(q1, q2)
        if xc: c.x(q2)
        c.cz(sel_eq_a, q2, m)
        if xc: c.x(q2)
        c.cx(q1, q2)
    else:
        qb = q1 if q1 is not None else q2
        if xc: c.x(qb)
        c.cz(sel_eq_a, qb, m)
        if xc: c.x(qb)
    if sel_eq_b is not None:
        c.x(sel_eq_a); c.cx(sel_eq_b, sel_eq_a)
    c.ops.append(("BEND", bid))

    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    _reclaim(c, dst)
    _mux_cin_compute(c, sel_eq_a, sel_eq_b, d_eq, d_neq, dst)
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free


def _fadd_specs(c, ctl, src_specs, tgt, cin_spec=None):
    """Exact framed add `tgt += src_specs + cin_spec` under `ctl` (`U -= (1-2*ctl)*(T+cin)`),
    handling ('inv', w) specs cleanly by toggling X around A.fadd!"""
    invs = []
    seen_inv = set()
    src = []
    for sp in src_specs:
        if isinstance(sp, tuple) and sp[0] == "inv":
            w = sp[1]
            assert w not in tgt, f"inv wire {w} overlaps tgt {tgt}"
            if w not in seen_inv:
                invs.append(w); seen_inv.add(w)
            src.append(w)
        else:
            src.append(sp)
    cin = cin_spec
    if isinstance(cin_spec, tuple) and cin_spec[0] == "inv":
        w = cin_spec[1]
        assert w not in tgt
        if w not in seen_inv:
            invs.append(w); seen_inv.add(w)
        cin = w
    # Check no wire appears both inverted and non-inverted in src/cin!
    non_inv = {x for x in src_specs if isinstance(x, int)} | ({cin_spec} if isinstance(cin_spec, int) else set())
    both = seen_inv & non_inv
    assert not both, f"Wire(s) {both} appear both plain and inverted!"
    A.frame(c, ctl, tgt)
    for w in invs:
        c.x(w)
    A.add(c, src, tgt, cin=cin)
    for w in reversed(invs):
        c.x(w)
    A.frame(c, ctl, tgt)


def _add_2bit_mod4(c, a0, a1, cin_sp, b0, b1):
    """In-place 2-bit add (b0, b1) += (a0, a1) + cin_sp (mod 4) inside a frame (0 clean ancillas, <=1 CCX!)."""
    # b1 ^= a1 ^ MAJ(a0, b0, cin_sp); b0 ^= a0 ^ cin_sp!
    # Normalize any ('inv', w) by toggling X around!
    invs = []
    def _norm(sp):
        if isinstance(sp, tuple) and sp[0] == "inv":
            w = sp[1]
            if w not in invs: invs.append(w)
            return w
        return sp
    # Check no conflict between a0 and cin_sp!
    na0 = _norm(a0); ncin = _norm(cin_sp)
    assert not (isinstance(a0, int) and isinstance(cin_sp, tuple) and a0 == cin_sp[1])
    assert not (isinstance(cin_sp, int) and isinstance(a0, tuple) and cin_sp == a0[1])
    for w in invs: c.x(w)
    # Toggle MAJ(na0, b0, ncin) into b1 (0 ancillas!)
    if not isinstance(na0, int) and not isinstance(ncin, int):
        v0 = 1 if na0 == A.ONE else 0
        vc = 1 if ncin == A.ONE else 0
        if v0 == vc:
            if v0: c.x(b1)
        else:
            c.cx(b0, b1)
    elif not isinstance(na0, int):
        c.ccx(b0, ncin, b1)
        if na0 == A.ONE:
            c.cx(b0, b1); c.cx(ncin, b1)
    elif not isinstance(ncin, int):
        c.ccx(na0, b0, b1)
        if ncin == A.ONE:
            c.cx(na0, b1); c.cx(b0, b1)
    else:
        c.cx(ncin, na0); c.cx(ncin, b0)
        c.ccx(na0, b0, b1)
        c.cx(ncin, b1)
        c.cx(ncin, b0); c.cx(ncin, na0)
    # b0 ^= na0 ^ ncin
    if isinstance(na0, int): c.cx(na0, b0)
    elif na0 == A.ONE: c.x(b0)
    if isinstance(ncin, int): c.cx(ncin, b0)
    elif ncin == A.ONE: c.x(b0)
    for w in reversed(invs): c.x(w)
    _xor_spec(c, a1, b1)


def st_div1_cr_q36(c, delta, v):
    """Exact imodel.div1(Q, delta, rows=17) at peak <= 36 (exits live=29, D_div2[0..17] on 18 wires!)."""
    assert len(delta) == 15 and len(v) == 7
    U = {pos: delta[pos] for pos in range(15)}  # pos 0..14

    def s_w(k):
        return U[15 - k]

    def digit(pos, j):
        if pos == 13 - j:
            return A.ONE
        i_q = pos - 6 + j
        if 0 <= i_q <= 6:
            return v[i_q]
        i_b = 6 - j - pos
        if 1 <= i_b <= j:
            return ("inv", s_w(i_b))
        return None

    low_map = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    for j in range(1, 18):
        # Allocate fractional wires lazily with exact ext values!
        if j == 5:
            w_m1, w_m2 = c.alloc(2)
            U[-1], U[-2] = w_m1, w_m2
            c.cx(s_w(4), w_m1); c.cx(s_w(3), w_m1); c.x(w_m1)
            c.x(w_m2)
        elif j == 6:
            w_m3 = c.alloc(1)[0]
            U[-3] = w_m3
            c.cx(s_w(5), w_m3); c.cx(s_w(4), w_m3); c.x(w_m3)
        elif j == 7:
            w_m4, w_m5 = c.alloc(2)
            U[-4], U[-5] = w_m4, w_m5
            c.cx(s_w(6), w_m4); c.cx(s_w(4), w_m4)
            c.cx(s_w(6), w_m5); c.cx(s_w(5), w_m5)

        p = low_map.get(j, -5)
        tgt = [U[pos] for pos in range(p, 15 - j)]
        sj = s_w(j)

        if j <= 2:
            # j=1: pos 2 = ONE, pos 3 = sj, pos 4 = ~sj; j=2: pos 0 = ONE, pos 1 = sj, pos 2 = ~sj
            ts = c.alloc(1)[0]
            c.cx(sj, ts); c.x(ts)  # ts = ~sj (avoids sj appearing both plain and inv!)
            src = []
            for pos in range(p, 14 - j):
                if pos == 2 * (2 - j):
                    src.append(A.ONE)
                elif pos == 2 * (2 - j) + 1:
                    src.append(sj)
                elif pos == 6 - 2 * j:
                    src.append(ts)
                else:
                    src.append(digit(pos, j))
            src.append(None)  # top target s[j+1]
            _fadd_specs(c, sj, src, tgt, cin_spec=None)
            c.x(ts); c.cx(sj, ts); c.free_([ts])
        elif j <= 5:
            src = [digit(pos, j) for pos in range(p, 14 - j)] + [None]
            _fadd_specs(c, sj, src, tgt, cin_spec=digit(p - 1, j))
        elif j == 6:
            src = [digit(pos, j) for pos in range(p, 14 - j)] + [None]
            _fadd_specs(c, sj, src, tgt, cin_spec=sj)
        elif j <= 16:
            src = [digit(pos, j) for pos in range(p, 14 - j)] + [None]
            d_eq, d_neq = digit(-7, j), digit(-6, j)
            if d_eq == d_neq:
                _fadd_specs(c, sj, src, tgt, cin_spec=d_eq)
            else:
                ct = c.alloc(1)[0]
                _mux_cin_compute(c, sj, s_w(6), d_eq, d_neq, ct)
                _fadd_specs(c, sj, src, tgt, cin_spec=ct)
                _mux_cin_erase_hmr(c, sj, s_w(6), d_eq, d_neq, ct)
        else:
            assert j == 17
            src = [digit(pos, j) for pos in range(p, 14 - j)] + [None]
            _fadd_specs(c, sj, src, tgt, cin_spec=digit(-6, j))

    # HMR-erase bottom 2 remainder wires b0 = U[-5], b1 = U[-4] (replayed mod 4 on undo!)
    b0, b1 = U[-5], U[-4]
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    m_b0 = c.hmr(b0)
    m_b1 = c.hmr(b1)
    c.free_([b0, b1])
    c.ops.append(("BEND", bid))

    # Explicit undo of bottom-2 erase: reclaim b0, b1, replay rows j=7..17 mod 4, repay Z(b0, m_b0), Z(b1, m_b1)!
    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    _reclaim(c, b0); _reclaim(c, b1)
    # Initial ext at j=7: b0 = s6^s5, b1 = s6^s4
    c.cx(s_w(6), b0); c.cx(s_w(5), b0)
    c.cx(s_w(6), b1); c.cx(s_w(4), b1)
    for j in range(7, 18):
        sj = s_w(j)
        a0, a1 = digit(-5, j), digit(-4, j)
        if j <= 16:
            d_eq, d_neq = digit(-7, j), digit(-6, j)
            if d_eq == d_neq:
                cin_sp = d_eq; ct = None
            else:
                ct = c.alloc(1)[0]
                _mux_cin_compute(c, sj, s_w(6), d_eq, d_neq, ct)
                cin_sp = ct
        else:
            cin_sp = digit(-6, j); ct = None
        c.x(b0); c.cx(sj, b0); c.x(b1); c.cx(sj, b1)
        _add_2bit_mod4(c, a0, a1, cin_sp, b0, b1)
        c.cx(sj, b1); c.x(b1); c.cx(sj, b0); c.x(b0)
        if ct is not None:
            _mux_cin_compute(c, sj, s_w(6), d_eq, d_neq, ct)  # unitary uncompute inside undo block!
            c.free_([ct])
    c.z(b0, m_b0); c.z(b1, m_b1)
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    # Turn s[1..18] into D_div2[0..17] = [s18, s17, ..., s2, 1-s1]
    c.x(U[14])
    D_div2 = [U[-3], U[-2], U[-1]] + list(delta[0:15])
    return D_div2


def st_div2_cr_q36(c, D_div2, v):
    """Exact imodel.div2(Q, D_div2, rows=18) at peak <= 36 (exits live=30, P19[0..18] on 19 wires!)."""
    assert len(D_div2) == 18 and len(v) == 7
    z1_w = c.alloc(1)[0]
    c.cx(D_div2[17], z1_w)  # copy z[1] before j=1 overwrites D_div2[17] with z[2]!

    V = {pos: D_div2[pos] for pos in range(18)}  # pos 0..17

    def z_w(k):
        return z1_w if k == 1 else V[19 - k]

    def digit(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8:
            return A.ONE
        if 1 <= i <= 7:
            return v[i - 1]
        return None

    for j in range(1, 19):
        if j == 12:
            bot_w = c.alloc(1)[0]
            V[-1] = bot_w
            c.cx(z_w(11), bot_w); c.cx(v[0], bot_w)
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        hi = 17 if j == 1 else (18 - j)  # z[j+1] lands on V[hi]!
        tgt = [V[pos] for pos in range(p, hi + 1)]
        zj = z_w(j)
        src = [digit(pos, j) for pos in range(p, hi)] + [None]
        if j <= 9:
            _fadd_specs(c, zj, src, tgt, cin_spec=None)
        elif j == 10:
            _fadd_specs(c, zj, src, tgt, cin_spec=zj)
        elif j == 11:
            _fadd_specs(c, zj, src, tgt, cin_spec=digit(-1, j))
        else:
            d1, d0 = digit(p - 1, j), digit(p - 2, j)
            if d1 == d0:
                _fadd_specs(c, zj, src, tgt, cin_spec=d1)
            else:
                ct = c.alloc(1)[0]
                _mux_cin_compute(c, zj, None, d1, d0, ct)
                _fadd_specs(c, zj, src, tgt, cin_spec=ct)
                _mux_cin_erase_hmr(c, zj, None, d1, d0, ct)

    # HMR-erase bottom 1 remainder wire bot_w = V[-1] (pure mod-2 XOR replay on undo!)
    bot_w = V[-1]
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    m_bot = c.hmr(bot_w)
    c.free_([bot_w])
    c.ops.append(("BEND", bid))

    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    _reclaim(c, bot_w)
    c.cx(z_w(11), bot_w); c.cx(v[0], bot_w)
    for j in range(12, 19):
        _xor_spec(c, digit(-1, j), bot_w)
        _mux_cin_compute(c, z_w(j), None, digit(-2, j), digit(-3, j), bot_w)
    c.z(bot_w, m_bot)
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    # Flip z[2..19] -> P19[0..18] = [1-z19, ..., 1-z2, z1]!
    for pos in range(18):
        c.x(D_div2[pos])
    P19 = list(D_div2) + [z1_w]
    return P19


def build_to_p19(cap=36):
    FCP.apply()
    PN._OPT.update(cu=False, debt=True, code8=True, p1free=True, odd10=True, n25=False)
    F8.G.st_norm = st_norm_q34
    cfg = dict(F8.CFG, m=7, F1=5, cap=cap, narrow=1, opt=1, nocorr=1, fc2=[])
    c, regs = F8.build(cfg, ["root", "centre"])
    c.cap = cap
    delta = list(regs["X"][:15])
    v = list(regs["v"])
    F = list(regs["F"])
    c.tag("DIV1")
    D_div2 = st_div1_cr_q36(c, delta, v)
    c.tag("DIV2")
    P19 = st_div2_cr_q36(c, D_div2, v)
    return c, regs["X"], v, F, P19


if __name__ == "__main__":
    sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
    import imodel

    for cap in (36, 35):
        t0 = time.time()
        c, X, v, F, P19 = build_to_p19(cap=cap)
        fwd_ops = list(c.ops)
        mir_ops = K.Circ.mirror_blocks(fwd_ops, c.blocks)
        ft = c.toffolis(fwd_ops)
        ut = c.toffolis_exp(mir_ops)
        print(f"div12_cr_q36 (cap={cap}) built in {time.time()-t0:.2f}s: peak={c.peak} next={c.next} live={c.live} "
              f"stages={c.stage_peaks} fwd={ft:.1f} undo={ut:.1f} tot={ft+ut:.1f}", flush=True)
        print(f"  stage_counts={c.stage_counts()}", flush=True)
        assert c.peak <= cap and c.next <= cap and c.live == 30

        # Verify bit-exact P19 vs imodel.div1 + imodel.div2 + full undo across 2 seeds!
        x = np.unique(np.concatenate([
            np.arange(1, 256, dtype=np.int64),
            F8.sample_x(512),
            np.arange(F8.MAX_X - 64, F8.MAX_X + 1, dtype=np.int64),
        ]))
        _, k_ref, Q_ref, _, delta_ref = F8.ref_chain(x, 7)
        s1_ref, _ = imodel.div1(Q_ref, delta_ref, rows=17)
        D_ref = (1 - s1_ref[1]) << 17
        for j in range(2, 18): D_ref = D_ref + (s1_ref[j] << (18 - j))
        D_ref = imodel._wrap(D_ref + s1_ref[18], 18)
        z2_ref, _ = imodel.div2(Q_ref, D_ref, rows=18)
        _, P19_ref = imodel.quotient(z2_ref)

        for seed in (7, 42):
            sim = K.Sim(len(x), c.next + 2, seed=seed)
            sim.set_word(X, x)
            sim.run(fwd_ops)
            P19_got = sim.get_word(P19, signed=True)
            bad_p = int((P19_got != P19_ref).sum())
            sim.run(mir_ops)
            ok_x = np.array_equal(sim.get_word(X), x)
            others = [w for w in range(c.next) if w not in X]
            ok_a = not sim.q[others].any()
            ok_s = not sim.sign.any()
            print(f"  seed={seed}: P19_bad={bad_p}/{len(x)} ok_x={ok_x} ok_a={ok_a} ok_s={ok_s}", flush=True)
            assert bad_p == 0 and ok_x and ok_a and ok_s
    print("ALL DIV1+DIV2 CONTINUED-ROOT TESTS PASSED AT BOTH Q=36 AND Q=35!!", flush=True)
