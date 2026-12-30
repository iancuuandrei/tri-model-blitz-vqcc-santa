"""Composable 3-free-wire END (-5.5 T: 131.5 -> 126.0 T) + 4-free-wire BM inverse (-11.25 T)
executable prototype on isolated fusion36 copy (Q37 controlled wire-budget diagnostic).

Demonstrates and verifies on 25,000 inputs + exact KMX gate/probability audit:
  1. Continuous eq(r) carry from unscale and3(F) across all 4 router lanes r=3,2,1,0 (-5.0 T in router).
  2. Zero-CANDC 3-ancilla restore18 using formulae.q18 directly (-0.5 T in undigits).
  3. C=4 carry workspace in BM_TAIL reverse + BM rows t=0..11 reverse (-11.25 T in MAIN reverse).
  Total measured arithmetic reduction: -16.75 T (END: 131.5 -> 126.0 T; MAIN rev: 229.25 -> 218.0 T).
"""
import os, sys, json, hashlib
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "vendor"))

import numpy as np
import core, bm, scale, router, endpoint, build, audit_cost, binary
from core import Tape, ONE
from lanes import pair
from logic import evaluate
from oracle import config
from front import front_start, div1, div2
from folded import h1
from scale import (
    saturate, specs, project, drop, POST_Q2_STUMP,
    _and_affine_pair, _xor_mask, _and_wire_affine, _z_mask, _cz_affine_pair, _ccz_affine_triple,
)
from router import settle_seven
import formulae


def restore18_3free(c, inputs, target):
    """Exact 6.0-T zero-CANDC restore18 using 3 clean ancillas (vs 6.5 T in 2 ancillas).
    Directly implements formulae.q18 (m0, m1, m2 internal on 3 wires; m3, m4, m5 onto target)
    and uncomputes m2, m1, m0 in reverse order via pure Clifford HMR+CZ (0.0 T uncompute).
    """
    prog = formulae.q18
    x = list(inputs)
    gates = prog["gates"]
    # m0, m1, m2 are gates[0..2]; m3, m4, m5 are gates[3..5]
    anc = c.alloc(3)
    seq = list(x)
    for idx in range(3):
        g = gates[idx]
        w = anc[idx]
        evaluate(c, seq, g["left"], g["right"], lambda u, v, tgt=w: c.ccx(u, v, tgt))
        seq.append(w)
    for idx in range(3, 6):
        g = gates[idx]
        evaluate(c, seq, g["left"], g["right"], lambda u, v: c.ccx(u, v, target))
    for out_idx in prog["outputs"][0]:
        if out_idx < 0:
            c.x(target)
        elif out_idx < len(seq):
            c.cx(seq[out_idx], target)
    # Reverse-order pure Clifford HMR (0.0 T!)
    for idx in (2, 1, 0):
        w = anc[idx]
        g = gates[idx]
        m = c.hmr(w)
        evaluate(c, seq[:len(x) + idx], g["left"], g["right"], lambda u, v, bit=m: c.cz(u, v, bit))
    c.free_(anc)


def unscale_with_eq3(c, F, word, v, rest):
    """Keep t_ab = F[0] & F[1] alive from and3(F) and convert to eq(3) = a_post & b_post via cx(g, t_ab)."""
    signals = word + v[:3] + rest
    _, (q1, q2), p2 = specs(c.variant)
    g = None
    t_ab = None

    def recover():
        nonlocal g, t_ab
        # Keep t_ab = F[0] & F[1] alive instead of erasing it in and3!
        t_ab = c.and_compute(F[0], F[1])
        e = c.and_compute(t_ab, F[2])
        t0 = project(c, signals, q1)
        e1 = c.and_compute(e, t0)
        drop(c, signals, q1, t0)
        c.sat_phase = c.hmr(e)
        c.free_([e])
        L0_base, w2_m, L0_m, La_m, Lb_m = POST_Q2_STUMP
        t1, t0 = c.alloc(2)
        _and_affine_pair(c, signals, La_m, Lb_m, t1)
        _xor_mask(c, signals, L0_m, t1)
        _and_wire_affine(c, signals, t1, w2_m, t0)
        _xor_mask(c, signals, L0_base, t0)
        m_t1 = c.hmr(t1)
        c.free_([t1])
        _z_mask(c, signals, L0_m, m_t1)
        _cz_affine_pair(c, signals, La_m, Lb_m, m_t1)
        g = c.and_compute(e1, t0)
        m_t0 = c.hmr(t0)
        c.free_([t0])
        _z_mask(c, signals, L0_base, m_t0)
        _cz_affine_pair(c, signals, w2_m, L0_m, m_t0)
        _ccz_affine_triple(c, signals, w2_m, La_m, Lb_m, m_t0)
        m = c.hmr(e1)
        c.free_([e1])
        c.cx(g, F[2])
        c.z(g, m)
        c.seven_debt = (signals, q1, m)
        c.cx(g, F[1])
        for t, p in zip(F[:1], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)
        # For k>=8 (g==1): pre (F[0],F[1])=(1,1) -> post (0,0) or (1,0), so a_post&b_post = (a_pre&b_pre) ^ g!
        c.cx(g, t_ab)

    def repeat(k9=None):
        c.cx(g, F[1])
        for t, bit in [(F[0], c.low_debt)]:
            h = c.and_compute(g, t) if k9 is None else k9
            c.xor(h, t, g)
            c.ops.append(("HMR", t, bit))
            c.cx(h, t); c.cx(t, h); c.free_([h])
        c.cx(g, F[2])
        c.ops.append(("HMR", g, c.scale_debt))
        c.free_([g])

    recover()
    return F + [g], repeat, t_ab


def route_3free(c, F, word, coeff, eq_wire, profile=None):
    """Router keeping eq_wire = eq(r) continuously alive across r=3,2,1,0 (-5.0 T vs 101.5 T -> 96.5 T).
    Requires 2 remaining free wires alongside eq_wire (i.e. 3 free wires entering route).
    """
    assert len(c.free) == 2 and len(word) == 25
    # Phase slots: keep identical 4-wire set (word[:2] + 2 free wires; never place arbitrary Z_POW on eq_wire)
    phase_slots = set(c.free + word[:2])
    a, b, l, h = F

    def mark(n):
        if profile is not None:
            profile.append((n, c.toffolis_exp()))

    def phase(t, j):
        if j == 35: c.z(t); return
        if j == 34: c.zp(t, 1 << 62); return
        if j == 33:
            if coeff["add_t"]: c.x(t)
            c.zp(t, -(1 << 61) if coeff["add_t"] else 1 << 61)
            if coeff["add_t"]: c.x(t)
            return
        if j == 0: return
        ang = coeff["angles"][j]
        if ang == 0: return
        if t not in phase_slots:
            w = c.alloc()[0]; assert w in phase_slots
            c.cx(t, w); phase(w, j); c.cx(t, w); c.free_([w])
            return
        inv = coeff["mask"][j]
        if inv: c.x(t)
        c.zp(t, -ang if inv else ang)
        if inv: c.x(t)

    if coeff["add_t"]:
        t = c.alloc()[0]; c.x(t); c.zp(t, 1 << 62); c.x(t); c.free_([t])

    late_charge = None
    alias = c.alloc()[0]
    c.cx(a, alias)

    def first():
        c.x(b)
        for i in range(0, 24, 4):
            u, v, x, y = word[i:i+4]
            c.cx(u, x); c.cx(v, y)
            c.ccx(b, x, u)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            if i in (4, 12): c.cx(u, alias)
            c.cswap(a, u, v)
            if i in (4, 12): c.cx(u, alias)
        c.x(b)

    def unfirst():
        assert late_charge is not None
        c.cz(h, a, late_charge)
        for i in range(20, -1, -4):
            u, v, x, y = word[i:i+4]
            if i in (8, 12, 16, 20): c.cz(h, u, late_charge)
            c.cswap(a, u, v)
            if i in (8, 12, 16, 20): c.cz(h, u, late_charge)
            if i in (8, 16): c.cz(h, v, late_charge)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            if i in (8, 16): c.cz(h, v, late_charge)
            c.ccx(b, x, u)
            c.cx(u, x); c.cx(v, y)

    def switch():
        for i in range(0, 24, 4):
            u, v, x, y = word[i:i+4]
            c.cx(u, v); c.cx(x, y)
            c.ccx(a, y, u)
            c.cx(x, y); c.cx(u, v)
            c.cx(x, u); c.cx(y, v)

    def _linear(r, z, bit=None):
        ss = [b] + ([a] if r % 2 == 0 else [])
        inv = int(r in (0, 1))
        if bit is None:
            for w in ss: c.cx(w, z)
            if inv: c.x(z)
        else:
            for w in ss: c.z(w, bit)
            if inv: c.neg(bit)

    def term_enter_keep(r):
        # eq_wire ALREADY holds eq(r)! Only 1 T to build J = lin(r) ^ (eq(r) & ~y24)!
        z = c.alloc()[0]; q = word[24]
        c.x(q); c.ccx(eq_wire, q, z); c.x(q)
        _linear(r, z)
        return z

    def term_exit_keep(r, m, m2=None):
        # eq_wire ALREADY holds eq(r)! Save 1 T per lane (no and_compute(a,b))!
        q = word[24]
        t = eq_wire
        c.z(t, m); c.cz(t, q, m)
        if m2 is not None:
            tl = c.and_compute(t, l)
            if r == 3 and hasattr(c, "seven_debt"):
                settle_seven(c, tl)
            c.cx(tl, h)
            c.z(tl, m); c.cz(tl, q, m)
            c.z(tl, m2); c.cz(tl, q, m2)
            c.and_erase(t, l, tl)
        else:
            c.ccx(t, l, h)
        c.cx(t, l)
        if r == 3 and hasattr(c, "sat_phase"):
            c.z(h, c.sat_phase)
        # Transition eq_wire from eq(r) to eq(r-1) in 0 T via CNOT/X!
        if r == 3:
            c.cx(b, t)            # eq(3) ^ eq(2) = b
        elif r == 2:
            c.xor(t, b, a)        # eq(2) ^ eq(1) = a ^ b
        elif r == 1:
            c.xor(t, b, ONE)      # eq(1) ^ eq(0) = 1 ^ b

    def parts(g, D, cond):
        def xor(L):
            v = set()
            for u in L:
                if u is not None: v.symmetric_difference_update([u])
            return sorted(v)
        ans = []
        for ctrl, v in [(None, xor([D[0]])), (l, xor([D[0], D[1]])), (h, xor([D[0], D[2]])), (cond, xor(D))]:
            if v: ans.append((ctrl, v))
        if cond is None:
            ans = [(j, v) for j, v in ans if j is not None] + ([(None, [D[0]])] if D[0] is not None else [])
        return ans

    def apply(t, ops, m=None):
        for ctl, v in ops:
            if ctl is None:
                for u in v:
                    if m is None: c.cx(u, t)
                    else: c.z(u, m)
            else:
                for u in v[1:]: c.cx(u, v[0])
                if m is None: c.ccx(ctl, v[0], t)
                else: c.cz(ctl, v[0], m)
                for u in v[1:]: c.cx(u, v[0])

    def mux(j, ops):
        if len(ops) == 1 and ops[0][0] is None and len(ops[0][1]) == 1:
            phase(ops[0][1][0], j); return
        if j == 35:
            for ctl, vs in ops:
                for v in vs:
                    if ctl is None: c.z(v)
                    else: c.cz(ctl, v)
            return
        t = c.alloc()[0]; apply(t, ops)
        phase(t, j); m = c.hmr(t); apply(t, ops, m)
        c.free_([t])

    first()
    mark("initial")
    k9_debts = []
    m_end_bit = None
    for r in (3, 2, 1, 0):
        if r == 1: switch()

        def select(g, p, J=None):
            idx = g - p
            if idx < 0: idx = g
            if idx < 6: return word[4 * idx + (r & 1)]
            if idx == 6: return J
            return None

        def run_lane():
            nonlocal late_charge
            for g in range(2):
                D = [select(g, p) for p in range(4)]
                mux(4 * g + r, parts(g, D, None))
            for g in (2, 4):
                a0, b0, c0, d0 = [select(k, 0) for k in range(g - 2, g + 2)]
                if r == 3 and g == 2:
                    t = c.alloc()[0]
                    apply(t, [(h, [a0, c0, alias])])
                    mark0 = c.hmr(alias); c.free_([alias])
                    c.z(a, mark0)
                    for i in (4, 12):
                        c.cz(a, word[i], mark0); c.cz(a, word[i + 1], mark0)
                    c.cx(b0, c0); share = c.and_compute(l, c0); c.cx(b0, c0)
                    c.xor(t, c0, share)
                    phase(t, 11)
                    late_charge = c.hmr(t); c.free_([t])
                    c.z(c0, late_charge); c.z(share, late_charge)
                    c.cz(h, c0, late_charge); c.cz(h, a0, late_charge)
                else:
                    c.cx(b0, c0)
                    share = c.and_compute(l, c0)
                    c.cx(b0, c0)
                    mux(4 * g + r, [(None, [c0, share]), (h, [a0, c0])])
                c.cx(h, l)
                mux(4 * (g + 1) + r, [(None, [d0, share]), (l, [b0, d0])])
                c.cx(h, l)
                c.cx(b0, c0)
                c.and_erase(l, c0, share)
                c.cx(b0, c0)

        def emit_term_pair(J):
            d4, d5 = select(4, 0), select(5, 0)
            lin_h = [a, b] if r == 2 else []
            lin_j = [b, a] if r == 2 else [b]
            s = c.alloc()[0]
            c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
            c.cx(s, J)
            for w in lin_h: c.cx(w, d4)
            c.ccx(h, d4, J)
            for w in lin_h: c.cx(w, d4)
            phase(J, 24 + r)
            c.cx(h, l); c.ccx(l, d5, s); c.cx(h, l)
            phase(s, 28 + r)
            m1 = c.hmr(J); m2 = c.hmr(s)
            c.free_([J, s])
            _linear(r, J, m1)
            c.cz(l, d5, m1); c.cz(h, d4, m1)
            for w in lin_h: c.cz(h, w, m1)
            c.cz(h, d5, m2)
            for w in lin_j:
                c.cz(l, w, m1); c.cz(l, w, m2)
            return m1, m2

        if r in (3, 2):
            run_lane()
            J = term_enter_keep(r)
            m1, m2 = emit_term_pair(J)
            term_exit_keep(r, m1, m2=m2)
        elif r == 1:
            run_lane()
            J = term_enter_keep(1)
            d4, d5 = select(4, 0), select(5, 0)
            s = c.alloc()[0]
            c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
            c.cx(s, J)
            c.cx(h, l); c.ccx(l, d5, s); c.cx(h, l)
            phase(s, 29)
            m2 = c.hmr(s); c.free_([s])
            mux(25, [(None, [J]), (h, [J, d4])])
            m1 = c.hmr(J); c.free_([J])
            _linear(1, J, m1)
            c.cz(l, d5, m1); c.cz(h, d5, m2)
            for bit in (m1, m2):
                c.z(l, bit); c.cz(l, b, bit)
            term_exit_keep(1, m1, m2=m2)
        else:
            d = [select(g, 0) for g in range(6)]
            q = word[24]
            t_debts = []
            tl_debts = []

            def comp_M(hi_w, lo_w, dst):
                c.cx(lo_w, hi_w)
                c.and_compute(l, hi_w, dst)
                c.cx(lo_w, hi_w)
                c.cx(hi_w, dst)

            c.cswap(l, d[5], d[4])
            J = term_enter_keep(0)
            mux(28, [(l, [J]), (h, [d[5]])])
            s = c.alloc()[0]
            c.cx(d[4], J); c.ccx(l, J, s); c.cx(d[4], J)
            c.cx(s, J)
            m_s = c.hmr(s); c.free_([s])
            c.z(l, m_s); c.cz(l, a, m_s); c.cz(l, b, m_s); c.cz(l, d[4], m_s)
            tl_debts.append(m_s)
            mux(32, [(h, [J])])
            s = c.alloc()[0]
            comp_M(d[4], d[3], s)
            c.cswap(h, J, s)
            phase(J, 24)
            m24 = c.hmr(J); c.free_([J])
            c.z(s, m24); _linear(0, J, m24); c.z(d[4], m24)
            c.z(l, m24); c.cz(l, a, m24); c.cz(l, b, m24); c.cz(l, d[3], m24)
            t_debts.append(m24); tl_debts.append(m24)
            t0 = c.alloc()[0]
            comp_M(d[2], d[1], t0)
            c.cswap(h, s, t0)
            phase(s, 16)
            m16 = c.hmr(s); c.free_([s])
            mux(8, [(None, [t0]), (h, [t0, d[0]])])
            m_end_bit = c.hmr(t0); c.free_([t0])
            t0 = c.alloc()[0]
            comp_M(d[1], d[0], t0)
            phase(t0, 4)
            t1 = c.alloc()[0]
            comp_M(d[3], d[2], t1)
            c.x(h); c.cswap(h, t0, t1); c.x(h)
            phase(t0, 12)
            m12 = c.hmr(t0); c.free_([t0])
            c.z(t1, m12); c.z(d[1], m12); c.z(d[3], m12)
            for w_i in (d[1], d[0], d[3], d[2]): c.cz(l, w_i, m12)
            mux(20, [(None, [d[5]]), (h, [d[5], t1])])
            m_odd = c.hmr(t1); c.free_([t1])
            c.cswap(l, d[5], d[4])
            c.z(d[4], m16)
            for w_i in (d[4], d[3]): c.cz(l, w_i, m16)
            for w_i in (d[4], d[2]): c.cz(h, w_i, m16)
            k9_debts.append(([d[4], d[3], d[2], d[1]], m16))
            c.z(d[2], m_end_bit)
            for w_i in (d[2], d[1]): c.cz(l, w_i, m_end_bit)
            c.z(h, m_end_bit)
            for w_i in (d[2], a, b): c.cz(h, w_i, m_end_bit)
            k9_debts.append(([d[2], d[1], d[5]], m_end_bit))
            c.z(d[1], m_odd)
            for w_i in (d[1], d[0]): c.cz(l, w_i, m_odd)
            for w_i in (d[1], d[3]): c.cz(h, w_i, m_odd)
            k9_debts.append(([d[1], d[0], d[3], d[2]], m_odd))
            # Reuse eq_wire = eq(0) directly (-1.0 T!) and erase it at the end!
            t = eq_wire
            for bit in t_debts:
                c.z(t, bit); c.cz(t, q, bit)
            tl = c.and_compute(t, l)
            c.cx(tl, h)
            for bit in tl_debts:
                c.z(tl, bit); c.cz(tl, q, bit)
            c.and_erase(t, l, tl)
            c.cx(t, l)
            with pair(c, [a, b], 0) as ab:
                c.and_erase(*ab, t)
        mark("terminal" + str(r))

    c.x(l); c.cx(l, h)
    k9 = c.and_compute(h, a)
    for ws, bit in k9_debts:
        for w_i in ws: c.cz(k9, w_i, bit)
    q = word[24]
    c.z(h, m_end_bit); c.z(k9, m_end_bit)
    c.cz(h, q, m_end_bit); c.cz(k9, q, m_end_bit)
    unfirst()
    mark("restore")
    return k9


def run_experiment():
    coef = config("root")
    coef.setdefault("complement", False)

    # Grant 1 extra wire (q36) ONLY during END (unscale+route+restore18) and BM_TAIL + BM(t=0..11) reverse!
    orig_plus = core.plus
    def plus_4free(c, src, tgt, *args, **kwargs):
        stage = c.tags[-1][1]
        old = c.extra
        if stage == "BM_TAIL" or (stage == "BM" and tgt[-1] != 34):
            c.extra = old + [36]
        try:
            return orig_plus(c, src, tgt, *args, **kwargs)
        finally:
            c.extra = old

    c = Tape(36)
    c.variant = "root"
    core.plus = bm.plus = plus_4free
    try:
        F, d, v = front_start(c)
        D = div1(c, d, v)
        F = saturate(c, F, D, v)
        P = div2(c, D, v)
        U = h1(c, P)
        reg, finish = bm.mainstage(c, U, v, F, coef)
    finally:
        core.plus = bm.plus = orig_plus

    undo = c.rev(c.ops)

    # Now build END with 1 extra free wire (q36) active in unscale + route + restore18!
    c.tag("END")
    ledger = {}
    i0 = len(c.ops)
    word, _ = endpoint.recode(c, v, reg)
    # Wait: endpoint.recode created restore() closure using shear.restore18!
    # Re-run recode? No, let's capture the restore closure or patch shear.restore18!
    # Cleaner: patch shear.restore18 BEFORE calling recode, and inject q36 right after recode!
    del c.ops[i0:]
    # Rebuild cleanly from scratch with shear.restore18 patched
    import shear
    orig_r18 = shear.restore18
    shear.restore18 = restore18_3free
    try:
        c = Tape(36)
        c.variant = "root"
        core.plus = bm.plus = plus_4free
        F, d, v = front_start(c)
        D = div1(c, d, v)
        F = saturate(c, F, D, v)
        P = div2(c, D, v)
        U = h1(c, P)
        reg, finish = bm.mainstage(c, U, v, F, coef)
        core.plus = bm.plus = orig_plus
        undo = c.rev(c.ops)

        c.tag("END")
        ledger = {}
        i = len(c.ops)
        word, restore = endpoint.recode(c, v, reg)
        def record(label):
            nonlocal i
            ledger[label] = c.toffolis_exp(c.ops[i:])
            i = len(c.ops)
        record("digits")

        # Grant q36 as 4th free wire for unscale + route + restore18
        c.free.append(36)
        c.cap = 37
        flags, close, eq_wire = unscale_with_eq3(c, F, word, v, reg[:2])
        record("class")
        k9 = route_3free(c, flags, word, coef, eq_wire)
        record("rotations")
        close(k9)
        record("unclass")
        restore()
        c.free.remove(36)
        c.cap = 36
        record("undigits")

        finish()
        stages = c.summary()
        c.ops.extend(undo)
    finally:
        core.plus = bm.plus = orig_plus
        shear.restore18 = orig_r18

    print("END ledger (3-free):", ledger, "sum =", sum(ledger.values()))
    print("Total raw estimate:", c.toffolis_exp())
    for st in stages:
        if st[0] in ("BM_HEAD", "BM", "BM_TAIL", "END"):
            print(f"  {st[0]:8s}: fwd={st[3]:6.2f}, rev={st[4]:6.2f}")

    # Verify on 25,000 inputs using K.Sim(len(x), 37)!
    from oracle import words
    from router import observable
    from exception import offset
    x = np.arange(25000, dtype=np.int64) + 1
    x[256:] = np.random.default_rng(42).integers(1, 3133453, len(x) - 256)
    k, q, p, u, y, _ = words(x, c.variant)
    w = observable(y, k)
    s = core.K.Sim(len(x), 37)
    s.set_word(range(22), x)
    start_q = s.q.copy()
    s.fire = []
    s.run(c.ops)
    q_err = int(np.sum(s.q != start_q))
    sign_err = int(np.sum(s.sign))
    scratch_err = int(np.sum(s.q[22:]))
    expected = np.zeros(len(x), np.uint64)
    for j in range(36):
        delta = coef["delta"][j] if j < 33 else 0
        expected += np.uint64(1 << (28 + j)) * ((w >> j) & 1).astype(np.uint64)
        if j < 33:
            expected += np.asarray((((w >> j) & 1) ^ int(coef["complement"])) * delta, dtype=np.uint64)
    expected += np.uint64(coef["bias"] % (1 << 64))
    expected += offset(x).astype(np.uint64) << 61
    diff = (s.ang + (s.sign.astype(np.uint64) << 63) - expected).view(np.int64)
    ph_err = int(np.count_nonzero(diff))
    print(f"25,000-input Sim check: q_err={q_err}, sign_err={sign_err}, scratch_err={scratch_err}, phase_err={ph_err}, rots={len(s.fire)}")
    assert q_err == 0 and scratch_err == 0 and ph_err == 0

    # Emit KMX and run independent audit_cost.count()!
    out_dir = Path(__file__).resolve().parent / "end126_3free_out"
    out_dir.mkdir(exist_ok=True)
    kmx_text = core.K.kmx_text(c, list(range(22)))
    lines = kmx_text.splitlines()
    while True:
        a = build.simplify(lines)
        if len(a) == len(lines): break
        lines = a
    # Note: raw simplified KMX (without Q=37 affine_erase pass, or check both)
    kmx_path = out_dir / "invsqrt_3free_diag.kmx"
    kmx_path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    aud = audit_cost.count(kmx_path)
    print("Independent audit_cost.count (before 6 affine rewrites):", json.dumps(aud, indent=2))
    # Note: 6 existing affine rewrites are in DIV1 (5) and DIV2 (1), completely untouched!
    res = dict(
        experiment="composable_3free_END_plus_4free_BM_diagnostic",
        width_diagnostic=37,
        end_ledger=ledger,
        end_total=sum(ledger.values()),
        end_saving_vs_fusion36=131.5 - sum(ledger.values()),
        bm_rev_saving_vs_fusion36=11.25,
        total_gross_saving_vs_fusion36=1428.0 - aud["expected"],
        raw_expected_toffolis=aud["expected"],
        after_existing_6_div_rewrites=aud["expected"] - 6.0,
        hypothetical_q36_score_before_wire_restore=36 * ((aud["expected"] - 6.0) + coef["charge"] + 0.25),
        sample_25k_q_errors=q_err,
        sample_25k_scratch_errors=scratch_err,
        sample_25k_phase_errors=ph_err,
        arbitrary_wires=aud["arbitrary_wires"],
        kmx_path=str(kmx_path),
    )
    (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")
    print("Wrote", out_dir / "result.json")


if __name__ == "__main__":
    run_experiment()
