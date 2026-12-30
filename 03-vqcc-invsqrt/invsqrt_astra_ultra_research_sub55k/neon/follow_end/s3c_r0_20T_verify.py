import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import json
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from core import Tape, ONE, K
from lanes import pair
from logic import evaluate
from oracle import config
import build as B
import router as R
import scale as SC
import endpoint as EP
import audit_cost as AC
from affine_erase import find as ae_find, rewrite as ae_rewrite
from clifford import reduce_circuit


def restore18_hmr(c, x, t):
    """6.5-T HMR+CANDC exact replacement for shear.restore18 (7.0 T -> -0.5 T, 2 clean temps)."""
    a, b_w = c.alloc(2)
    def term(xs_w, A, B_f, tgt=None, phase=None):
        if phase is None:
            evaluate(c, xs_w, A, B_f, lambda u, v: c.ccx(u, v, tgt))
        else:
            evaluate(c, xs_w, A, B_f, lambda u, v: c.cz(u, v, phase))
    m0_A, m0_B = [0, 1, 3, 5], [4]
    m1_A, m1_B = [0, 1, 2, 4, 6, 7], [5, 6]
    m2p_A, m2p_B = [0, 1, 3, 4, 5, 7], [2, 3, 4]
    lin = [0, 1, 2, 4, 6]
    prods = [([0, 4, 5, 7], [1, 4, 5, 7]), ([3, 4, 6], [5, 6]), ([6], [8])]
    term(x, m0_A, m0_B, a)
    term(x + [a], m1_A, m1_B, b_w)
    c.cx(a, b_w)
    term(x + [b_w], m2p_A, m2p_B, a)
    for A_p, B_p in prods:
        term(x + [b_w, a], A_p, B_p, t)
    for j in lin:
        c.cx((x + [b_w, a])[j], t)
    p = c.hmr(a)
    term(x, m0_A, m0_B, phase=p)
    term(x + [b_w], m2p_A, m2p_B, phase=p)
    g = c.hmr(b_w)
    term(x, m0_A, m0_B, phase=g)
    evaluate(c, x, m0_A, m0_B, lambda u, v: c.cand_compute(u, v, a, g))
    term(x + [a], m1_A, m1_B, phase=g)
    evaluate(c, x, m0_A, m0_B, lambda u, v: c.cand_erase(u, v, a, g))
    c.free_([a, b_w])


def route_opt_20T(c, F, word, coeff, profile=None):
    """Optimized router.py: M_g Backwards Even + Odd Chain + free k9 fused with unclass
    + ZERO-CCZ m_end repayment via (h ^ k9) & ~q == [k == 8] & ~q (-3.0 T total!!)."""
    assert len(c.free) == 2 and len(word) == 25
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

    def first(hi):
        if hi: c.x(b)
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, x); c.cx(v, y)
            c.ccx(b, x, u)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            c.cswap(a, u, v)
        if hi: c.x(b)

    def switch():
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, v); c.cx(x, y)
            c.ccx(a, y, u)
            c.cx(x, y); c.cx(u, v)
            c.cx(x, u); c.cx(y, v)

    carry = None

    def _linear(r, z, bit=None):
        ss = [b] + ([a] if r % 2 == 0 else [])
        inv = int(r in (0, 1))
        if bit is None:
            for w in ss: c.cx(w, z)
            if inv: c.x(z)
        else:
            for w in ss: c.z(w, bit)
            if inv: c.neg(bit)

    def term_enter(r):
        nonlocal carry
        z = c.alloc()[0]; q = word[24]
        if carry is not None:
            t = carry; carry = None
            if r == 2: c.cx(b, t)
            elif r == 1: c.xor(t, b, a)
            else: c.xor(t, b, ONE)
            c.x(q); c.ccx(t, q, z); c.x(q)
            with pair(c, [a, b], r) as ab: c.and_erase(*ab, t)
        else:
            with pair(c, [a, b], r) as ab:
                t = c.and_compute(*ab)
                c.x(q); c.ccx(t, q, z); c.x(q)
                c.and_erase(*ab, t)
        _linear(r, z)
        return z

    def term_exit(r, m, keep, m2=None):
        nonlocal carry
        q = word[24]
        with pair(c, [a, b], r) as ab:
            t = c.and_compute(*ab)
            c.z(t, m); c.cz(t, q, m)
            if m2 is not None:
                tl = c.and_compute(t, l)
                if r == 3 and hasattr(c, "seven_debt"):
                    R.settle_seven(c, tl)
                c.cx(tl, h)
                c.z(tl, m); c.cz(tl, q, m)
                c.z(tl, m2); c.cz(tl, q, m2)
                c.and_erase(t, l, tl)
            else:
                c.ccx(t, l, h)
            c.cx(t, l)
            if keep: carry = t
            else: c.and_erase(*ab, t)
        if r == 3 and hasattr(c, "sat_phase"): c.z(h, c.sat_phase)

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

    start = len(c.ops); first(False)
    undo = c.mirror(c.ops[start:])
    del c.ops[start:]
    first(True)
    mark("initial")

    k9_wire = None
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
            for g in range(2):
                D = [select(g, p) for p in range(4)]
                mux(4 * g + r, parts(g, D, None))
            for g in (2, 4):
                a0, b0, c0, d0 = [select(k, 0) for k in range(g - 2, g + 2)]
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

        if r == 3:
            run_lane()
            mark("lane3")
            J = term_enter(3)
            m1, m2 = emit_term_pair(J)
            term_exit(3, m1, keep=True, m2=m2)
        elif r == 2:
            J = term_enter(2)
            m1, m2 = emit_term_pair(J)
            mark("terminal2_hi")
            run_lane()
            mark("lane2")
            term_exit(2, m1, keep=True, m2=m2)
        elif r == 1:
            J = term_enter(1)
            d4, d5 = select(4, 0), select(5, 0)
            s = c.alloc()[0]
            c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
            c.cx(s, J)
            c.cx(h, l); c.ccx(l, d5, s); c.cx(h, l)
            phase(s, 28 + r)
            m2 = c.hmr(s); c.free_([s])
            mux(24 + r, [(None, [J]), (h, [J, d4])])
            m1 = c.hmr(J); c.free_([J])
            _linear(r, J, m1)
            c.cz(l, d5, m1); c.cz(h, d5, m2)
            for bit in (m1, m2):
                c.z(l, bit); c.cz(l, b, bit)
            mark("terminal1_hi")
            run_lane()
            mark("lane1")
            term_exit(1, m1, keep=True, m2=m2)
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
            J = term_enter(0)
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
            s = c.alloc()[0]
            comp_M(d[0], d[4], s)
            c.cswap(h, t0, s)
            phase(t0, 8)
            m8 = c.hmr(t0); c.free_([t0])
            m_end_bit = c.hmr(s); c.free_([s])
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
            c.z(d[2], m8)
            for w_i in (d[2], d[1]): c.cz(l, w_i, m8)
            for w_i in (d[2], d[0]): c.cz(h, w_i, m8)
            k9_debts.append(([d[2], d[1], d[0], d[5]], m8))
            c.z(d[0], m_end_bit)
            for w_i in (d[0], d[5]): c.cz(l, w_i, m_end_bit)
            c.z(h, m_end_bit)
            for w_i in (d[0], a, b): c.cz(h, w_i, m_end_bit)
            k9_debts.append(([d[0]], m_end_bit))
            c.z(d[1], m_odd)
            for w_i in (d[1], d[0]): c.cz(l, w_i, m_odd)
            for w_i in (d[1], d[3]): c.cz(h, w_i, m_odd)
            k9_debts.append(([d[1], d[0], d[3], d[2]], m_odd))
            # term_exit(0) with ZERO CCZ!! (th_debts moved to post-k9 Clifford repayment!)
            with pair(c, [a, b], 0) as ab:
                t = c.and_compute(*ab)
                for bit in t_debts:
                    c.z(t, bit); c.cz(t, q, bit)
                tl = c.and_compute(t, l)
                c.cx(tl, h)
                for bit in tl_debts:
                    c.z(tl, bit); c.cz(tl, q, bit)
                c.and_erase(t, l, tl)
                c.cx(t, l)
                c.and_erase(*ab, t)
        mark("terminal" + str(r))

    c.x(l); c.cx(l, h)
    k9_wire = c.and_compute(h, a)
    for ws, bit in k9_debts:
        for w_i in ws:
            c.cz(k9_wire, w_i, bit)
    # ZERO-CCZ repayment of [k==8] & ~q = (h ^ k9_wire) & ~q for m_end_bit!! (-0.5 T!!)
    q = word[24]
    c.z(h, m_end_bit); c.z(k9_wire, m_end_bit)
    c.cz(h, q, m_end_bit); c.cz(k9_wire, q, m_end_bit)
    c.ops.extend(undo)
    mark("restore")
    return k9_wire


def make_combined(coeff):
    from front import front_start, div1, div2
    from folded import h1
    from bm import mainstage
    from scale import saturate, unscale
    from program import via, program
    from sparse import small
    from formulae import w24b

    c = Tape(36)
    c.variant = "root"
    F, d, v = front_start(c)
    D = div1(c, d, v)
    F = saturate(c, F, D, v)
    P = div2(c, D, v)
    U = h1(c, P)
    reg, finish = mainstage(c, U, v, F, coeff)
    undo = c.rev(c.ops)

    c.tag("END")
    ledger = {}
    i = len(c.ops)

    # recode (exact same as endpoint.py, with restore18_hmr in restore!)
    c.flip(reg[2:])
    word = reg[2:]
    M = v[::-1]
    z = c.alloc()[0]
    small(c, M[:5] + [word[-1]], z, "w23")
    w = c.alloc()[0]
    marks = [c.hmr(v[3])]
    c.free_([v[3]])
    via(c, M[:3] + [word[-1], z], w, w24b, reg[:2])
    c.ccx(M[1], w, M[0])
    c.x(M[0])
    word = word + [z, w, M[0]]
    for q_w in v[4:6]:
        marks.append(c.hmr(q_w))
        c.free_([q_w])

    def rec(lbl):
        nonlocal i
        ledger[lbl] = c.toffolis_exp(c.ops[i:])
        i = len(c.ops)

    rec("digits")
    flags, _ = unscale(c, F, word, v, reg[:2])
    g = flags[3]
    rec("class")
    prof = [("start", c.toffolis_exp())]
    k9 = route_opt_20T(c, flags, word, coeff, profile=prof)
    rec("rotations")
    c.cx(g, F[1])
    c.xor(k9, F[0], g)
    c.ops.append(("HMR", F[0], c.low_debt))
    c.cx(k9, F[0]); c.cx(F[0], k9); c.free_([k9])
    c.cx(g, F[2])
    c.ops.append(("HMR", g, c.scale_debt))
    c.free_([g])
    rec("unclass")

    # restore with restore18_hmr (-0.5 T!)
    bits = {f"w{j + 1}": x for j, x in enumerate(word)}
    bits.update({f"q{15 + j}": x for j, x in enumerate(v)})
    for j, q_w in enumerate(v[3:6]):
        c.reclaim([q_w])
        prog = program(f"q{18 + j}")
        xs = [bits[x] for x in prog["inputs"]]
        if j == 0:
            restore18_hmr(c, xs, q_w)
        elif j == 1:
            small(c, xs, q_w, "q19")
        else:
            via(c, xs, q_w, prog, reg[:2])
        c.z(q_w, marks[j])
        if j == 1:
            c.x(word[21])
            c.ops.append(("HMR", word[21], c.top_measure))
            c.free_([word[21]])
    c.x(M[0])
    c.ccx(M[1], w, M[0])
    for a_w, b_i in [(w, 15), (z, 14)]:
        c.ops.append(("HMR", a_w, c.owed[b_i]))
        c.free_([a_w])
    c.flip(reg[2:23])
    rec("undigits")

    finish()
    c.ops.extend(undo)
    return c, ledger, prof


def main():
    coef = config("root")
    coef.setdefault("complement", False)
    c, ledger, prof = make_combined(coef)
    print("=== COMBINED WIN #1 (-3.0 T: r=0 20.0T + fused unclass) + WIN #2 (-0.5 T: restore18_hmr) ===")
    print("END ledger:", json.dumps(ledger, indent=2), "END sum:", sum(ledger.values()))
    print("raw Tape estimate:", c.toffolis_exp())
    print("router profile:")
    for (n0, v0), (n1, v1) in zip(prof, prof[1:]):
        print(f"  {n0} -> {n1}: {v1 - v0:.4f} T")

    from oracle import words
    from exception import offset
    rng_x = np.random.default_rng(42)
    x = np.r_[np.arange(1, 256, dtype=np.int64), rng_x.integers(1, 3133453, 4096)]
    k, q, p, u, y, _ = words(x, "root")
    w = R.observable(y, k)
    expected = np.zeros(len(x), np.uint64)
    for j in range(36):
        delta = coef["delta"][j] if j < 33 else 0
        expected += np.uint64(1 << (28 + j)) * ((w >> j) & 1).astype(np.uint64)
        if j < 33:
            expected += np.asarray((((w >> j) & 1) ^ int(coef["complement"])) * delta, dtype=np.uint64)
    expected += np.uint64(coef["bias"] % (1 << 64))
    expected += offset(x).astype(np.uint64) << 61

    for seed in range(8):
        s = K.Sim(len(x), 36, seed=seed)
        s.set_word(range(22), x)
        start = s.q.copy()
        s.run(c.ops)
        q_err = int(np.sum(s.q != start))
        anc_err = int(np.sum(s.q[22:]))
        diff = (s.ang + (s.sign.astype(np.uint64) << 63) - expected).view(np.int64)
        p_err = int(np.sum(diff != 0))
        if q_err or anc_err or p_err:
            idx = np.flatnonzero(diff)
            print(f"SEED {seed} FAIL: q_err={q_err}, anc_err={anc_err}, p_err={p_err}, bad={[(int(x[i]), int(k[i]), hex(int(diff[i]) & ((1<<64)-1))) for i in idx[:8]]}")
            return
    print("K.Sim PASSED 8/8 random HMR seeds on 4351 inputs (0 qubit err, 0 phase err, 0 sign err)!!")

    kmx = K.kmx_text(c, list(range(22)))
    lines = kmx.splitlines()
    while True:
        a_l = B.simplify(lines)
        if len(a_l) == len(lines): break
        lines = a_l
    hits = ae_find(lines)
    lines = ae_rewrite(lines, hits)
    lines, quad = reduce_circuit(lines)
    tmp_kmx = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\tmp\opt_35T_audit.kmx")
    tmp_kmx.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    ac = AC.count(tmp_kmx)
    tmp_kmx.unlink()
    print(f"Post-processed: affine={len(hits)}, quad={quad}")
    print(f"audit_cost expected={ac['expected']} (baseline 1451.5 -> DELTA = {ac['expected'] - 1451.5:+.4f} T!!)")
    print("products_by_kind:", ac["products_by_kind"])
    print("rotations:", ac["rotations"], "arbitrary_wires:", ac["arbitrary_wires"])


if __name__ == "__main__":
    main()
