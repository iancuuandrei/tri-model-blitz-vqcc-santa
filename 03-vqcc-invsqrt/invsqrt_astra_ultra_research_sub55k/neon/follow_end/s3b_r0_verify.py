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
from oracle import config
import build as B
import router as R
import scale as SC
import endpoint as EP
import audit_cost as AC
from affine_erase import find as ae_find, rewrite as ae_rewrite
from clifford import reduce_circuit


def route_opt(c, F, word, coeff, profile=None):
    """Optimized router.py with M_g Backwards Even + Odd Chain + free k9 fused with unclass (-2.5 T)."""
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
            # === NEW r=0: M_g Backwards Even + Odd Chain + free k9 fused with unclass! ===
            d = [select(g, 0) for g in range(6)]
            q = word[24]
            t_debts = []
            tl_debts = []
            th_debts = []
            k9_debts = []

            def comp_M(hi_w, lo_w, dst):
                # Compute hi_w ^ l&(hi_w ^ lo_w) into clean dst (1.0 T)
                c.cx(lo_w, hi_w)
                c.and_compute(l, hi_w, dst)
                c.cx(lo_w, hi_w)
                c.cx(hi_w, dst)

            # 1. Single CSWAP(l, d[5], d[4]): d[5]=M_5, d[4]=(d4 if l=0 else d5)
            c.cswap(l, d[5], d[4])
            # 2. Enter J (1.0 T, reuses carry=eq(1))
            J = term_enter(0)
            # 3. j=28: (l & J) ^ (h & M_5) (2.0 T)
            mux(28, [(l, [J]), (h, [d[5]])])
            # 4. s = l & (J ^ d5_orig) = l & (J ^ d4_sw); J' = J ^ s (1.0 T)
            s = c.alloc()[0]
            c.cx(d[4], J); c.ccx(l, J, s); c.cx(d[4], J)
            c.cx(s, J)
            m_s = c.hmr(s); c.free_([s])
            c.z(l, m_s); c.cz(l, a, m_s); c.cz(l, b, m_s); c.cz(l, d[4], m_s)
            tl_debts.append(m_s)
            # 5. j=32: h & J' (1.0 T)
            mux(32, [(h, [J])])
            # 6a. j=24: M_4 = d4_sw ^ l&(d4_sw ^ d[3]) -> cswap(h, J, s) (2.0 T)
            s = c.alloc()[0]
            comp_M(d[4], d[3], s)
            c.cswap(h, J, s)
            phase(J, 24)
            m24 = c.hmr(J); c.free_([J])
            # J = s ^ J' ^ M_4 = s ^ (1^a^b) ^ d4_sw ^ l&(1^a^b ^ d3) ^ (eq0&~q) ^ (l&eq0&~q)
            c.z(s, m24); _linear(0, J, m24); c.z(d[4], m24)
            c.z(l, m24); c.cz(l, a, m24); c.cz(l, b, m24); c.cz(l, d[3], m24)
            t_debts.append(m24); tl_debts.append(m24)
            # 6b. j=16: s holds (M_4 if h=0 else J'), compute t0 = M_2 -> cswap(h, s, t0) (2.0 T)
            t0 = c.alloc()[0]
            comp_M(d[2], d[1], t0)
            c.cswap(h, s, t0)
            phase(s, 16)
            m16 = c.hmr(s); c.free_([s])
            # 6c. j=8: t0 holds (M_2 if h=0 else J'), compute s = M_0 = d0 ^ l&(d0 ^ d4_sw) -> cswap(h, t0, s) (2.0 T)
            s = c.alloc()[0]
            comp_M(d[0], d[4], s)
            c.cswap(h, t0, s)
            phase(t0, 8)
            m8 = c.hmr(t0); c.free_([t0])
            # s holds (M_0 if h=0 else J')
            m_end = c.hmr(s); c.free_([s])
            th_debts.append(m_end)
            # 7. Odd Chain (j=4, 12, 20) while d[5]==M_5 (4.0 T!)
            t0 = c.alloc()[0]
            comp_M(d[1], d[0], t0)
            phase(t0, 4)
            t1 = c.alloc()[0]
            comp_M(d[3], d[2], t1)
            c.x(h); c.cswap(h, t0, t1); c.x(h)
            phase(t0, 12)
            m12 = c.hmr(t0); c.free_([t0])
            # t0 = M_1 ^ M_3 ^ t1 = t1 ^ d1 ^ d3 ^ l&(d1^d0^d3^d2) (0 CCZ!)
            c.z(t1, m12); c.z(d[1], m12); c.z(d[3], m12)
            for w_i in (d[1], d[0], d[3], d[2]): c.cz(l, w_i, m12)
            # j=20: d[5]=M_5, t1=(M_1 if h=0 else M_3) -> mux(20, d5 ^ h&(d5^t1)) (1.0 T)
            mux(20, [(None, [d[5]]), (h, [d[5], t1])])
            m_odd = c.hmr(t1); c.free_([t1])
            # 8. Un-CSWAP(l, d[5], d[4]) (1.0 T) -> d[0..5] restored to original!
            c.cswap(l, d[5], d[4])
            # Repay m16 = d4 ^ l&(d4^d3) ^ h&(d4^d2) ^ k9&(d4^d3^d2^d1)
            c.z(d[4], m16)
            for w_i in (d[4], d[3]): c.cz(l, w_i, m16)
            for w_i in (d[4], d[2]): c.cz(h, w_i, m16)
            k9_debts.append(([d[4], d[3], d[2], d[1]], m16))
            # Repay m8 = d2 ^ l&(d2^d1) ^ h&(d2^d0) ^ k9&(d2^d1^d0^d5)
            c.z(d[2], m8)
            for w_i in (d[2], d[1]): c.cz(l, w_i, m8)
            for w_i in (d[2], d[0]): c.cz(h, w_i, m8)
            k9_debts.append(([d[2], d[1], d[0], d[5]], m8))
            # Repay m_end = d0 ^ l&(d0^d5) ^ h&(d0^1^a^b) ^ (h&eq0&~q) ^ k9&d0
            c.z(d[0], m_end)
            for w_i in (d[0], d[5]): c.cz(l, w_i, m_end)
            c.z(h, m_end)
            for w_i in (d[0], a, b): c.cz(h, w_i, m_end)
            k9_debts.append(([d[0]], m_end))
            # Repay m_odd = d1 ^ l&(d1^d0) ^ h&(d1^d3) ^ k9&(d1^d0^d3^d2)
            c.z(d[1], m_odd)
            for w_i in (d[1], d[0]): c.cz(l, w_i, m_odd)
            for w_i in (d[1], d[3]): c.cz(h, w_i, m_odd)
            k9_debts.append(([d[1], d[0], d[3], d[2]], m_odd))
            # 9. term_exit(0) with t_debts, tl_debts, th_debts!
            with pair(c, [a, b], 0) as ab:
                t = c.and_compute(*ab)
                for bit in t_debts:
                    c.z(t, bit); c.cz(t, q, bit)
                for bit in th_debts:
                    c.x(q); c.ccz(t, h, q, cond=bit); c.x(q)
                tl = c.and_compute(t, l)
                c.cx(tl, h)
                for bit in tl_debts:
                    c.z(tl, bit); c.cz(tl, q, bit)
                c.and_erase(t, l, tl)
                c.cx(t, l)
                c.and_erase(*ab, t)
        mark("terminal" + str(r))

    c.x(l); c.cx(l, h)
    # 10. Compute k9 = h & a (= [k==9] = l_pre & h_pre!) BEFORE undo -> pays all k9_debts (0 T) and feeds unclass (0 T)!
    k9_wire = c.and_compute(h, a)
    for ws, bit in k9_debts:
        for w_i in ws:
            c.cz(k9_wire, w_i, bit)
    c.ops.extend(undo)
    mark("restore")
    return k9_wire


def make_opt(coeff):
    from front import front_start, div1, div2
    from folded import h1
    from bm import mainstage
    from scale import saturate, unscale
    from endpoint import recode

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
    word, restore = recode(c, v, reg)
    def rec(lbl):
        nonlocal i
        ledger[lbl] = c.toffolis_exp(c.ops[i:])
        i = len(c.ops)
    rec("digits")
    flags, _ = unscale(c, F, word, v, reg[:2])
    g = flags[3]
    rec("class")
    prof = [("start", c.toffolis_exp())]
    k9 = route_opt(c, flags, word, coeff, profile=prof)
    rec("rotations")
    # Fused unclass using k9 = g & F[0] (0.0 T!)
    c.cx(g, F[1])
    c.xor(k9, F[0], g)
    c.ops.append(("HMR", F[0], c.low_debt))
    c.cx(k9, F[0]); c.cx(F[0], k9); c.free_([k9])
    c.cx(g, F[2])
    c.ops.append(("HMR", g, c.scale_debt))
    c.free_([g])
    rec("unclass")
    restore()
    rec("undigits")
    finish()
    c.ops.extend(undo)
    return c, ledger, prof


def main():
    coef = config("root")
    coef.setdefault("complement", False)
    c, ledger, prof = make_opt(coef)
    print("=== OPT r=0 + FUSED UNCLASS ===")
    print("END ledger:", json.dumps(ledger, indent=2), "END sum:", sum(ledger.values()))
    print("raw Tape estimate:", c.toffolis_exp())
    print("router profile:")
    for (n0, v0), (n1, v1) in zip(prof, prof[1:]):
        print(f"  {n0} -> {n1}: {v1 - v0:.4f} T")

    # Verify with K.Sim across 8 random HMR seeds (covers ALL x=1..255 including ALL 12 k=9 inputs + 4000 random!)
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

    # Full post-processing + audit_cost
    kmx = K.kmx_text(c, list(range(22)))
    lines = kmx.splitlines()
    while True:
        a = B.simplify(lines)
        if len(a) == len(lines): break
        lines = a
    hits = ae_find(lines)
    lines = ae_rewrite(lines, hits)
    lines, quad = reduce_circuit(lines)
    tmp_kmx = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\tmp\opt_r0_audit.kmx")
    tmp_kmx.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    ac = AC.count(tmp_kmx)
    tmp_kmx.unlink()
    print(f"Post-processed: affine={len(hits)}, quad={quad}")
    print(f"audit_cost expected={ac['expected']} (baseline 1451.5 -> DELTA = {ac['expected'] - 1451.5:+.4f} T!!)")
    print("products_by_kind:", ac["products_by_kind"])

if __name__ == "__main__":
    main()
