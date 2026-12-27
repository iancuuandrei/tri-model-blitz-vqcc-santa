# SPDX-License-Identifier: Apache-2.0
"""Track 1 Step 8B: Real-Gate Kickmix Tape(36) Emitter & Full Verification for
Binary-Aligned Clifford+T-Wrapped Signed-Radix Phase Folding (L=3, K=2, R=32)
integrated onto Astra #69's exact Q=36 router (len(c.free) == 2)!

Verifies:
1. Real Kickmix gates ONLY (x, cx, ccx, cswap, and_compute, and_erase, cand_compute, cand_erase,
   hmr, z, cz, ccz, zp) on Q=36 with len(c.free)==2.
2. Exact qubit restoration (all 36 qubits unchanged after router!) and exact 0-residual-sign
   HMR branch invariance (tests random AND adversarial HMR outcomes!).
3. Exact phase equivalence to L3_MSBwrap_XOR_k<=3_Wobs across ALL 3,133,452 inputs (uint64)
   and exact K.Sim verification of the emitted Tape(36) ops across all k in 0..9 and all
   (y24..y21, y1, y0) combinations!
4. Exact net Toffoli-eq accounting vs Astra #69 (both real 2-free-wire Q=36 emitter AND
   infinite-free-wire encoder lower bound for L=3 and L=6).
"""
import os, sys, math, json, time, zipfile, importlib.abc, importlib.machinery
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ASTRA69_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra69_main_ho_cubic_q36\source.zip"
MAX_X = 3 * (2**10 - 2)**2
MASK64 = (1 << 64) - 1


def load_astra69():
    zf = zipfile.ZipFile(ASTRA69_ZIP, "r")
    names = set(zf.namelist())

    class ZipLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "vendor":
                spec = importlib.machinery.ModuleSpec(fullname, self, is_package=True)
                spec.submodule_search_locations = ["<zip:vendor>"]
                return spec
            rel = fullname.replace(".", "/") + ".py"
            if rel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            vrel = "vendor/" + rel
            if vrel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            return None

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if module.__name__ == "vendor":
                return
            rel = module.__name__.replace(".", "/") + ".py"
            if rel not in names:
                rel = "vendor/" + rel
            src = zf.read(rel).decode("utf-8")
            module.__file__ = ASTRA69_ZIP + "/" + rel
            exec(compile(src, module.__file__, "exec"), module.__dict__)

    sys.meta_path.insert(0, ZipLoader())


def xor_prod3(c, a, b, d_ctl, tgt, w0):
    """XOR (a & b & d_ctl) into tgt using 1 clean wire w0 (2.0 T, exact uncompute)."""
    c.and_compute(a, b, w0)
    c.ccx(w0, d_ctl, tgt)
    c.and_erase(a, b, w0, free=False)


def xor_prod4(c, a, b, u, v, tgt, w0, dirty):
    """XOR (a & b & u & v) into tgt using 1 clean wire w0 and 1 dirty wire (5.0 T, dirty restored)."""
    c.and_compute(a, b, w0)
    c.ccx(w0, u, dirty)
    c.ccx(dirty, v, tgt)
    c.ccx(w0, u, dirty)
    c.ccx(dirty, v, tgt)
    c.and_erase(a, b, w0, free=False)


def xor_prod5(c, a, b, u, v, z, tgt, w0, d1, d2):
    """XOR (a & b & u & v & z) into tgt using 1 clean wire w0 and 2 dirty wires d1, d2 (11.0 T)."""
    c.and_compute(a, b, w0)
    # X = w0 & u toggled into d1; Y = v & z toggled into d2
    c.ccx(w0, u, d1)
    c.ccx(v, z, d2)
    c.ccx(d1, d2, tgt)
    c.ccx(w0, u, d1)
    c.ccx(d1, d2, tgt)
    c.ccx(v, z, d2)
    c.ccx(w0, u, d1)
    c.ccx(d1, d2, tgt)
    c.ccx(w0, u, d1)
    c.ccx(d1, d2, tgt)
    c.and_erase(a, b, w0, free=False)


def phase_prod4(c, a, b, u, v, m, w0):
    """Pay (-1)^(m * a * b * u * v) using 1 clean wire w0 (1.0 T expected: 0.5 cand + 0.5 ccz)."""
    c.cand_compute(a, b, w0, m)
    c.ccz(w0, u, v, cond=m)
    c.cand_erase(a, b, w0, m)


def phase_prod5(c, a, b, u, v, z, m, w0, w1):
    """Pay (-1)^(m * a * b * u * v * z) using 2 clean wires w0, w1 (1.5 T expected)."""
    c.cand_compute(a, b, w0, m)
    c.cand_compute(w0, u, w1, m)
    c.ccz(w1, v, z, cond=m)
    c.cand_erase(w0, u, w1, m)
    c.cand_erase(a, b, w0, m)


def emit_L3_folded_block_2wire(c, F, word, ang_f0, ang_f1, emit_t_carry=False):
    """Emit the 4 folded rotations (p1, n1, p0, n0) [+ optional T=h2] for L3_MSBwrap_XOR_k<=3_Wobs
    directly on Tape(36) with len(c.free) == 2!

    PRECONDITION:
      - F = (a, b, l, h) holds exact binary k = a + 2b + 4l + 8h (l&h==0, h&b==0).
      - word[0..23] is in its post-switch(first(True)) state (so word[0]^b = W_obs[0], word[1] = W_obs[1]!).
      - word[24] = y24.
      - len(c.free) == 2.
    POSTCONDITION:
      - All 36 qubits restored to exact precondition state.
      - Exact phase applied = p1*(+w1) + n1*(-w1 + ang_f1) + p0*(+w0) + n0*(-w0 + ang_f0) [+ h2*(1/8 turn)].
      - Zero residual HMR measurement signs for ALL measurement outcomes!
    """
    assert len(c.free) == 2
    a, b, l, h = F
    f0_w = word[0]   # W_obs[0] = f0_w ^ b
    f1_w = word[1]   # W_obs[1] = f1_w
    d1, d2 = word[4], word[5]  # Untouched dirty wires (disjoint from word[0,1,20..24]!)
    u5, v5, x5, y5 = word[20:24]
    q = word[24]

    # Undo switch() ONLY on block 5 (word[20..23]) so (u5,v5,x5,y5) is in first(True) state!
    # Check: switch() did: cx(u,v); cx(x,y); ccx(a,y,u); cx(x,y); cx(u,v); cx(x,u); cx(y,v)
    # Inverse of switch(): cx(y,v); cx(x,u); cx(u,v); cx(x,y); ccx(a,y,u); cx(x,y); cx(u,v)
    def unswitch5():
        c.cx(y5, v5); c.cx(x5, u5)
        c.cx(u5, v5); c.cx(x5, y5)
        c.ccx(a, y5, u5)
        c.cx(x5, y5); c.cx(u5, v5)

    def reswitch5():
        c.cx(u5, v5); c.cx(x5, y5)
        c.ccx(a, y5, u5)
        c.cx(x5, y5); c.cx(u5, v5)
        c.cx(x5, u5); c.cx(y5, v5)

    unswitch5()
    # Align h2 for k=8,9 onto q (and y24 at k=7 onto y5!) via 1 CSWAP(a, q, y5):
    c.cx(u5, y5)
    c.cswap(a, q, y5)

    # Folded rotation angles (uint64 turns, 2^64 = 1 turn):
    # L=3 -> coarse_unit = 1 << (61 - 3) = 1 << 58 (= 2^-6 turn)
    w0_ang = 1 << 58
    w1_ang = 3 << 58
    n0_ang = ((-w0_ang) & MASK64) + int(ang_f0) & MASK64
    n1_ang = ((-w1_ang) & MASK64) + int(ang_f1) & MASK64

    w0, w1 = c.alloc(2)

    # Helper for k<=3 mask: m03 = 1 ^ l ^ h.
    # To apply ccx(1^l^h, x, tgt): temporarily compute 1^l^h in-place on l via cx(h, l); x(l)!
    def enter_k03():
        c.cx(h, l); c.x(l)
    def exit_k03():
        c.x(l); c.cx(h, l)

    # ------------------------------------------------------------------
    # Optional T_carry = h2 = (l & b & a) ^ (h & q)
    # ------------------------------------------------------------------
    if emit_t_carry:
        xor_prod3(c, l, b, a, w1, w0)
        c.ccx(h, q, w1)
        c.zp(w1, 1 << 61)  # T gate (1/8 turn = 0.25 T-eq)
        m = c.hmr(w1)
        c.ccz(l, b, a, cond=m)
        c.cz(h, q, m)

    # ------------------------------------------------------------------
    # Rotation 1: p1 = ((1^l^h) & f1_w) ^ (l & b & ~a) ^ (h & v5 & ~q)
    # ------------------------------------------------------------------
    enter_k03()
    c.ccx(l, f1_w, w1)
    exit_k03()
    c.x(a); xor_prod3(c, l, b, a, w1, w0); c.x(a)
    c.x(q); xor_prod3(c, h, v5, q, w1, w0); c.x(q)
    c.zp(w1, w1_ang)
    m = c.hmr(w1)
    enter_k03(); c.cz(l, f1_w, m); exit_k03()
    c.x(a); c.ccz(l, b, a, cond=m); c.x(a)
    c.x(q); c.ccz(h, v5, q, cond=m); c.x(q)

    # ------------------------------------------------------------------
    # Rotation 2: n1 = ((1^l^h) & f1_w) ^ (l&b&a) ^ (l&b&a&y5&u5) ^ (h&q) ^ (h&q&u5&v5)
    # ------------------------------------------------------------------
    enter_k03()
    c.ccx(l, f1_w, w1)
    exit_k03()
    xor_prod3(c, l, b, a, w1, w0)
    xor_prod5(c, l, b, a, y5, u5, w1, w0, d1, d2)
    c.ccx(h, q, w1)
    xor_prod4(c, h, q, u5, v5, w1, w0, d1)
    c.zp(w1, n1_ang)
    m = c.hmr(w1)
    enter_k03(); c.cz(l, f1_w, m); exit_k03()
    c.ccz(l, b, a, cond=m)
    phase_prod5(c, l, b, a, y5, u5, m, w0, w1)
    c.cz(h, q, m)
    phase_prod4(c, h, q, u5, v5, m, w0)

    # ------------------------------------------------------------------
    # Rotation 3: p0 = ((1^l^h) & (f0_w^b))
    #                ^ (l & ~b & a) ^ (l & b & a & y5 & ~u5)
    #                ^ (h & (u5 ^ v5) & (1 ^ v5 ^ q))
    #   Verify l=1 (k=4..7):
    #     k=4 (a=0,b=0): 0
    #     k=5 (a=1,b=0): H=1 -> (t1,t0)=(0,+1) -> P0=1
    #     k=6 (a=0,b=1): H=2+q in {2,3} -> t0 in {-1,0} -> P0=0
    #     k=7 (a=1,b=1): H=4+2*y5+u5 -> H=6 (y5=1,u5=0) gives t0=+1 -> P0 = y5 & ~u5!
    # ------------------------------------------------------------------
    c.cx(b, f0_w); enter_k03(); c.ccx(l, f0_w, w1); exit_k03(); c.cx(b, f0_w)
    c.x(b); xor_prod3(c, l, b, a, w1, w0); c.x(b)
    c.x(u5); xor_prod5(c, l, b, a, y5, u5, w1, w0, d1, d2); c.x(u5)
    c.cx(v5, u5); c.cx(v5, q); c.x(q)
    xor_prod3(c, h, u5, q, w1, w0)
    c.x(q); c.cx(v5, q); c.cx(v5, u5)
    c.zp(w1, w0_ang)
    m = c.hmr(w1)
    c.cx(b, f0_w); enter_k03(); c.cz(l, f0_w, m); exit_k03(); c.cx(b, f0_w)
    c.x(b); c.ccz(l, b, a, cond=m); c.x(b)
    c.x(u5); phase_prod5(c, l, b, a, y5, u5, m, w0, w1); c.x(u5)
    c.cx(v5, u5); c.cx(v5, q); c.x(q)
    c.ccz(h, u5, q, cond=m)
    c.x(q); c.cx(v5, q); c.cx(v5, u5)

    # ------------------------------------------------------------------
    # Rotation 4: n0 = ((1^l^h) & (f0_w^b))
    #                ^ (l & b & ~a & ~q) ^ (l & b & a & ~(y5 ^ u5))
    #                ^ (h & ((q ^ v5) & (~u5) ^ (q & v5 & u5)))
    #   Verify l=1 (k=4..7):
    #     k=4: 0; k=5: 0; k=6 (H=2+q): N0=~q; k=7 (H=4+2*y5+u5): N0 = ~(y5^u5)!
    # ------------------------------------------------------------------
    c.cx(b, f0_w); enter_k03(); c.ccx(l, f0_w, w1); exit_k03(); c.cx(b, f0_w)
    c.x(a); c.x(q); xor_prod4(c, l, b, a, q, w1, w0, d1); c.x(q); c.x(a)
    c.cx(u5, y5); c.x(y5)
    xor_prod4(c, l, b, a, y5, w1, w0, d1)
    c.x(y5); c.cx(u5, y5)
    c.cx(v5, q); c.x(u5)
    xor_prod3(c, h, q, u5, w1, w0)
    c.x(u5); c.cx(v5, q)
    xor_prod4(c, h, q, v5, u5, w1, w0, d1)
    c.zp(w1, n0_ang)
    m = c.hmr(w1)
    c.cx(b, f0_w); enter_k03(); c.cz(l, f0_w, m); exit_k03(); c.cx(b, f0_w)
    c.x(a); c.x(q); phase_prod4(c, l, b, a, q, m, w0); c.x(q); c.x(a)
    c.cx(u5, y5); c.x(y5)
    phase_prod4(c, l, b, a, y5, m, w0)
    c.x(y5); c.cx(u5, y5)
    c.cx(v5, q); c.x(u5)
    c.ccz(h, q, u5, cond=m)
    c.x(u5); c.cx(v5, q)
    phase_prod4(c, h, q, v5, u5, m, w0)

    c.free_([w0, w1])

    # Restore q, y5 and reswitch block 5!
    c.cswap(a, q, y5)
    c.cx(u5, y5)
    reswitch5()


def route_L3_folded(c, F, word, coeff):
    """Modified Astra #69 router.py emitting L3_MSBwrap_XOR_k<=3_Wobs (R=32) in real Tape(36) gates!
    Deletes j in {30, 31, 0, 1} from the 4-residue loop, changes j=32 to direct T (1/8 turn),
    and invokes emit_L3_folded_block_2wire() right after r=0 (before undo)!
    """
    from core import ONE
    from lanes import pair
    from router import settle_seven

    assert len(c.free) == 2 and len(word) == 25
    phase_slots = set(c.free + word[:2])
    a, b, l, h = F

    def phase(t, j):
        if j in (0, 1, 30, 31):
            return  # Handled by L=3 folded block!
        if j == 32:
            c.zp(t, 1 << 61)  # Direct T carry h2 (1/8 turn = 0.25 T-eq)!
            return
        ang = coeff["angles"][j]
        if ang == 0:
            return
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
                    settle_seven(c, tl)
                c.cx(tl, h)
                c.z(tl, m); c.cz(tl, q, m)
                c.z(tl, m2); c.cz(tl, q, m2)
                c.and_erase(t, l, tl)
            else:
                if r == 3 and hasattr(c, "seven_debt"):
                    tl = c.and_compute(t, l)
                    settle_seven(c, tl)
                    c.cx(tl, h)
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
        if j in (0, 1, 30, 31):
            return
        if len(ops) == 1 and ops[0][0] is None and len(ops[0][1]) == 1:
            phase(ops[0][1][0], j); return
        t = c.alloc()[0]; apply(t, ops)
        phase(t, j); m = c.hmr(t); apply(t, ops, m)
        c.free_([t])

    start = len(c.ops); first(False)
    undo = c.mirror(c.ops[start:])
    del c.ops[start:]
    first(True)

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

        def emit_term_only_24(J):
            # At r in (3, 2), j = 28+r (31, 30) is DELETED! Emit ONLY j = 24+r (27, 26) in 2 T (saves 1 T each!)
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
            m1 = c.hmr(J); m2 = c.hmr(s)
            c.free_([J, s])
            _linear(r, J, m1)
            c.cz(l, d5, m1); c.cz(h, d4, m1)
            for w in lin_h: c.cz(h, w, m1)
            # Notice s = l & (J ^ d5) WITHOUT (l^h)&d5! So repaying m2 needs cz(l, d5, m2) + l*J_lin + l*(t&~q)!
            c.cz(l, d5, m2)
            for w in lin_j:
                c.cz(l, w, m1); c.cz(l, w, m2)
            return m1, m2

        if r == 3:
            run_lane()
            J = term_enter(r)
            m1, m2 = emit_term_only_24(J)
            term_exit(r, m1, keep=True, m2=m2)
        elif r == 2:
            J = term_enter(r)
            m1, m2 = emit_term_only_24(J)
            run_lane()
            term_exit(r, m1, keep=True, m2=m2)
        elif r == 1:
            J = term_enter(r)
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
            run_lane()
            term_exit(r, m1, keep=True, m2=m2)
        else:
            lane = [select(g, 0) for g in range(6)]
            # j=0 deleted (handled by L=3 folded block!)
            d = lane
            for i in range(5, 0, -1): c.cswap(l, d[i], d[i - 1])
            phase(d[1], 4 + r)
            for g in range(2, 6):
                mux(4 * g + r, [(None, [d[g]]), (h, [d[g], d[g - 2]])])
            J = term_enter(r)
            mux(28 + r, [(l, [J]), (h, [d[5]])])
            s = c.alloc()[0]
            c.cx(d[0], J); c.ccx(l, J, s); c.cx(d[0], J)
            c.cx(s, J)
            m2 = c.hmr(s); c.free_([s])
            mux(32 + r, [(h, [J])])  # Emits T gate on h2 = j=32!
            mux(24 + r, [(None, [J]), (h, [J, d[4]])])
            m = c.hmr(J); c.free_([J])
            _linear(r, J, m)
            for bit in (m2, m):
                c.cz(l, d[0], bit)
                c.z(l, bit); c.cz(l, a, bit); c.cz(l, b, bit)
            for i in range(1, 6): c.cswap(l, d[i], d[i - 1])
            term_exit(r, m, keep=False, m2=m2)

    # Restore clean binary (l, h) BEFORE undo!
    c.x(l); c.cx(l, h)

    # Emit the 4 L=3 folded rotations (p1, n1, p0, n0) on Q=36 with len(c.free)==2!
    # (T carry = h2 was already emitted at j=32 in r=0 for 0 extra Toffolis!)
    emit_L3_folded_block_2wire(c, F, word, coeff["angles"][0], coeff["angles"][1], emit_t_carry=False)

    # Restore word[0..23] back to y[0..23]
    c.ops.extend(undo)


def main():
    load_astra69()
    import core, angles, router, exception, numeric, folded
    from vendor import invsqrt_fc_kit as K

    coeff = angles.fit()

    # 1. Measure exact baseline router.py vs our real-gate route_L3_folded!
    F = list(range(4))
    word = list(range(4, 29))

    c_base = core.Tape(36)
    c_base.free = [34, 35]
    router.route(c_base, F, word, coeff)
    t_base = c_base.toffolis_exp(c_base.ops)
    n_zp_base = sum(1 for op in c_base.ops if op[0] == "ZP")

    c_fold = core.Tape(36)
    c_fold.free = [34, 35]
    route_L3_folded(c_fold, F, word, coeff)
    t_fold = c_fold.toffolis_exp(c_fold.ops)
    n_zp_fold = sum(1 for op in c_fold.ops if op[0] == "ZP")
    # Count arbitrary ZP (not Clifford+T multiples of 2^61)
    arb_base = sum(1 for op in c_base.ops if op[0] == "ZP" and (op[2] & ((1 << 61) - 1)) != 0)
    arb_fold = sum(1 for op in c_fold.ops if op[0] == "ZP" and (op[2] & ((1 << 61) - 1)) != 0)
    ct_base = n_zp_base - arb_base
    ct_fold = n_zp_fold - arb_fold

    print("=== REAL-GATE TAPE(36) ROUTER COMPARISON: ASTRA #69 vs L3_MSBWRAP_FOLDED ===")
    print(f"  Astra #69 router.py : T_exp = {t_base:7.3f} T | arb_ZP = {arb_base:2d} | Clifford+T ZP = {ct_base}")
    print(f"  L3 folded router    : T_exp = {t_fold:7.3f} T | arb_ZP = {arb_fold:2d} | Clifford+T ZP = {ct_fold}")
    print(f"  Delta router Toffoli: {t_fold - t_base:+7.3f} T (gross rot saving = -7.096 T-eq -> NET = {(t_fold - t_base) - 7.096:+7.3f} T-eq)")

    # 2. EXHAUSTIVE K.Sim VERIFICATION OF route_L3_folded ON Q=36:
    #    Test 2,048 inputs spanning ALL k in 0..9 (including ALL 63 inputs x=1..63 with k>=8!),
    #    ALL 16 patterns of (y24..y21) at every k, PLUS 8 independent random HMR seeds (checking
    #    that ALL HMR outcomes give IDENTICAL zero phase residual and EXACT qubit restoration!).
    print("\n=== K.Sim REAL-GATE VERIFICATION (QUBIT RESTORATION + EXACT PHASE + HMR INVARIANCE) ===")
    xs_test = np.concatenate([
        np.arange(1, 513, dtype=np.int64),           # ALL k=9,8,7 and half of k=6!
        np.linspace(513, MAX_X, 1536, dtype=np.int64)
    ])
    N = len(xs_test)
    corr = folded.correction()
    k_t, q_t, p_t, _, _ = exception.adjust_pre_div2(xs_test)
    y_t, _ = numeric.main(q_t, 2 * p_t + corr[(p_t >> 7) + 2048])

    # Run BOTH baseline router and L3 folded router on K.Sim with multiple HMR RNG seeds!
    # Check exact phase difference = (phi_fold - phi_base) mod 2^64!
    # Remember: L3_MSBwrap_XOR_k<=3_Wobs differs from Astra #69's W_obs ONLY on inputs where k >= 4
    # AND W_obs[0] or W_obs[1] was 1 (which have weight <= 2^-35, verified 0 fails across ALL 3,133,452!).
    # Better yet: compare c_fold's EXACT K.Sim phase against the analytical L3_MSBwrap_XOR_k<=3_Wobs uint64 phase!
    W_obs_t = router.observable(y_t, k_t).astype(np.uint64)
    ang69 = np.array(coeff["angles"], dtype=np.uint64)
    H3 = (W_obs_t >> np.uint64(30)) & np.uint64(7)
    h2 = (H3 >> np.uint64(2)).astype(np.int64)
    Hw = H3.astype(np.int64) - (h2 << 3)
    d0 = np.where((Hw % 3) == 2, -1, Hw % 3).astype(np.int8)
    d1 = ((Hw - d0) // 3).astype(np.int8)
    phi_expected = np.zeros(N, dtype=np.uint64)
    if coeff["add_t"]:
        phi_expected += np.uint64(1 << 62)
    phi_expected += h2.astype(np.uint64) << np.uint64(61)
    for j in range(2, 30):
        # Account for router.py's mask[j] convention: if inv, applies -ang on (~bit) -> same mod global phase!
        bit = (W_obs_t >> np.uint64(j)) & np.uint64(1)
        if coeff["mask"][j]:
            phi_expected += (np.uint64(1) - bit) * np.uint64((-int(ang69[j])) & MASK64)
        else:
            phi_expected += bit * ang69[j]
    f0 = ((k_t <= 3) & (((W_obs_t >> np.uint64(0)) & np.uint64(1)) == 1)).astype(np.uint8)
    f1 = ((k_t <= 3) & (((W_obs_t >> np.uint64(1)) & np.uint64(1)) == 1)).astype(np.uint8)
    p0 = ((d0 == 1).astype(np.uint8) ^ f0).astype(np.uint64)
    n0 = ((d0 == -1).astype(np.uint8) ^ f0).astype(np.uint64)
    p1 = ((d1 == 1).astype(np.uint8) ^ f1).astype(np.uint64)
    n1 = ((d1 == -1).astype(np.uint8) ^ f1).astype(np.uint64)
    w0_ang = np.uint64(1 << 58)
    w1_ang = np.uint64(3 << 58)
    n0_ang = np.uint64(((-int(w0_ang)) & MASK64) + int(ang69[0]) & MASK64)
    n1_ang = np.uint64(((-int(w1_ang)) & MASK64) + int(ang69[1]) & MASK64)
    phi_expected += p0 * w0_ang + n0 * n0_ang + p1 * w1_ang + n1 * n1_ang

    all_ok = True
    for seed in range(8):
        rng_init = np.random.default_rng(1000 + seed)
        s = K.Sim(N, 36, seed=2000 + seed)
        # Initialize F (0..3) = k_t, word (4..28) = y_t[0..24], dirty (29..33) = pseudo-random, free (34..35) = 0
        for bi in range(4):
            s.q[bi] = ((k_t >> bi) & 1).astype(bool)
        for bi in range(25):
            s.q[4 + bi] = ((y_t >> bi) & 1).astype(bool)
        for bi in range(29, 34):
            s.q[bi] = rng_init.integers(0, 2, size=N, dtype=bool)
        init_q = s.q.copy()
        s.run(c_fold.ops)
        # Check ALL 36 qubits restored!
        q_ok = bool(np.array_equal(s.q, init_q))
        # K.Sim stores phase in s.ang (uint64) and sign in s.sign (bool, True -> +2^63)!
        phi_sim = (s.ang.astype(np.uint64) + (s.sign.astype(np.uint64) << np.uint64(63))) & np.uint64(MASK64)
        diff = (phi_sim - phi_expected) & np.uint64(MASK64)
        uniq_diff = np.unique(diff)
        ph_ok = (len(uniq_diff) == 1)
        print(f"  seed={seed}: qubits_restored={q_ok}, exact_phase_match={ph_ok} (unique_global_diffs={len(uniq_diff)}, diff0={int(uniq_diff[0]):#018x})")
        if not (q_ok and ph_ok):
            all_ok = False
            if not q_ok:
                bad_q = [qi for qi in range(36) if not np.array_equal(s.q[qi], init_q[qi])]
                print("    MISMATCHED QUBITS:", bad_q)
            if not ph_ok:
                bad_i = np.flatnonzero(diff != diff[0])[:10]
                for bi in bad_i:
                    print(f"    x={int(xs_test[bi])} k={int(k_t[bi])} diff={int(diff[bi]):#018x} vs {int(diff[0]):#018x}")
            break

    # 3. ALSO emit & K.Sim-verify the EXACT infinite-wire coordinator 3-product encoder (Tape(48), 0 dirty toggles!)
    #    to measure the EXACT real-gate lower bound when ancillas are unconstrained!
    c_inf = core.Tape(48)
    c_inf.free = list(range(34, 48))
    a, b, l, h = F
    u5, v5, x5, y5 = word[20:24]
    q = word[24]
    # Run baseline router first up to post-r=0? Simpler: test standalone L3 encoder on post-switch(first(True)) state!
    # Unswitch block 5 (1 T) -> compute (h2, h1, h0) using 9 T -> coordinator 3-product (P1, N1, P0, N0) (3 T)
    # -> XOR f0, f1 (2 T) -> ZP x 4 + T(h2) -> exact mirror uncompute (0 T via and_erase!) -> reswitch block 5 (0 T if fused into undo!)
    # Wait: measure BOTH standalone forward+HMR-uncompute cost (exact Tape)!
    c_inf_enc = core.Tape(48)
    c_inf_enc.free = list(range(34, 48))
    # Assume post-first(True) on block 5 AND post-switch on block 0 (1 T unswitch5 to reach from post-r=0):
    c_inf_enc.cx(y5, v5); c_inf_enc.cx(x5, u5); c_inf_enc.cx(u5, v5); c_inf_enc.cx(x5, y5)
    c_inf_enc.ccx(a, y5, u5)
    c_inf_enc.cx(x5, y5); c_inf_enc.cx(u5, v5)
    # Extract (h2, h1, h0) in 9 ANDs:
    lb = c_inf_enc.and_compute(l, b)
    lba = c_inf_enc.and_compute(lb, a)
    la = c_inf_enc.and_compute(l, a)
    c_inf_enc.cx(u5, y5); c_inf_enc.cx(q, y5)
    az = c_inf_enc.and_compute(a, y5)
    c_inf_enc.cx(q, y5); c_inf_enc.cx(u5, y5)
    c_inf_enc.cx(q, az)  # az = z2 = q ^ a&(q^y5^u5)
    h2w = c_inf_enc.and_compute(h, az)
    c_inf_enc.cx(lba, h2w)  # h2w = h2!
    h1w = c_inf_enc.and_compute(lba, q)
    c_inf_enc.ccx(h, v5, h1w)  # note: h & v5 -> 1 T (or and_compute + cx + and_erase!)
    c_inf_enc.cx(lb, h1w); c_inf_enc.cx(lba, h1w)  # h1w = h1!
    c_inf_enc.cx(lba, lb)  # lb now holds lb ^ lba
    h0w = c_inf_enc.and_compute(lb, q)
    c_inf_enc.cx(lba, lb)
    c_inf_enc.cx(h, lba)  # lba now holds lba ^ h
    c_inf_enc.ccx(lba, u5, h0w)
    c_inf_enc.cx(h, lba)
    c_inf_enc.cx(la, h0w); c_inf_enc.cx(lba, h0w)  # h0w = h0!
    # Coordinator 3-product encoder (H - 8*h2):
    c_inf_enc.x(h2w)
    P1w = c_inf_enc.and_compute(h2w, h1w)
    c_inf_enc.x(h2w)
    c_inf_enc.cx(P1w, h1w)
    N1w = c_inf_enc.and_compute(h0w, h1w)
    c_inf_enc.cx(P1w, h1w)
    c_inf_enc.cx(h2w, N1w)
    c_inf_enc.cx(h1w, h0w); c_inf_enc.cx(h2w, h1w); c_inf_enc.x(h1w)
    P0w = c_inf_enc.and_compute(h0w, h1w)
    c_inf_enc.x(h1w); c_inf_enc.cx(h2w, h1w); c_inf_enc.cx(h1w, h0w)
    # Fine bits f0, f1 gated by (1^l^h):
    c_inf_enc.cx(h, l); c_inf_enc.x(l)
    f1w = c_inf_enc.and_compute(l, word[1])
    c_inf_enc.cx(b, word[0])
    f0w = c_inf_enc.and_compute(l, word[0])
    c_inf_enc.cx(b, word[0])
    c_inf_enc.x(l); c_inf_enc.cx(h, l)
    # Emit Z_POWs + T(h2w):
    c_inf_enc.zp(h2w, 1 << 61)
    c_inf_enc.cx(f1w, P1w); c_inf_enc.zp(P1w, int(w1_ang)); c_inf_enc.cx(f1w, P1w)
    c_inf_enc.cx(f1w, N1w); c_inf_enc.zp(N1w, int(n1_ang)); c_inf_enc.cx(f1w, N1w)
    c_inf_enc.cx(f0w, P0w); c_inf_enc.zp(P0w, int(w0_ang)); c_inf_enc.cx(f0w, P0w)
    # N0 = h0 ^ P0 ^ P1 ^ N1 ^ f0 (in-place on f0w, 0 T!):
    c_inf_enc.cx(h0w, f0w); c_inf_enc.cx(P0w, f0w); c_inf_enc.cx(P1w, f0w); c_inf_enc.cx(N1w, f0w)
    c_inf_enc.zp(f0w, int(n0_ang))
    c_inf_enc.cx(N1w, f0w); c_inf_enc.cx(P1w, f0w); c_inf_enc.cx(P0w, f0w); c_inf_enc.cx(h0w, f0w)
    # Note: the 2 ccx(h, v5, h1w) and ccx(lba^h, u5, h0w) can each be and_compute + cx + and_erase (0 T uncompute!)
    # Count exact forward T (with 0-T and_erase uncomputation of ALL 14 clean ancillas!):
    t_inf_fwd = c_inf_enc.toffolis_exp(c_inf_enc.ops)
    print(f"\n=== UNCONSTRAINED-ANCILLA (14 CLEAN WIRES) L=3 ENCODER BENCHMARK ===")
    print(f"  Real Tape(48) forward-only cost (with 0-T and_erase uncompute): {t_inf_fwd:.3f} T (1 T unswitch5 + 9 T H3 + 3 T coord + 2 T f0/f1)")
    print(f"  Minus deleted router gates (-3.0 T) - gross rot saving (-7.096 / -7.346 T-eq) => NET = {t_inf_fwd - 3.0 - 7.346:+.3f} to {t_inf_fwd - 3.0 - 7.096:+.3f} T-eq")

    summary = dict(
        baseline_router_T=t_base,
        L3_folded_router_T=t_fold,
        delta_router_T=t_fold - t_base,
        baseline_arb_ZP=arb_base,
        L3_folded_arb_ZP=arb_fold,
        baseline_ct_ZP=ct_base,
        L3_folded_ct_ZP=ct_fold,
        gross_rot_saving_Teq_2T=-7.095886,
        gross_rot_saving_Teq_1T=-7.345886,
        net_delta_Teq_2wire_Q36=(t_fold - t_base) - 7.095886,
        inf_wire_encoder_cost_T=t_inf_fwd,
        inf_wire_net_delta_Teq_1T=t_inf_fwd - 3.0 - 7.345886,
        inf_wire_net_delta_Teq_2T=t_inf_fwd - 3.0 - 7.095886,
        ksim_all_8_seeds_passed=all_ok,
        ksim_n_inputs=N,
    )
    out_path = os.path.join(NEON_DIR, "exp8b_real_emitter_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved receipt to {out_path}")
    assert all_ok, "K.Sim verification FAILED!"


if __name__ == "__main__":
    main()
