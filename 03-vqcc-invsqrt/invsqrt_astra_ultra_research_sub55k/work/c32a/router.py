# SPDX-License-Identifier: Apache-2.0
"""Four residues of k, streamed in pairs with the original parity lines retained."""
from core import *
from lanes import pair,step
from contextlib import contextmanager

def observable(y,k):
    w=y<<k
    for j in range(10):
        w|=(((y>>((j&~3)+((j-k)&3)))&1)&(k>j)).astype(np.int64)<<j
    for r in (0,1):
        p=(k+3-r)>>2
        for g in (1,2):
            j=4*g+r
            alt=((y>>((r-k)&3))&1) if g==1 else ((y>>23)&1)
            w=np.where(p==3,(w&~(1<<j))|(alt<<j),w)
    # Complement the lowest cyclic copy when the next low scale bit
    # is one. This changes a phase feature and requires a fresh LP.
    # Position zero is tapped directly at the final MAIN decision.
    kc=np.minimum(k,7)
    a=(y&1)^((kc>>0)&1)^((kc>>1)&1)
    return (w&~1)|a

def xor_prod3_dirty(c, a, b, d, tgt, dw):
    c.ccx(dw, d, tgt)
    c.ccx(a, b, dw)
    c.ccx(dw, d, tgt)
    c.ccx(a, b, dw)


def route(c, F, word, coeff, profile=None):
    l3_info=coeff["l3"]
    assert len(c.free) == 2 and len(word) == 25
    phase_slots = set(c.free + word[:2])
    a, b, l, h = F
    used = set(word) | set(F) | set(c.free)
    dirty = [q for q in range(36) if q not in used]
    assert len(dirty) >= 2
    dw, dw2 = dirty[0], dirty[1]

    def phase_mid(t, j):
        if j == 35: c.z(t); return
        if j == 34: c.zp(t, 1 << 62); return
        if j == 33: c.zp(t, 1 << 61); return
        if j in (0, 1, 30, 31, 32): return
        if t not in phase_slots:
            w = c.alloc()[0]; assert w in phase_slots
            c.cx(t, w); phase_mid(w, j); c.cx(t, w); c.free_([w])
            return
        c.zp(t, l3_info["ang_mid"][j - 2])

    def first(hi):
        if hi: c.x(b)
        for i in range(0, 24, 4):
            u, v, x, y = word[i:i+4]
            c.cx(u, x); c.cx(v, y)
            c.ccx(b, x, u)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            c.cswap(a, u, v)
        if hi: c.x(b)

    def switch():
        for i in range(0, 24, 4):
            u, v, x, y = word[i:i+4]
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
                    c.z(tl, m); c.cz(tl, q, m)
                    c.and_erase(t, l, tl)
                else:
                    c.ccx(t, l, h)
            c.cx(t, l)
            if keep: carry = t
            else: c.and_erase(*ab, t)
        if r == 3 and hasattr(c, "sat_phase"): c.z(h, c.sat_phase)

    def parts(g, D):
        def xor(L):
            v = set()
            for u in L:
                if u is not None: v.symmetric_difference_update([u])
            return sorted(v)
        ans = []
        for ctl, v in [(None, xor([D[0]])), (l, xor([D[0], D[1]])), (h, xor([D[0], D[2]]))]:
            if v: ans.append((ctl, v))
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
        if j in (0, 1, 30, 31, 32): return
        if len(ops) == 1 and ops[0][0] is None and len(ops[0][1]) == 1:
            phase_mid(ops[0][1][0], j); return
        if j == 35:
            for ctl, vs in ops:
                for v in vs:
                    if ctl is None: c.z(v)
                    else: c.cz(ctl, v)
            return
        if j == 34 and len(ops) == 1:
            ctl, (v,) = ops[0]
            c.zp(ctl, 1 << 61); c.zp(v, 1 << 61)
            c.cx(ctl, v); c.zp(v, -(1 << 61)); c.cx(ctl, v)
            return
        t = c.alloc()[0]; apply(t, ops)
        phase_mid(t, j); m = c.hmr(t); apply(t, ops, m)
        c.free_([t])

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
                mux(4 * g + r, parts(g, D))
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
        def emit_g6_only(J):
            d4, d5 = select(4, 0), select(5, 0)
            lin_h = [a, b] if r == 2 else []
            lin_j = [b, a] if r == 2 else [b]
            s = c.alloc()[0]
            c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
            c.cx(s, J)
            for w in lin_h: c.cx(w, d4)
            c.ccx(h, d4, J)
            for w in lin_h: c.cx(w, d4)
            phase_mid(J, 24 + r)
            m1 = c.hmr(J); m2 = c.hmr(s)
            c.free_([J, s])
            _linear(r, J, m1)
            c.cz(l, d5, m1); c.cz(h, d4, m1)
            for w in lin_h: c.cz(h, w, m1)
            for w in lin_j:
                c.cz(l, w, m1); c.cz(l, w, m2)
            c.cz(l, d5, m2)
            return m1, m2

        if r == 3:
            run_lane()
            J = term_enter(3)
            m1, m2 = emit_g6_only(J)
            term_exit(3, m1, keep=True, m2=m2)
        elif r == 2:
            J = term_enter(2)
            m1, m2 = emit_g6_only(J)
            run_lane()
            term_exit(2, m1, keep=True, m2=m2)
        elif r == 1:
            J = term_enter(1)
            d4, d5 = select(4, 0), select(5, 0)
            s = c.alloc()[0]
            c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
            c.cx(s, J)
            c.cx(h, l); c.ccx(l, d5, s); c.cx(h, l)
            phase_mid(s, 29)
            m2 = c.hmr(s); c.free_([s])
            mux(25, [(None, [J]), (h, [J, d4])])
            m1 = c.hmr(J); c.free_([J])
            _linear(1, J, m1)
            c.cz(l, d5, m1); c.cz(h, d5, m2)
            for bit in (m1, m2):
                c.z(l, bit); c.cz(l, b, bit)
            run_lane()
            term_exit(1, m1, keep=True, m2=m2)
        else:
            d = [select(g, 0) for g in range(6)]
            for i in range(5, 0, -1): c.cswap(l, d[i], d[i - 1])
            phase_mid(d[1], 4)
            for g in range(2, 6):
                mux(4 * g, [(None, [d[g]]), (h, [d[g], d[g - 2]])])
            J = term_enter(0)
            mux(28, [(l, [J]), (h, [d[5]])])
            s = c.alloc()[0]
            c.cx(d[0], J); c.ccx(l, J, s); c.cx(d[0], J)
            c.cx(s, J)
            m2 = c.hmr(s); c.free_([s])

            t_enc_start = c.toffolis_exp()
            # 1) z = h & J (1.0 T):
            s1 = c.and_compute(h, J)
            c.zp(s1, 1 << 61)
            c.and_erase(h, J, s1)
            # 2) N1 = word[1] ^ (h & (J ^ word[1])) (1.0 T):
            s1 = c.alloc()[0]
            c.cx(word[1], J); c.and_compute(h, J, s1); c.cx(word[1], J)
            c.cx(word[1], s1); c.zp(s1, l3_info["ang_B1"]); c.cx(word[1], s1)
            c.cx(word[1], J); c.and_erase(h, J, s1); c.cx(word[1], J)
            t_enc_zn1 = c.toffolis_exp() - t_enc_start

            mux(24, [(None, [J]), (h, [J, d[4]])])
            m = c.hmr(J); c.free_([J])
            _linear(0, J, m)
            for bit in (m2, m):
                c.cz(l, d[0], bit)
                c.z(l, bit); c.cz(l, a, bit); c.cz(l, b, bit)
            for i in range(1, 6): c.cswap(l, d[i], d[i - 1])

            t_enc_rest_start = c.toffolis_exp()
            u20, v20, x20, y20 = word[20:24]
            c.cx(y20, v20); c.cx(x20, u20)
            c.cx(u20, v20); c.cx(x20, y20)
            c.ccx(a, y20, u20)
            c.cx(x20, y20); c.cx(u20, v20)
            c.cx(u20, y20); c.cswap(l, word[24], y20); c.cx(u20, y20)
            c.cswap(b, v20, word[24])
            yb, ynb = v20, word[24]
            # Fetch the two low phases from the same boundary. Unswitch
            # only the first pair around F0. P1 uses the switched F1.
            def read0():
                c.cswap(a,word[0],word[1])
                c.ccx(b,word[2],word[0])
                c.xor(word[0],a,b)
            def unread0():
                c.xor(word[0],a,b)
                c.ccx(b,word[2],word[0])
                c.cswap(a,word[0],word[1])
            read0()
            c.cx(b,a); c.cx(l,a)
            e=a
            S,T=c.alloc(2)
            # S = Z + e b = b + (1+e)(1+b)Q. T is temporary.
            c.x(e);c.x(b)
            c.and_compute(e,b,T)
            c.x(b);c.x(e)
            c.ccx(T,ynb,S);c.cx(b,S)
            c.x(e);c.x(b);c.and_erase(e,b,T,free=False);c.x(b);c.x(e)
            # P0 = U + e(1+U+b) + S V.
            c.cx(u20,T)
            c.xor(u20,ONE,b)
            c.ccx(e,u20,T)
            c.xor(u20,ONE,b)
            c.ccx(S,yb,T)
            def emit_low(low,angle):
                c.cswap(h,low,T)
                c.zp(low,angle)
                c.cswap(h,low,T)
            emit_low(word[0],l3_info['ang_A0'])
            m0=c.hmr(T)
            c.z(u20,m0);c.z(e,m0);c.cz(e,u20,m0);c.cz(e,b,m0);c.cz(S,yb,m0)
            c.ccx(e,b,S)
            # S=Z. N0 = V + e(V+b) + Z + Z U V.
            c.xor(T,yb,S);c.cx(b,yb);c.ccx(e,yb,T);c.cx(b,yb)
            xor_prod3_dirty(c,S,u20,yb,T,dw)
            emit_low(word[0],l3_info['ang_B0'])
            c.cx(l,a);c.cx(b,a)
            unread0()
            c.cx(l,a);c.cx(b,a)
            c.cx(S,T);c.ccx(S,yb,T)
            emit_low(word[1],l3_info['ang_A1'])
            m1=c.hmr(T)
            c.z(yb,m1);c.cz(e,yb,m1);c.cz(e,b,m1)
            c.cz(S,yb,m1);c.ccz(S,u20,yb,m1)
            m2a=c.hmr(S)
            c.x(e);c.x(b);c.x(ynb)
            c.z(e,m2a);c.ccz(e,b,ynb,m2a)
            c.x(ynb);c.x(b);c.x(e)
            c.free_([S,T])
            c.cx(l,a);c.cx(b,a)
            c.cswap(b, v20, word[24])
            c.cx(u20, y20); c.cswap(l, word[24], y20); c.cx(u20, y20)
            t_enc_rest = c.toffolis_exp() - t_enc_rest_start
            c.l3_enc_breakdown = {"z_N1_T": t_enc_zn1, "P0_N0_P1_T": t_enc_rest, "total_enc_T": t_enc_zn1 + t_enc_rest}

            term_exit(0, m, keep=False, m2=m2)

    c.x(l); c.cx(l, h)
    c.x(b)
    u, v, x, y = word[20:24]
    c.cswap(a, u, v)
    c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
    c.ccx(b, x, u)
    c.cx(v, y); c.cx(u, x)
    c.x(b)
    for i in range(16, -1, -4):
        u, v, x, y = word[i:i+4]
        c.cswap(a, u, v)
        c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
        c.ccx(b, x, u)
        c.cx(v, y); c.cx(u, x)

def settle_seven(c,t):
    """Repay the first cofactor on the k=7 branch only.
    At k=7 the first permutation is (u,v,x,y) -> (y,u,x+u,y+v).
    Pull both factors back through that permutation and use a guarded CCZ.
    """
    from logic import factors,evaluate
    wires,q1,m=c.seven_debt
    lin,pairs=factors(q1[1])
    assert len(pairs)==1
    def pull(form):
        v=set()
        for i in form:
            if i>=24 or i<0:v.symmetric_difference_update([i]);continue
            base=i&~3
            col=((1,),(0,3),(1,2),(0,))[i&3]
            v.symmetric_difference_update(base+j for j in col)
        return sorted(v)
    for i in pull(lin):
        if i<0:c.z(t,m)
        else:c.cz(t,wires[i],m)
    A,B=pairs[0]
    evaluate(c,wires,pull(A),pull(B),lambda a,b:c.ccz(t,a,b,cond=m))
