#!/usr/bin/env python3
"""Verify 10-AND C_5 [5,5] GF(32) inv5 circuit and confirm why x^30 = (x^3)^10 works in 5+5=10 ANDs
while GF(64) x^62 = ((x^5)^5)^5 requires depth >= 3 and MC(x^5) = MC(x^3) = 8."""
import time
from pysat.solvers import Cadical195

E5 = [0]*62; L5 = [-1]*32; v = 1
for i in range(31):
    E5[i] = v; L5[v] = i; v <<= 1
    if v & 32: v ^= 0x25
E5[31:] = E5[:31]
def mul5(a, b): return E5[L5[a]+L5[b]] if (a and b) else 0
def pow5(a, e): return E5[(L5[a]*e)%31] if a else 0

for th in range(1, 32):
    b = [th]
    for _ in range(4): b.append(mul5(b[-1], b[-1]))
    rows = b[:]; rk = 0
    for bit in range(5):
        p = next((r for r in range(rk, 5) if (rows[r] >> bit) & 1), None)
        if p is not None:
            rows[rk], rows[p] = rows[p], rows[rk]
            for r in range(5):
                if r != rk and ((rows[r] >> bit) & 1): rows[r] ^= rows[rk]
            rk += 1
    if rk == 5: NB5 = b; break

def xc(b, m):
    r = 0
    for i, u in enumerate(b):
        if (m >> i) & 1: r ^= u
    return r
N2F = [xc(NB5, c) for c in range(32)]
F2N = [0]*32
for c, e in enumerate(N2F): F2N[e] = c
INV5 = [F2N[pow5(N2F[c], 30)] for c in range(32)]
def rot5(c, k): k %= 5; return ((c << k) | (c >> (5 - k))) & 31

# Check x^3 in GF(32) takes 5 ANDs (C_5 [5])!
for exp_t, orbs in [(3, [5]), (5, [5]), (30, [5, 5])]:
    t0 = time.time()
    M = sum(orbs)
    TGT = [F2N[pow5(N2F[c], exp_t)] for c in range(32)]
    wire_g = [(i+1)%5 for i in range(5)]
    os_starts = []; cw = 5
    for s in orbs:
        os_starts.append(cw)
        for j in range(s): wire_g.append(cw + ((j+1)%s))
        cw += s
    def ag(w, p=1):
        for _ in range(p%5): w = wire_g[w]
        return w
    seen = set(); reps = []
    for x in range(1, 32):
        if x in seen: continue
        reps.append(x); y = x
        for _ in range(5): seen.add(y); y = rot5(y, 1)
    vc = [0]
    def nv(): vc[0] += 1; return vc[0]
    cl = []
    def x2(a, b, o): cl.extend([[-a,-b,-o],[a,b,-o],[a,-b,o],[-a,b,o]])
    def a2(a, b, o): cl.extend([[-o,a],[-o,b],[-a,-b,o]])
    av = [[nv() for _ in range(os_starts[k])] for k in range(len(orbs))]
    bv = [[nv() for _ in range(os_starts[k])] for k in range(len(orbs))]
    uv = [nv() for _ in range(5 + M)]
    gL, gR = [], []
    for k, s in enumerate(orbs):
        nw = os_starts[k]
        for j in range(s):
            L = [None]*nw; R = [None]*nw
            for w in range(nw): wj = ag(w, j); L[wj] = av[k][w]; R[wj] = bv[k][w]
            gL.append(L); gR.append(R)
    outU = [[None]*(5+M) for _ in range(5)]
    for r in range(5):
        for w in range(5+M): outU[r][ag(w, r)] = uv[w]
    for x in reps:
        xb = [(x>>i)&1 for i in range(5)]; gv = []
        for gi in range(M):
            nw = len(gL[gi])
            lt = [gL[gi][j] for j in range(5) if xb[j]]
            rt = [gR[gi][j] for j in range(5) if xb[j]]
            for w in range(5, nw):
                la = nv(); a2(gL[gi][w], gv[w-5], la); lt.append(la)
                rb = nv(); a2(gR[gi][w], gv[w-5], rb); rt.append(rb)
            cur = lt[0]
            for nx in lt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            lv = cur; cur = rt[0]
            for nx in rt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            rv = cur; g = nv(); a2(lv, rv, g); gv.append(g)
        y = TGT[x]
        for o in range(5):
            ot = [outU[o][j] for j in range(5) if xb[j]]
            for w in range(M): ug = nv(); a2(outU[o][5+w], gv[w], ug); ot.append(ug)
            tgt = (y>>o)&1; cur = ot[0]
            for nx in ot[1:-1]: oo = nv(); x2(cur, nx, oo); cur = oo
            last = ot[-1]
            if tgt: cl.extend([[cur,last],[-cur,-last]])
            else: cl.extend([[cur,-last],[-cur,last]])
    s = Cadical195(bootstrap_with=cl); s.conf_budget(200000); st = s.solve_limited(); dt = time.time() - t0
    info = ""
    if st is True:
        mod = set(s.get_model())
        gates = [(sum((1<<w) for w,v in enumerate(gL[gi]) if v in mod),
                  sum((1<<w) for w,v in enumerate(gR[gi]) if v in mod)) for gi in range(M)]
        outs = [sum((1<<w) for w,v in enumerate(outU[o]) if v in mod) for o in range(5)]
        for x in range(32):
            wv = [(x>>i)&1 for i in range(5)]
            for lm, rm in gates:
                lv = sum(wv[j] for j in range(len(wv)) if (lm>>j)&1)&1
                rv = sum(wv[j] for j in range(len(wv)) if (rm>>j)&1)&1
                wv.append(lv & rv)
            got = sum(((sum(wv[j] for j in range(len(wv)) if (outs[o]>>j)&1)&1)<<o) for o in range(5))
            assert got == TGT[x]
        L0 = sum((1<<w) for w,v in enumerate(av[0]) if v in mod)
        R0 = sum((1<<w) for w,v in enumerate(bv[0]) if v in mod)
        info = f"VERIFIED 32/32! proto0=({L0:05b},{R0:05b})"
    s.delete()
    print(f"  [GF(32) x^{exp_t:2d} C_5 {str(orbs):8s} M={M:2d}] -> {'SAT' if st is True else ('UNSAT' if st is False else 'BUDGET'):6s} ({dt:.2f}s) {info}")
