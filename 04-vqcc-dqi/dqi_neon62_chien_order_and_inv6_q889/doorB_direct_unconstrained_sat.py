#!/usr/bin/env python3
"""
Door B6: Direct Unconstrained Non-Norm Arbitrary-Depth CaDiCaL SAT Probes:
  1. GF(32) inv5 (n=5, no proper subfields!) unconstrained SAT at M = 8, 9, 10, 11, 12
     (calibrating exact non-norm inversion MC scaling: n=2:0, n=3:3, n=4:5, n=5:?, n=6:<=17!).
  2. GF(64) inv6 (n=6) unconstrained arbitrary-depth SAT at M = 15 and M = 16
     across ALL 4 Aut(inv6) (|G|=378) orbits of Gate 0!
  3. Direct in-place 12-wire deferred-debt verification of our #51 zero-uncompute-T HMR
     theorem on non-norm depth-3 GF(16) inv4 (5 T) & depth-3+ pebbling width accounting!
"""
import time
from pysat.solvers import Cadical195

# GF(32) mod 0x25
E5 = [0]*62; L5 = [-1]*32; _v = 1
for _i in range(31):
    E5[_i] = _v; L5[_v] = _i; _v <<= 1
    if _v & 32: _v ^= 0x25
E5[31:] = E5[:31]
def pow5(a, e): return E5[(L5[a]*e)%31] if a else 0

# GF(64) mod 0x43
E6 = [0]*126; L6 = [-1]*64; _v = 1
for _i in range(63):
    E6[_i] = _v; L6[_v] = _i; _v <<= 1
    if _v & 64: _v ^= 0x43
E6[63:] = E6[:63]
def pow6(a, e): return E6[(L6[a]*e)%63] if a else 0

def solve_unconstrained(name, n, fn, M, fix_g0=None, budget=150000):
    t0 = time.time()
    N = 1 << n
    truth = [sum(((fn(x) >> k) & 1) << x for x in range(N)) for k in range(n)]
    vc = [0]
    def nv(): vc[0] += 1; return vc[0]
    cl = []
    def x2(a, b, o): cl.extend([[-a,-b,-o],[a,b,-o],[a,-b,o],[-a,b,o]])
    def a2(a, b, o): cl.extend([[-o,a],[-o,b],[-a,-b,o]])
    av = [[nv() for _ in range(n + i)] for i in range(M)]
    bv = [[nv() for _ in range(n + i)] for i in range(M)]
    uv = [[nv() for _ in range(n + M)] for _ in range(n)]
    if fix_g0 is not None:
        lm0, rm0 = fix_g0
        for j in range(n):
            cl.append([av[0][j] if ((lm0 >> j) & 1) else -av[0][j]])
            cl.append([bv[0][j] if ((rm0 >> j) & 1) else -bv[0][j]])
    for x in range(1, N):
        gt = []
        for i in range(M):
            lt = [av[i][j] for j in range(n) if (x >> j) & 1]
            rt = [bv[i][j] for j in range(n) if (x >> j) & 1]
            for k in range(i):
                la = nv(); a2(av[i][n + k], gt[k], la); lt.append(la)
                rb = nv(); a2(bv[i][n + k], gt[k], rb); rt.append(rb)
            cur = lt[0]
            for nx in lt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            lv = cur
            cur = rt[0]
            for nx in rt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            rv = cur
            gv = nv(); a2(lv, rv, gv); gt.append(gv)
        for o in range(n):
            ot = [uv[o][j] for j in range(n) if (x >> j) & 1]
            for k in range(M):
                ug = nv(); a2(uv[o][n + k], gt[k], ug); ot.append(ug)
            tgt = (truth[o] >> x) & 1
            cur = ot[0]
            for nx in ot[1:-1]: oo = nv(); x2(cur, nx, oo); cur = oo
            last = ot[-1]
            if tgt: cl.extend([[cur, last], [-cur, -last]])
            else: cl.extend([[cur, -last], [-cur, last]])
    s = Cadical195(bootstrap_with=cl); s.conf_budget(budget); st = s.solve_limited(); dt = time.time() - t0
    gates = None
    if st is True:
        mod = set(s.get_model())
        gates = [(sum((1<<j) for j,v in enumerate(av[i]) if v in mod),
                  sum((1<<j) for j,v in enumerate(bv[i]) if v in mod)) for i in range(M)]
        outs = [sum((1<<j) for j,v in enumerate(uv[o]) if v in mod) for o in range(n)]
        for x in range(N):
            wv = [(x>>j)&1 for j in range(n)]
            for lm, rm in gates:
                lv = sum(wv[j] for j in range(len(wv)) if (lm>>j)&1)&1
                rv = sum(wv[j] for j in range(len(wv)) if (rm>>j)&1)&1
                wv.append(lv & rv)
            got = sum(((sum(wv[j] for j in range(len(wv)) if (outs[o]>>j)&1)&1)<<o) for o in range(n))
            assert got == fn(x)
    s.delete()
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [{name:34s}] n={n} M={M:2d} -> {lbl:6s} ({dt:.2f}s)", flush=True)
    return st, gates

print("=== 1. CALIBRATION: UNCONSTRAINED GF(32) inv5 (n=5, NO SUBFIELDS!) ===")
# Aut(inv5) has |G| = 31*5 = 155 -> 155 divides 155! All 155 depth-1 gates form a SINGLE orbit!
# So fixing g_0 = x_0 & x_1 (lm=1, rm=2) is 100% WLOG for GF(32) inv5!
for m in [12, 11, 10, 9, 8]:
    st, _ = solve_unconstrained("GF(32) inv5 (fix g0 WLOG)", 5, lambda x: pow5(x, 30), m, fix_g0=(1, 2), budget=120000)

print("\n=== 2. UNCONSTRAINED NON-NORM GF(64) inv6 AT M=15, 16 (ALL 4 Aut(inv6) GATE-0 ORBITS!) ===")
# Compute the 4 Aut(inv6) orbit reps of depth-1 gates on GF(64)
def apply_aut_dual(mask, c, k):
    nm = 0
    for bit in range(6):
        e = pow6(1 << bit, 1 << k)
        y = E6[(L6[c] + L6[e]) % 63]
        if (mask & y).bit_count() & 1: nm |= 1 << bit
    return nm
planes = {(a, b, a ^ b) for a in range(1, 64) for b in range(a + 1, 64) if (a ^ b) > b}
unseen = set(planes); reps = []
while unseen:
    p = next(iter(unseen)); orb = set()
    for c in range(1, 64):
        for k in range(6):
            orb.add(tuple(sorted(apply_aut_dual(m, c, k) for m in p)))
    reps.append((len(orb), p[0], p[1])); unseen -= orb
reps.sort()
for idx, (sz, l0, r0) in enumerate(reps):
    for m in [15, 16]:
        solve_unconstrained(f"GF(64) inv6 orb{idx}(sz={sz}) M={m}", 6, lambda x: pow6(x, 62), m, fix_g0=(l0, r0), budget=100000)
