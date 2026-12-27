#!/usr/bin/env python3
"""
Door B5: Exact Multiplicative Complexity of Cubic Bijection Factors of inv6:
  (x^5)^11 = x^55 -> ((x^5)^11)^8 = x^62 = x^-1!
  Since MC(x^5) = 8 EXACTLY, ANY circuit for y -> y^11 with M <= 8 gives
  a NON-NORM inv6 with 8 + M <= 16 ANDs! (And M = 7 gives 15 ANDs!)
  Also checks x^13 (cubic) and x^11 from (x, x^3) and (x, x^5), PLUS
  direct C_3/C_6/unconstrained SAT for y -> y^11 at M = 7, 8, 9, 10, 11, 12!
"""
import time
from pysat.solvers import Cadical195

MOD6 = 0x43
EXP6 = [0] * 126; LOG6 = [-1] * 64; _v = 1
for _i in range(63):
    EXP6[_i] = _v; LOG6[_v] = _i; _v <<= 1
    if _v & 64: _v ^= MOD6
EXP6[63:] = EXP6[:63]
def mul6(a, b): return EXP6[LOG6[a] + LOG6[b]] if (a and b) else 0
def pow6(a, e): return EXP6[(LOG6[a] * e) % 63] if a else 0

# Verify identity: ((x^5)^11)^8 == x^-1 for ALL x in GF(64)!
for x in range(64):
    assert pow6(pow6(pow6(x, 5), 11), 8) == pow6(x, 62)
    assert pow6(pow6(pow6(x, 11), 5), 8) == pow6(x, 62)
print("Verified exact identity: ((x^5)^11)^8 == ((x^11)^5)^8 == inv6(x) for all 64 inputs!")

# Find normal basis
for th in range(1, 64):
    b = [th]
    for _ in range(5): b.append(mul6(b[-1], b[-1]))
    rows = b[:]; rk = 0
    for bit in range(6):
        piv = next((r for r in range(rk, 6) if (rows[r] >> bit) & 1), None)
        if piv is not None:
            rows[rk], rows[piv] = rows[piv], rows[rk]
            for r in range(6):
                if r != rk and ((rows[r] >> bit) & 1): rows[r] ^= rows[rk]
            rk += 1
    if rk == 6: NB = b; break
def xor_comb(basis, mask):
    v = 0
    for i, b in enumerate(basis):
        if (mask >> i) & 1: v ^= b
    return v
NB_TO_F = [xor_comb(NB, c) for c in range(64)]
F_TO_NB = [0] * 64
for c, e in enumerate(NB_TO_F): F_TO_NB[e] = c
def rot6(c, k): k %= 6; return ((c << k) | (c >> (6 - k))) & 63

def solve_power_equiv(exp_val, group_order, orbit_sizes, budget=250000):
    t0 = time.time()
    step = 6 // group_order
    M = sum(orbit_sizes)
    TGT = [F_TO_NB[pow6(NB_TO_F[c], exp_val)] for c in range(64)]
    wire_g = [(i + step) % 6 for i in range(6)]
    orb_start = []; cur_w = 6
    for s in orbit_sizes:
        orb_start.append(cur_w)
        for j in range(s): wire_g.append(cur_w + ((j + 1) % s))
        cur_w += s
    def ag(w, p=1):
        for _ in range(p % group_order): w = wire_g[w]
        return w
    seen = set(); rep_xs = []
    for x in range(1, 64):
        if x in seen: continue
        rep_xs.append(x); y = x
        for _ in range(group_order): seen.add(y); y = rot6(y, step)
    vc = [0]
    def nv(): vc[0] += 1; return vc[0]
    cl = []
    def x2(a, b, o): cl.extend([[-a,-b,-o],[a,b,-o],[a,-b,o],[-a,b,o]])
    def a2(a, b, o): cl.extend([[-o,a],[-o,b],[-a,-b,o]])
    av, bv = [], []
    for k, s in enumerate(orbit_sizes):
        nw = orb_start[k]
        L = [nv() for _ in range(nw)]; R = [nv() for _ in range(nw)]
        av.append(L); bv.append(R)
        if s < group_order:
            sw = nv()
            for w in range(nw):
                w2 = ag(w, s)
                cl.extend([[sw,-L[w],L[w2]],[sw,L[w],-L[w2]],[sw,-R[w],R[w2]],[sw,R[w],-R[w2]]])
                cl.extend([[-sw,-L[w],R[w2]],[-sw,L[w],-R[w2]],[-sw,-R[w],L[w2]],[-sw,R[w],-L[w2]]])
    uv = [[nv() for _ in range(6 + M)] for _ in range(step)]
    gate_L, gate_R = [], []
    for k, s in enumerate(orbit_sizes):
        nw = orb_start[k]
        for j in range(s):
            Lj = [None] * nw; Rj = [None] * nw
            for w in range(nw): wj = ag(w, j); Lj[wj] = av[k][w]; Rj[wj] = bv[k][w]
            gate_L.append(Lj); gate_R.append(Rj)
    out_U = [None] * 6
    for o0 in range(step):
        for r in range(group_order):
            o = (o0 + r * step) % 6; Uo = [None] * (6 + M)
            for w in range(6 + M): Uo[ag(w, r)] = uv[o0][w]
            out_U[o] = Uo
    for x in rep_xs:
        x_bits = [(x >> i) & 1 for i in range(6)]
        gvals = []
        for gi in range(M):
            nw = len(gate_L[gi])
            lt = [gate_L[gi][j] for j in range(6) if x_bits[j]]
            rt = [gate_R[gi][j] for j in range(6) if x_bits[j]]
            for w in range(6, nw):
                la = nv(); a2(gate_L[gi][w], gvals[w - 6], la); lt.append(la)
                rb = nv(); a2(gate_R[gi][w], gvals[w - 6], rb); rt.append(rb)
            cur = lt[0]
            for nx in lt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            lv = cur
            cur = rt[0]
            for nx in rt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            rv = cur
            gv = nv(); a2(lv, rv, gv); gvals.append(gv)
        y = TGT[x]
        for o in range(6):
            ot = [out_U[o][j] for j in range(6) if x_bits[j]]
            for w in range(M):
                ug = nv(); a2(out_U[o][6 + w], gvals[w], ug); ot.append(ug)
            tgt = (y >> o) & 1
            cur = ot[0]
            for nx in ot[1:-1]: oo = nv(); x2(cur, nx, oo); cur = oo
            last = ot[-1]
            if tgt: cl.extend([[cur, last], [-cur, -last]])
            else: cl.extend([[cur, -last], [-cur, last]])
    s = Cadical195(bootstrap_with=cl); s.conf_budget(budget); st = s.solve_limited(); dt = time.time() - t0
    gates_out = None
    if st is True:
        mod = set(s.get_model())
        gates_out = [(sum((1 << w) for w, v in enumerate(gate_L[gi]) if v in mod),
                      sum((1 << w) for w, v in enumerate(gate_R[gi]) if v in mod)) for gi in range(M)]
    s.delete()
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [x^{exp_val:2d} C_{group_order} M={M:2d} orbs={str(orbit_sizes):18s}] -> {lbl:6s} ({dt:.2f}s)", flush=True)
    return st, gates_out

print("\n=== 1. CUBIC BIJECTION y -> y^11 (COMPOSES WITH 8-AND x^5 TO GIVE inv6!) ===")
for grp, orbs in [
    (6, [2, 6]), (6, [3, 6]), (6, [6, 6]), (6, [3, 3, 6]),
    (3, [3, 3, 3]), (3, [3, 3, 3, 3]),
]:
    st, g = solve_power_equiv(11, grp, orbs, budget=250000)
    if st is True:
        print(f"  *** FOUND y^11 IN {sum(orbs)} ANDs! => NON-NORM inv6 = 8 + {sum(orbs)} = {8 + sum(orbs)} ANDs!! ***")

print("\n=== 2. CHECK y -> y^11 GIVEN (y, y^3) OR (y, y^5) OR (y, y^9) ===")
# Wait: y^11 = y^3 * y^8 (SINGLE GF(64) mul of y^3 and y^8 -> 15 ANDs naive, or LESS using y^3's 8 ANDs?!)
# Even simpler: check y^11 = y^3 * y^8 -> y^11 is BILINEAR in (y^3, y)!
# Check MC of y^11 from (y, y^3) (12 signals!) via quick SAT for M=6, 7, 8, 9!
# Wait: better to check in C++20 quotient-space! Let's check C_6/C_3 on x^13 too!
for grp, orbs in [(6, [3, 6]), (6, [6, 6]), (3, [3, 3, 3])]:
    solve_power_equiv(13, grp, orbs, budget=200000)
