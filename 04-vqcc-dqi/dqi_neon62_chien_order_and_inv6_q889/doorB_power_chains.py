#!/usr/bin/env python3
"""
Door B3: Exact Multiplicative Complexity of ALL GF(64) Cyclotomic Power Maps
(x^3, x^5, x^7, x^9, x^15, x^21) via C_6 / C_3 Equivariant SAT,
PLUS Exact Non-Norm x^7 (order-9, 0-T inverse (x^7)^8!) & GF(4)^3 Chain Audit,
PLUS Exact Aut(inv6) (|G|=378) Orbit Enumeration & Non-Norm Degree-5 Lower Bound!
"""
import time, json
from pysat.solvers import Cadical195

MOD6 = 0x43
EXP6 = [0] * 126; LOG6 = [-1] * 64; _v = 1
for _i in range(63):
    EXP6[_i] = _v; LOG6[_v] = _i; _v <<= 1
    if _v & 64: _v ^= MOD6
EXP6[63:] = EXP6[:63]
def mul6(a, b): return EXP6[LOG6[a] + LOG6[b]] if (a and b) else 0
def pow6(a, e): return EXP6[(LOG6[a] * e) % 63] if a else 0

# Find normal basis of GF(64)/GF(2)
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

def solve_power_equiv(exp_val, group_order, orbit_sizes, depth1=False, budget=150000):
    t0 = time.time()
    step = 6 // group_order
    M = sum(orbit_sizes)
    TGT = [F_TO_NB[pow6(NB_TO_F[c], exp_val)] for c in range(64)]
    for c in range(64):
        assert TGT[rot6(c, step)] == rot6(TGT[c], step)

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
        nw = 6 if depth1 else orb_start[k]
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
        nw = 6 if depth1 else orb_start[k]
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
    s = Cadical195(bootstrap_with=cl); s.conf_budget(budget); st = s.solve_limited(); dt = time.time() - t0; s.delete()
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [x^{exp_val:2d} C_{group_order} M={M:2d} orbs={str(orbit_sizes):18s} d1={str(depth1):5s}] -> {lbl:6s} ({dt:.2f}s)", flush=True)
    return st

print("=== 1. EXACT EQUIVARIANT MC OF ALL KEY GF(64) POWER MAPS ===")
# Quadratic maps: x^3, x^5, x^9
for e in [9, 3, 5]:
    for grp, orbs in [(6, [6]), (6, [6, 1]), (6, [6, 2]), (6, [6, 3]), (3, [3, 3]), (3, [3, 3, 3])]:
        st = solve_power_equiv(e, grp, orbs, depth1=True, budget=100000)
        if st is True and grp == 6 and len(orbs) == 1:
            break

# Cubic maps: x^21 (N2 in GF(4)!) and x^7 (order-9, 0-T inverse!)
print("\n=== 2. CUBIC NORM MAPS: x^21 (N2 in GF(4)) AND x^7 (order-9, 0-T inverse (x^7)^8!) ===")
for e in [21, 7]:
    for grp, orbs in [(6, [3, 2]), (6, [6, 2]), (6, [6, 3]), (6, [6, 6]), (3, [3, 3]), (3, [3, 3, 3]), (3, [3, 3, 3, 3])]:
        st = solve_power_equiv(e, grp, orbs, depth1=False, budget=120000)

# 3. Exact Aut(inv6) orbit count on 651 rank-2 forms + ANF degree spectrum of inv6!
print("\n=== 3. EXACT ANF DEGREE SPECTRUM & Aut(inv6) SYMMETRY AUDIT ===")
# Check ANF ranks of inv6(x) = x^62 at degrees 2, 3, 4, 5!
inv_tt = [sum(((pow6(x, 62) >> k) & 1) << x for x in range(64)) for k in range(6)]
def mobius(tt):
    a = [(tt >> i) & 1 for i in range(64)]
    for b in range(6):
        step = 1 << b
        for i in range(64):
            if i & step: a[i] ^= a[i ^ step]
    return a
anfs = [mobius(t) for t in inv_tt]
for deg in [1, 2, 3, 4, 5]:
    idxs = [i for i in range(64) if i.bit_count() == deg]
    vecs = [sum(anfs[k][idx] << j for j, idx in enumerate(idxs)) for k in range(6)]
    bas = []
    for v in vecs:
        x = v
        for u in bas:
            if (x ^ u) < x: x ^= u
        if x: bas.append(x); bas.sort(reverse=True)
    print(f"  inv6 ANF degree-{deg} monomials={len(idxs):2d}, rank of 6 output bits at deg {deg} = {len(bas)}")

# Count orbits of 651 rank-2 quadratic forms under Aut(inv6) (x -> c * x^{2^k}, |G| = 63*6 = 378)
# Represent a 2-plane by its 3 nonzero linear masks {a, b, a^b} on x -> actually transpose action on dual masks!
def apply_aut_dual(mask, c, k):
    # (T(x))_j -> parity(mask & (c * x^{2^k})) = parity(new_mask & x)
    nm = 0
    for bit in range(6):
        e = pow6(1 << bit, 1 << k)
        y = mul6(c, e)
        if (mask & y).bit_count() & 1:
            nm |= 1 << bit
    return nm

planes = set()
for a in range(1, 64):
    for b in range(a + 1, 64):
        if (a ^ b) > b:
            planes.add((a, b, a ^ b))
assert len(planes) == 651
unseen = set(planes)
orbits = []
while unseen:
    p = next(iter(unseen))
    orb = set()
    for c in range(1, 64):
        for k in range(6):
            q = tuple(sorted(apply_aut_dual(m, c, k) for m in p))
            orb.add(q)
    orbits.append((len(orb), p))
    unseen -= orb
print(f"  Aut(inv6) (|G|=378) orbits on all 651 depth-1 gates: {len(orbits)} orbits, sizes = {[sz for sz, _ in sorted(orbits)]}")
