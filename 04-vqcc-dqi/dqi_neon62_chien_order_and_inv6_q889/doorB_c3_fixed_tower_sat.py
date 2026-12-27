#!/usr/bin/env python3
"""
Door B11: C_3-Equivariant Depth-2/3 Final-Layer SAT on 12-wire (x, w, PROJ_C3) and 15-wire (x, w, raw_C3)!
Tests whether fixing the C_3-equivariant norm tower (raw[0..5] in 6 ANDs + inv3(N_3)=w in 3 ANDs = 9 ANDs)
admits a DEPTH-2/3 C_3-equivariant final layer of:
  - 6 ANDs ([3, 3] => 15 T total!)
  - 7 ANDs ([1, 3, 3] or [3, 1, 3] => 16 T total!)
  - 8 ANDs ([1, 1, 3, 3] or [3, 2, 3] => 17 T total!)
  - 9 ANDs ([3, 3, 3] => 18 T total!)
in BOTH 12-wire (x, w, PROJ_C3) AND 15-wire (x, w, raw_C3)!
"""
import time, json
from pysat.solvers import Cadical195

# GF(8) with x^3 + x + 1, normal basis of GF(8) over GF(2) for C_3!
def mul8(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a
        hi = a & 4; a = (a << 1) & 7
        if hi: a ^= 3
    return r
def sq8(a): return mul8(a, a)
def inv8(a):
    if not a: return 0
    a2 = sq8(a); a4 = sq8(a2)
    return mul8(a4, a2)

# Find normal basis of GF(8): [th, th^2, th^4]
for th in range(1, 8):
    b = [th, sq8(th), sq8(sq8(th))]
    if len({0, b[0], b[1], b[2], b[0]^b[1], b[0]^b[2], b[1]^b[2], b[0]^b[1]^b[2]}) == 8:
        NB3 = b; break

# Find GF(64) = GF(8)[h] / (h^2 + h + delta) with delta in GF(8) having Tr_8(delta)=1, AND fixed by sq8?
# Wait: delta = 1 has Tr_8(1) = 1 + 1 + 1 = 1! And 1^2 = 1!
# So h^2 + h + 1 = 0? Wait: x^2 + x + 1 is irreducible over GF(8) because Tr_8(1) = 1!
# Let's check! If h^2 + h + 1 = 0, then h^4 = (h+1)^2 = h^2 + 1 = h! So Frob^2 (x -> x^4) fixes h!!
# CHECK: (a + h b)^4 = a^4 + h^4 b^4 = a^4 + h b^4!
# YES!! With h^2 + h + 1 = 0 (delta = 1), C_3 (x -> x^4 = sq8^2 on both a and b!) acts PURELY by cyclic shift on a_nb and b_nb!
# And N_3(a + h b) = (a + h b)(a + (h+1)b) = a^2 + a*b + b^2!
# Wait: let's verify h^2 + h + 1 is irreducible over GF(8) (no root in GF(8)):
assert all((sq8(z) ^ z ^ 1) != 0 for z in range(8))

def nb3_to_f(m):
    r = 0
    for i in range(3):
        if (m >> i) & 1: r ^= NB3[i]
    return r
F3_TO_NB = [0]*8
for m in range(8): F3_TO_NB[nb3_to_f(m)] = m

def rot3(m, k=1):
    k %= 3
    return ((m << k) | (m >> (3 - k))) & 7

# Verify C_3 action on x = (a_nb, b_nb): rot3 shifts a_nb and b_nb by +1 (which is squaring in GF(8)!)
# Wait: squaring in GF(8) is a -> a^2, and (a + h b)^2 = a^2 + (h+1) b^2 = (a^2 + b^2) + h b^2 (not pure shift!),
# whereas (a + h b)^4 = a^4 + h b^4 = rot3(a, 2) + h rot3(b, 2)!
# Since rot3(-, 2) generates the EXACT same C_3 group as rot3(-, 1), let g(a, b) = (a^4, b^4) = (rot3(a,2), rot3(b,2))!
# Check: N_3(g(a,b)) = a^8 + a^4 b^4 + b^8 = (a^2 + ab + b^2)^4 = g(N_3(a,b))!
# And (a+hb)^{-1} = ((a+b)w) + h (bw), so g((a+hb)^{-1}) = g(a+hb)^{-1}!
def eval_all():
    X = []; W = []; INV = []; N3 = []
    for t in range(64):
        an = t & 7; bn = t >> 3
        a = nb3_to_f(an); b = nb3_to_f(bn)
        n = sq8(a) ^ mul8(a, b) ^ sq8(b)
        w = inv8(n)
        u = mul8(a ^ b, w); v = mul8(b, w)
        X.append(t)
        N3.append(F3_TO_NB[n])
        W.append(F3_TO_NB[w])
        INV.append(F3_TO_NB[u] | (F3_TO_NB[v] << 3))
    # Verify C_3 equivariance under rot3(an, 1), rot3(bn, 1):
    # Wait: rot3(an, 1) is a^2! Since (a^2, b^2) maps N = a^2+ab+b^2 to a^4+a^2b^2+b^4 = N^2 = rot3(N, 1),
    # and u = (a+b)w -> (a^2+b^2)w^2 = u^2 = rot3(u, 1), v = bw -> b^2w^2 = v^2 = rot3(v, 1)!
    # OH!! Even (a^2, b^2) = (rot3(an,1), rot3(bn,1)) commutes with N_3, W, AND INV!!
    for t in range(64):
        t2 = rot3(t & 7, 1) | (rot3(t >> 3, 1) << 3)
        assert W[t2] == rot3(W[t], 1)
        assert INV[t2] == (rot3(INV[t] & 7, 1) | (rot3(INV[t] >> 3, 1) << 3))
    return X, N3, W, INV

X, N3, W, INV = eval_all()

# Compute exact C_3-equivariant 6-gate raw basis for N_3(a,b) = a^2 + a*b + b^2!
# In normal basis NB3: a^2 is linear (just rot3(a,1)!), b^2 is linear (rot3(b,1)!),
# so ONLY a*b (bilinear 3x3 -> 3 in GF(8)!) is quadratic!
# Wait: a*b in GF(8) normal basis needs 6 ANDs! Let's find a C_3-equivariant 6-AND ([3,3]) circuit for a*b!
# Specifically: a_i & b_i (3 ANDs) + (a_i ^ a_{i+1}) & (b_i ^ b_{i+1}) (3 ANDs) = 6 ANDs!
# Let's check if raw0_i = a_i & b_i and raw1_i = (a_i ^ a_{i+1}) & (b_i ^ b_{i+1}) spans a*b (and hence N_3)!
def build_c3_raw(mL0, mR0, mL1, mR1):
    # Orbit 0: rot3(mL0, j) & rot3(mR0, j) for j=0,1,2
    # Orbit 1: rot3(mL1, j) & rot3(mR1, j) for j=0,1,2
    raw_tt = [0]*6
    for t in range(64):
        an = t & 7; bn = t >> 3
        for j in range(3):
            l0 = (rot3(mL0&7, j) & an).bit_count() ^ (rot3(mL0>>3, j) & bn).bit_count()
            r0 = (rot3(mR0&7, j) & an).bit_count() ^ (rot3(mR0>>3, j) & bn).bit_count()
            if (l0 & 1) & (r0 & 1): raw_tt[j] |= (1 << t)
            l1 = (rot3(mL1&7, j) & an).bit_count() ^ (rot3(mL1>>3, j) & bn).bit_count()
            r1 = (rot3(mR1&7, j) & an).bit_count() ^ (rot3(mR1>>3, j) & bn).bit_count()
            if (l1 & 1) & (r1 & 1): raw_tt[3 + j] |= (1 << t)
    return raw_tt

# Standard Karatsuba/normal-basis GF(8) mult: (a_0, b_0) and (a_0^a_1, b_0^b_1)
# In 6-bit mask (a=bits 0..2, b=bits 3..5): a_0=1, b_0=8, a_0^a_1=3, b_0^b_1=24
raw_tt = build_c3_raw(1, 8, 3, 24)
# Verify N_3 is in span(x, raw_tt)!
x_tt = [sum(((t >> i) & 1) << t for t in range(64)) for i in range(6)]
n3_tt = [sum(((N3[t] >> i) & 1) << t for t in range(64)) for i in range(3)]
def in_span(vec, basis):
    rows = []
    for v in basis:
        w = v
        for b, r in rows:
            if (w >> b) & 1: w ^= r
        if w: rows.append(((w & -w).bit_length() - 1, w))
    w = vec
    for b, r in rows:
        if (w >> b) & 1: w ^= r
    return w == 0
assert all(in_span(v, x_tt + raw_tt) for v in n3_tt), "Standard C3 raw doesn't span N3!"
print("Verified C_3 6-AND raw spans N_3! (a_i & b_i, (a_i^a_{i+1}) & (b_i^b_{i+1}))")

# Also build C_3-equivariant PROJ_3 (orbit of size 3): raw[0..2] (3 bits) + linear combo of N_3!
# Wait: there are 8 C_3-equivariant 3-bit complements of N_3 inside span(raw):
# Actually raw[0..2] is already independent of N_3? Let's check!
# Find a C_3-equivariant 3-bit complement PROJ of N_3 inside span(raw_tt)!
def rk(vs):
    rows = []
    for v in vs:
        w = v
        for b, r in rows:
            if (w >> b) & 1: w ^= r
        if w: rows.append(((w & -w).bit_length() - 1, w))
    return len(rows)

proj_tt = None
for m0 in range(8):
    for m1 in range(8):
        if m0 == 0 and m1 == 0: continue
        cand = []
        for j in range(3):
            v = 0
            for i in range(3):
                if (m0 >> i) & 1: v ^= raw_tt[(i + j) % 3]
                if (m1 >> i) & 1: v ^= raw_tt[3 + ((i + j) % 3)]
            cand.append(v)
        if rk(x_tt + n3_tt + cand) == 12:
            proj_tt = cand; break
    if proj_tt: break
assert proj_tt is not None, "No C_3-equivariant PROJ complement found!"
print(f"Verified (x, N_3, proj_tt) has full rank 12! (m0={m0}, m1={m1})")

# Reps of GF(64)* under C_3 (21 reps)
seen = set(); REPS = []
for t in range(1, 64):
    if t in seen: continue
    REPS.append(t); y = t
    for _ in range(3):
        seen.add(y); y = rot3(y & 7, 1) | (rot3(y >> 3, 1) << 3)
assert len(REPS) == 23

def solve_c3_tail(init_tt, init_orbs, tail_orbs, budget=80000):
    """init_tt: truth tables of fixed initial wires (grouped into C_3 orbits of sizes in init_orbs).
    tail_orbs: list of orbit sizes (1 or 3) for depth-arbitrary C_3 gates.
    Outputs are 2 C_3 orbits of size 3: INV[0..2] (u) and INV[3..5] (v)."""
    t0 = time.time()
    n_init = len(init_tt)
    wire_g = []
    cw = 0
    for s in init_orbs:
        for j in range(s): wire_g.append(cw + ((j + 1) % s))
        cw += s
    assert cw == n_init
    orb_start = []
    for s in tail_orbs:
        orb_start.append(cw)
        for j in range(s): wire_g.append(cw + ((j + 1) % s))
        cw += s
    def ag(w, p=1):
        for _ in range(p % 3): w = wire_g[w]
        return w

    init_vals = [[(tt >> t) & 1 for tt in init_tt] for t in REPS]
    M_tail = sum(tail_orbs)

    vc = [0]
    def nv(): vc[0] += 1; return vc[0]
    cl = []
    def x2(a, b, o): cl.extend([[-a,-b,-o],[a,b,-o],[a,-b,o],[-a,b,o]])
    def a2(a, b, o): cl.extend([[-o,a],[-o,b],[-a,-b,o]])

    av, bv = [], []
    for k, s in enumerate(tail_orbs):
        nw = orb_start[k]
        L = [nv() for _ in range(nw)]; R = [nv() for _ in range(nw)]
        av.append(L); bv.append(R)
        if s == 1:
            # C_3-invariant gate: cannot swap L<->R with order 3 (2 doesn't divide 3), so L and R must EACH be C_3-invariant!
            for w in range(nw):
                w2 = ag(w, 1)
                if w2 != w:
                    cl.extend([[-L[w], L[w2]], [L[w], -L[w2]], [-R[w], R[w2]], [R[w], -R[w2]]])
    uv0 = [nv() for _ in range(cw)] # prototype for u_0 = INV bit 0
    uv1 = [nv() for _ in range(cw)] # prototype for v_0 = INV bit 3

    gL, gR = [], []
    for k, s in enumerate(tail_orbs):
        nw = orb_start[k]
        for j in range(s):
            Lj = [None]*nw; Rj = [None]*nw
            for w in range(nw): wj = ag(w, j); Lj[wj] = av[k][w]; Rj[wj] = bv[k][w]
            gL.append(Lj); gR.append(Rj)
    outU = [[None]*cw for _ in range(6)]
    for j in range(3):
        for w in range(cw):
            outU[j][ag(w, j)] = uv0[w]
            outU[3 + j][ag(w, j)] = uv1[w]

    for ridx, t in enumerate(REPS):
        fv = init_vals[ridx]
        gv = []
        for gi in range(M_tail):
            nw = len(gL[gi])
            lt = [gL[gi][j] for j in range(n_init) if fv[j]]
            rt = [gR[gi][j] for j in range(n_init) if fv[j]]
            for w in range(n_init, nw):
                la = nv(); a2(gL[gi][w], gv[w - n_init], la); lt.append(la)
                rb = nv(); a2(gR[gi][w], gv[w - n_init], rb); rt.append(rb)
            cur = lt[0]
            for nx in lt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            lv = cur; cur = rt[0]
            for nx in rt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            rv = cur; g = nv(); a2(lv, rv, g); gv.append(g)
        y = INV[t]
        for o in range(6):
            ot = [outU[o][j] for j in range(n_init) if fv[j]]
            for w in range(M_tail):
                ug = nv(); a2(outU[o][n_init + w], gv[w], ug); ot.append(ug)
            tgt = (y >> o) & 1; cur = ot[0]
            for nx in ot[1:-1]: oo = nv(); x2(cur, nx, oo); cur = oo
            last = ot[-1]
            if tgt: cl.extend([[cur,last],[-cur,-last]])
            else: cl.extend([[cur,-last],[-cur,last]])

    s = Cadical195(bootstrap_with=cl); s.conf_budget(budget); st = s.solve_limited(); dt = time.time() - t0
    wit = None
    if st is True:
        mod = set(s.get_model())
        gates = []
        for gi in range(M_tail):
            lm = sum((1 << w) for w, v in enumerate(gL[gi]) if v in mod)
            rm = sum((1 << w) for w, v in enumerate(gR[gi]) if v in mod)
            gates.append((lm, rm))
        outs = [sum((1 << w) for w, v in enumerate(outU[o]) if v in mod) for o in range(6)]
        # Verify on ALL 64 inputs!
        for t in range(64):
            wv = [(tt >> t) & 1 for tt in init_tt]
            for lm, rm in gates:
                lv = sum(wv[j] for j in range(len(wv)) if (lm >> j) & 1) & 1
                rv = sum(wv[j] for j in range(len(wv)) if (rm >> j) & 1) & 1
                wv.append(lv & rv)
            got = sum(((sum(wv[j] for j in range(len(wv)) if (outs[o] >> j) & 1) & 1) << o) for o in range(6))
            assert got == INV[t]
        wit = {"M_tot": 9 + M_tail, "tail_orbs": tail_orbs, "gates": gates, "outs": outs}
    s.delete()
    return st, dt, wit

w_tt = [sum(((W[t] >> i) & 1) << t for t in range(64)) for i in range(3)]

print("\n=== 1. C_3 FINAL LAYER ON 12-WIRE (x, w, proj_C3) ===")
init12 = x_tt + w_tt + proj_tt
for name, torbs, bud in [
    ("12w M=15 [3,3]", [3, 3], 100000),
    ("12w M=16 [1,3,3]", [1, 3, 3], 100000),
    ("12w M=17 [1,1,3,3]", [1, 1, 3, 3], 100000),
    ("12w M=18 [3,3,3]", [3, 3, 3], 150000),
]:
    st, dt, wit = solve_c3_tail(init12, [3, 3, 3, 3], torbs, budget=bud)
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [{name:20s}] -> {lbl:6s} ({dt:.2f}s)", flush=True)
    if wit:
        with open("doorB_c3_tower_found.json", "w") as f: json.dump(wit, f, indent=2)

print("\n=== 2. C_3 FINAL LAYER ON 15-WIRE (x, w, raw[0..5]) (UPPER BOUND) ===")
init15 = x_tt + w_tt + raw_tt
for name, torbs, bud in [
    ("15w M=15 [3,3]", [3, 3], 100000),
    ("15w M=16 [1,3,3]", [1, 3, 3], 100000),
    ("15w M=17 [1,1,3,3]", [1, 1, 3, 3], 100000),
    ("15w M=18 [3,3,3]", [3, 3, 3], 150000),
]:
    st, dt, wit = solve_c3_tail(init15, [3, 3, 3, 3, 3], torbs, budget=bud)
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [{name:20s}] -> {lbl:6s} ({dt:.2f}s)", flush=True)
    if wit:
        with open("doorB_c3_tower_found15.json", "w") as f: json.dump(wit, f, indent=2)

print("\n=== 3. C_3 FINAL LAYER ON 9-WIRE (x, w) ONLY (NO PROJ) ===")
init9 = x_tt + w_tt
for name, torbs, bud in [
    ("9w M=15 [3,3]", [3, 3], 100000),
    ("9w M=18 [3,3,3]", [3, 3, 3], 150000),
]:
    st, dt, wit = solve_c3_tail(init9, [3, 3, 3], torbs, budget=bud)
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [{name:20s}] -> {lbl:6s} ({dt:.2f}s)", flush=True)
    if wit:
        with open("doorB_c3_tower_found9.json", "w") as f: json.dump(wit, f, indent=2)
