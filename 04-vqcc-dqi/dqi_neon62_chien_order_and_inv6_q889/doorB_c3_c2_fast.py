#!/usr/bin/env python3
"""
Door B2c: Focused High-Priority Non-Norm inv6 Hunt:
  1. C_6 [6, 6, 6] (M=18) & [6, 3, 3, 6] (M=18) — immediately test M=18!
  2. C_3 (GF(4)^3 symmetry x->x^4): [3,3,3,3,3] (M=15), [3,3,3,3,3,1] (M=16), [3,3,3,3,3,3] (M=18)!
  3. C_2 (GF(8)^2 symmetry x->x^8): M=15, 16, 17 (known feasible at M=17 via inverse17!)
  4. Calibrate GF(32) inv5 (n=5, no subfields!) at M=8, 9, 10, 11!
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
def sq6(a): return mul6(a, a)
def inv6(a): return EXP6[(LOG6[a] * 62) % 63] if a else 0

def find_normal_basis():
    for th in range(1, 64):
        b = [th]
        for _ in range(5): b.append(sq6(b[-1]))
        rows = b[:]; rk = 0
        for bit in range(6):
            piv = next((r for r in range(rk, 6) if (rows[r] >> bit) & 1), None)
            if piv is not None:
                rows[rk], rows[piv] = rows[piv], rows[rk]
                for r in range(6):
                    if r != rk and ((rows[r] >> bit) & 1): rows[r] ^= rows[rk]
                rk += 1
        if rk == 6: return b
NB = find_normal_basis()
def xor_comb(basis, mask):
    v = 0
    for i, b in enumerate(basis):
        if (mask >> i) & 1: v ^= b
    return v
NB_TO_FIELD = [xor_comb(NB, c) for c in range(64)]
FIELD_TO_NB = [0] * 64
for c, e in enumerate(NB_TO_FIELD): FIELD_TO_NB[e] = c
def rot6(c, k): k %= 6; return ((c << k) | (c >> (6 - k))) & 63
INV_NB = [FIELD_TO_NB[inv6(NB_TO_FIELD[c])] for c in range(64)]

def solve_equiv(group_order, orbit_sizes, conflict_budget=400000):
    t0 = time.time()
    step = 6 // group_order
    M = sum(orbit_sizes)
    wire_g = [(i + step) % 6 for i in range(6)]
    orb_start = []; cur_w = 6
    for s in orbit_sizes:
        orb_start.append(cur_w)
        for j in range(s): wire_g.append(cur_w + ((j + 1) % s))
        cur_w += s
    def apply_g(w, p=1):
        for _ in range(p % group_order): w = wire_g[w]
        return w
    seen = set(); rep_xs = []
    for x in range(1, 64):
        if x in seen: continue
        rep_xs.append(x); y = x
        for _ in range(group_order): seen.add(y); y = rot6(y, step)
    vc_box = [0]
    def nv():
        vc_box[0] += 1; return vc_box[0]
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
                w2 = apply_g(w, s)
                cl.extend([[sw,-L[w],L[w2]],[sw,L[w],-L[w2]],[sw,-R[w],R[w2]],[sw,R[w],-R[w2]]])
                cl.extend([[-sw,-L[w],R[w2]],[-sw,L[w],-R[w2]],[-sw,-R[w],L[w2]],[-sw,R[w],-L[w2]]])
    uv = [[nv() for _ in range(6 + M)] for _ in range(step)]
    gate_L, gate_R = [], []
    for k, s in enumerate(orbit_sizes):
        nw = orb_start[k]
        for j in range(s):
            Lj = [None] * nw; Rj = [None] * nw
            for w in range(nw):
                wj = apply_g(w, j); Lj[wj] = av[k][w]; Rj[wj] = bv[k][w]
            gate_L.append(Lj); gate_R.append(Rj)
    out_U = [None] * 6
    for o0 in range(step):
        for r in range(group_order):
            o = (o0 + r * step) % 6; Uo = [None] * (6 + M)
            for w in range(6 + M): Uo[apply_g(w, r)] = uv[o0][w]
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
        y = INV_NB[x]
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
    s = Cadical195(bootstrap_with=cl)
    s.conf_budget(conflict_budget)
    st = s.solve_limited()
    dt = time.time() - t0
    gates_out = outs_out = None
    if st is True:
        mod = set(s.get_model())
        gates_out = [(sum((1 << w) for w, v in enumerate(gate_L[gi]) if v in mod),
                      sum((1 << w) for w, v in enumerate(gate_R[gi]) if v in mod)) for gi in range(M)]
        outs_out = [sum((1 << w) for w, v in enumerate(out_U[o]) if v in mod) for o in range(6)]
        for x in range(64):
            wv = [(x >> i) & 1 for i in range(6)]
            for lm, rm in gates_out:
                lv = sum(wv[j] for j in range(len(wv)) if (lm >> j) & 1) & 1
                rv = sum(wv[j] for j in range(len(wv)) if (rm >> j) & 1) & 1
                wv.append(lv & rv)
            got = sum(((sum(wv[j] for j in range(len(wv)) if (outs_out[o] >> j) & 1) & 1) << o) for o in range(6))
            assert got == INV_NB[x]
    s.delete()
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [C_{group_order} M={M:2d} orbs={str(orbit_sizes):26s}] reps={len(rep_xs):2d} -> {lbl:6s} ({dt:.2f}s)", flush=True)
    return st, gates_out, outs_out

found = []
print("=== 1. C_6 M=18 & C_3 M=15..18 & C_2 M=15..17 ===")
tests = [
    (6, [6, 6, 6], 500000),
    (6, [6, 3, 3, 6], 500000),
    (3, [3, 3, 3, 3, 3], 500000),
    (3, [3, 3, 3, 3, 3, 1], 500000),
    (3, [3, 3, 3, 3, 3, 3], 500000),
    (3, [3, 3, 1, 3, 3, 3], 500000),
    (2, [2, 2, 2, 1, 2, 2, 2, 2], 400000),
    (2, [2, 2, 2, 2, 2, 2, 2, 2], 400000),
    (2, [2, 2, 2, 1, 2, 2, 2, 2, 2], 400000),
]
for grp, orbs, bud in tests:
    st, g, o = solve_equiv(grp, orbs, bud)
    if st is True:
        found.append({"group": grp, "M": sum(orbs), "orbs": orbs, "gates": g, "outs": o})
        with open("doorB_c3c2_found.json", "w") as f:
            json.dump(found, f, indent=2)

print("\n=== 2. CALIBRATION: GF(32) inv5 (n=5, NO SUBFIELDS!) C_5 EQUIVARIANT (M=10) ===")
# Check GF(32) mod 0x25 (x^5 + x^2 + 1) with C_5 Frobenius symmetry!
E5 = [0] * 62; L5 = [-1] * 32; _v = 1
for _i in range(31):
    E5[_i] = _v; L5[_v] = _i; _v <<= 1
    if _v & 32: _v ^= 0x25
E5[31:] = E5[:31]
def mul5(a, b): return E5[L5[a] + L5[b]] if (a and b) else 0
def inv5(a): return E5[(L5[a] * 30) % 31] if a else 0
# Find normal basis of GF(32)
for th in range(1, 32):
    b = [th]
    for _ in range(4): b.append(mul5(b[-1], b[-1]))
    rows = b[:]; rk = 0
    for bit in range(5):
        piv = next((r for r in range(rk, 5) if (rows[r] >> bit) & 1), None)
        if piv is not None:
            rows[rk], rows[piv] = rows[piv], rows[rk]
            for r in range(5):
                if r != rk and ((rows[r] >> bit) & 1): rows[r] ^= rows[rk]
            rk += 1
    if rk == 5: NB5 = b; break
N5_TO_F = [xor_comb(NB5, c) for c in range(32)]
F_TO_N5 = [0] * 32
for c, e in enumerate(N5_TO_F): F_TO_N5[e] = c
INV5_NB = [F_TO_N5[inv5(N5_TO_F[c])] for c in range(32)]
def rot5(c, k): k %= 5; return ((c << k) | (c >> (5 - k))) & 31
for orbs5 in [[5, 5], [5, 1, 5], [5, 5, 5]]:
    t0 = time.time()
    M5 = sum(orbs5)
    wire_g = [(i + 1) % 5 for i in range(5)]
    orb_start = []; cur_w = 5
    for s in orbs5:
        orb_start.append(cur_w)
        for j in range(s): wire_g.append(cur_w + ((j + 1) % s))
        cur_w += s
    def ag5(w, p=1):
        for _ in range(p % 5): w = wire_g[w]
        return w
    seen = set(); rep5 = []
    for x in range(1, 32):
        if x in seen: continue
        rep5.append(x); y = x
        for _ in range(5): seen.add(y); y = rot5(y, 1)
    vc_box = [0]
    def nv():
        vc_box[0] += 1; return vc_box[0]
    cl = []
    def x2(a, b, o): cl.extend([[-a,-b,-o],[a,b,-o],[a,-b,o],[-a,b,o]])
    def a2(a, b, o): cl.extend([[-o,a],[-o,b],[-a,-b,o]])
    av, bv = [], []
    for k, s in enumerate(orbs5):
        nw = orb_start[k]
        L = [nv() for _ in range(nw)]; R = [nv() for _ in range(nw)]
        av.append(L); bv.append(R)
        if s < 5:
            sw = nv()
            for w in range(nw):
                w2 = ag5(w, s)
                cl.extend([[sw,-L[w],L[w2]],[sw,L[w],-L[w2]],[sw,-R[w],R[w2]],[sw,R[w],-R[w2]]])
                cl.extend([[-sw,-L[w],R[w2]],[-sw,L[w],-R[w2]],[-sw,-R[w],L[w2]],[-sw,R[w],-L[w2]]])
    uv = [nv() for _ in range(5 + M5)]
    gate_L, gate_R = [], []
    for k, s in enumerate(orbs5):
        nw = orb_start[k]
        for j in range(s):
            Lj = [None] * nw; Rj = [None] * nw
            for w in range(nw): wj = ag5(w, j); Lj[wj] = av[k][w]; Rj[wj] = bv[k][w]
            gate_L.append(Lj); gate_R.append(Rj)
    out_U = [[None] * (5 + M5) for _ in range(5)]
    for r in range(5):
        for w in range(5 + M5): out_U[r][ag5(w, r)] = uv[w]
    for x in rep5:
        x_bits = [(x >> i) & 1 for i in range(5)]
        gvals = []
        for gi in range(M5):
            nw = len(gate_L[gi])
            lt = [gate_L[gi][j] for j in range(5) if x_bits[j]]
            rt = [gate_R[gi][j] for j in range(5) if x_bits[j]]
            for w in range(5, nw):
                la = nv(); a2(gate_L[gi][w], gvals[w - 5], la); lt.append(la)
                rb = nv(); a2(gate_R[gi][w], gvals[w - 5], rb); rt.append(rb)
            cur = lt[0]
            for nx in lt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            lv = cur
            cur = rt[0]
            for nx in rt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            rv = cur
            gv = nv(); a2(lv, rv, gv); gvals.append(gv)
        y = INV5_NB[x]
        for o in range(5):
            ot = [out_U[o][j] for j in range(5) if x_bits[j]]
            for w in range(M5):
                ug = nv(); a2(out_U[o][5 + w], gvals[w], ug); ot.append(ug)
            tgt = (y >> o) & 1
            cur = ot[0]
            for nx in ot[1:-1]: oo = nv(); x2(cur, nx, oo); cur = oo
            last = ot[-1]
            if tgt: cl.extend([[cur, last], [-cur, -last]])
            else: cl.extend([[cur, -last], [-cur, last]])
    s = Cadical195(bootstrap_with=cl); s.conf_budget(300000); st = s.solve_limited(); dt = time.time() - t0; s.delete()
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [GF(32) C_5 M={M5:2d} orbs={str(orbs5):12s}] reps={len(rep5)} -> {lbl:6s} ({dt:.2f}s)", flush=True)
