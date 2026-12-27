#!/usr/bin/env python3
"""
Door B9: Breakthrough-Inspired C_6 Fixed-Layer-1 Sweep for Non-Norm M=15 / M=16 / M=18 GF(64) inv6!
Inspired by our exact discovery of the alien 10-AND C_5 [5,5] GF(32) inverse where
Layer 1 is g_i = x_i & (L0 . rot^i(x)) (R0 = x_0, NO intermediate power map!).
Fixing Layer 1 (6 gates) reduces C_6 [6, 3, 6] (M=15!) and C_6 [6, 6, 6] (M=18!) to ONLY TWO
prototype gates on 13 orbit reps — the exact same CNF complexity that solved GF(32) in 1.5s!
"""
import time, json
from pysat.solvers import Cadical195

MOD6 = 0x43
EXP6 = [0]*126; LOG6 = [-1]*64; _v = 1
for _i in range(63):
    EXP6[_i] = _v; LOG6[_v] = _i; _v <<= 1
    if _v & 64: _v ^= MOD6
EXP6[63:] = EXP6[:63]
def mul6(a, b): return EXP6[LOG6[a] + LOG6[b]] if (a and b) else 0
def pow6(a, e): return EXP6[(LOG6[a] * e) % 63] if a else 0

for th in range(1, 64):
    b = [th]
    for _ in range(5): b.append(mul6(b[-1], b[-1]))
    rows = b[:]; rk = 0
    for bit in range(6):
        p = next((r for r in range(rk, 6) if (rows[r] >> bit) & 1), None)
        if p is not None:
            rows[rk], rows[p] = rows[p], rows[rk]
            for r in range(6):
                if r != rk and ((rows[r] >> bit) & 1): rows[r] ^= rows[rk]
            rk += 1
    if rk == 6: NB = b; break

def xc(b, m):
    r = 0
    for i, u in enumerate(b):
        if (m >> i) & 1: r ^= u
    return r
N2F = [xc(NB, c) for c in range(64)]
F2N = [0]*64
for c, e in enumerate(N2F): F2N[e] = c
INV = [F2N[pow6(N2F[c], 62)] for c in range(64)]
def rot6(c, k): k %= 6; return ((c << k) | (c >> (6 - k))) & 63

# Reps of GF(64)* under C_6 (13 reps)
seen = set(); REPS = []
for x in range(1, 64):
    if x in seen: continue
    REPS.append(x); y = x
    for _ in range(6): seen.add(y); y = rot6(y, 1)
assert len(REPS) == 13

def solve_c6_fixed_l1(L0, R0, tail_orbs, budget=120000):
    """Layer 1 is fixed: g_j(x) = parity(rot6(L0, j) & x) & parity(rot6(R0, j) & x) for j=0..5.
    Synthesize tail_orbs (e.g. [3, 6] => M=15! or [2, 6] => M=14! or [6, 6] => M=18!) on top of (x[0..5], g[0..5])!"""
    t0 = time.time()
    M_tail = sum(tail_orbs)
    M_tot = 6 + M_tail
    # Precompute the 12 fixed input values (x[0..5], g[0..5]) for each rep x!
    wire_g = [(i + 1) % 6 for i in range(6)] + [6 + ((j + 1) % 6) for j in range(6)]
    orb_start = []; cw = 12
    for s in tail_orbs:
        orb_start.append(cw)
        for j in range(s): wire_g.append(cw + ((j + 1) % s))
        cw += s
    def ag(w, p=1):
        for _ in range(p % 6): w = wire_g[w]
        return w

    # Check if Layer 1 is degenerate (all 6 gates identical or 0)
    l1_vals = []
    for x in REPS:
        xb = [(x >> i) & 1 for i in range(6)]
        gb = []
        for j in range(6):
            lj = rot6(L0, j); rj = rot6(R0, j)
            gb.append(((lj & x).bit_count() & 1) & ((rj & x).bit_count() & 1))
        l1_vals.append(xb + gb)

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
        if s < 6:
            sw = nv()
            for w in range(nw):
                w2 = ag(w, s)
                cl.extend([[sw,-L[w],L[w2]],[sw,L[w],-L[w2]],[sw,-R[w],R[w2]],[sw,R[w],-R[w2]]])
                cl.extend([[-sw,-L[w],R[w2]],[-sw,L[w],-R[w2]],[-sw,-R[w],L[w2]],[-sw,R[w],-L[w2]]])
    uv = [nv() for _ in range(cw)]
    gL, gR = [], []
    for k, s in enumerate(tail_orbs):
        nw = orb_start[k]
        for j in range(s):
            Lj = [None]*nw; Rj = [None]*nw
            for w in range(nw): wj = ag(w, j); Lj[wj] = av[k][w]; Rj[wj] = bv[k][w]
            gL.append(Lj); gR.append(Rj)
    outU = [[None]*cw for _ in range(6)]
    for r in range(6):
        for w in range(cw): outU[r][ag(w, r)] = uv[w]

    for ridx, x in enumerate(REPS):
        fv = l1_vals[ridx]
        gv = []
        for gi in range(M_tail):
            nw = len(gL[gi])
            lt = [gL[gi][j] for j in range(12) if fv[j]]
            rt = [gR[gi][j] for j in range(12) if fv[j]]
            for w in range(12, nw):
                la = nv(); a2(gL[gi][w], gv[w - 12], la); lt.append(la)
                rb = nv(); a2(gR[gi][w], gv[w - 12], rb); rt.append(rb)
            cur = lt[0]
            for nx in lt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            lv = cur; cur = rt[0]
            for nx in rt[1:]: oo = nv(); x2(cur, nx, oo); cur = oo
            rv = cur; g = nv(); a2(lv, rv, g); gv.append(g)
        y = INV[x]
        for o in range(6):
            ot = [outU[o][j] for j in range(12) if fv[j]]
            for w in range(M_tail):
                ug = nv(); a2(outU[o][12 + w], gv[w], ug); ot.append(ug)
            tgt = (y >> o) & 1; cur = ot[0]
            for nx in ot[1:-1]: oo = nv(); x2(cur, nx, oo); cur = oo
            last = ot[-1]
            if tgt: cl.extend([[cur,last],[-cur,-last]])
            else: cl.extend([[cur,-last],[-cur,last]])

    s = Cadical195(bootstrap_with=cl); s.conf_budget(budget); st = s.solve_limited(); dt = time.time() - t0
    wit = None
    if st is True:
        mod = set(s.get_model())
        gates = [(rot6(L0, j), rot6(R0, j)) for j in range(6)]
        for gi in range(M_tail):
            lm = sum((1 << w) for w, v in enumerate(gL[gi]) if v in mod)
            rm = sum((1 << w) for w, v in enumerate(gR[gi]) if v in mod)
            gates.append((lm, rm))
        outs = [sum((1 << w) for w, v in enumerate(outU[o]) if v in mod) for o in range(6)]
        # Verify on ALL 64 inputs!
        for x in range(64):
            wv = [(x >> i) & 1 for i in range(6)]
            for lm, rm in gates:
                lv = sum(wv[j] for j in range(len(wv)) if (lm >> j) & 1) & 1
                rv = sum(wv[j] for j in range(len(wv)) if (rm >> j) & 1) & 1
                wv.append(lv & rv)
            got = sum(((sum(wv[j] for j in range(len(wv)) if (outs[o] >> j) & 1) & 1) << o) for o in range(6))
            assert got == INV[x]
        wit = {"M": M_tot, "L0": L0, "R0": R0, "tail_orbs": tail_orbs, "gates": gates, "outs": outs}
    s.delete()
    return st, dt, wit

print("=== 1. SWEEP ALL 31 SINGLE-BIT-R0 LAYER-1 PROTOTYPES FOR C_6 M=15 ([6, 3, 6]) ===")
# Deduplicate (L0, 1) under C_6? Note (rot(L0,k), rot(1,k)) is same orbit, so fixing R0=1 covers all pairs with a weight-1 factor!
# Specifically test L0 in 2..62 (even, so bit 0 is 0; 31 distinct prototypes!)
found = []
for tail_name, tail_orbs, bud in [
    ("M=15 [6,3,6]", [3, 6], 80000),
    ("M=14 [6,2,6]", [2, 6], 60000),
]:
    unsat_cnt = 0; bud_cnt = 0; sat_cnt = 0
    t_all = time.time()
    for l_half in range(1, 32):
        L0 = l_half << 1
        st, dt, wit = solve_c6_fixed_l1(L0, 1, tail_orbs, budget=bud)
        if st is True:
            sat_cnt += 1; found.append(wit)
            print(f"  *** FOUND {tail_name}!! L0={L0:06b} R0=000001 ({dt:.2f}s) ***", flush=True)
            with open("doorB_c6_found.json", "w") as f: json.dump(found, f, indent=2)
            break
        elif st is False:
            unsat_cnt += 1
        else:
            bud_cnt += 1
        if l_half % 8 == 0 or st is True:
            print(f"  [{tail_name}] progress {l_half}/31: SAT={sat_cnt} UNSAT={unsat_cnt} BUDGET={bud_cnt} ({time.time()-t_all:.1f}s)", flush=True)
    print(f"  SUMMARY [{tail_name}]: SAT={sat_cnt} UNSAT={unsat_cnt} BUDGET={bud_cnt} ({time.time()-t_all:.1f}s)", flush=True)

print("\n=== 2. TEST C_6 M=18 ([6, 6, 6]) ON KEY LAYER-1 PROTOTYPES (R0=000001) ===")
for L0 in [0b000010, 0b000100, 0b001000, 0b000110, 0b010110, 0b101010, 0b111110, 0b011010]:
    st, dt, wit = solve_c6_fixed_l1(L0, 1, [6, 6], budget=150000)
    lbl = "SAT!!!" if st is True else ("UNSAT" if st is False else "BUDGET")
    print(f"  [M=18 [6,6,6] L0={L0:06b} R0=000001] -> {lbl:6s} ({dt:.2f}s)", flush=True)
    if st is True:
        found.append(wit)
        with open("doorB_c6_found.json", "w") as f: json.dump(found, f, indent=2)
        break
