# SPDX-License-Identifier: Apache-2.0
"""Check RECOVER algebraic sharing (h0/h1 in span of carry_pair wires) + symmetry-broken CaDiCaL SAT for 4-AND carry_pair."""
import sys, time
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

d = np.load("architecture/q36_front_mid/cache_recover_tt.npz")
tr_c1, tr_h0, tr_h1 = d["tr_c1"], d["tr_h0"], d["tr_h1"]

# 1. Check if h0 or h1 is affine in (z0..z4, L6, c0, a, b, z, base, e_out, c1) of skip/residue.py!
pts = [b for b in range(128) if tr_c1[b] >= 0]
M = len(pts)
feats = []
y_h0 = []; y_h1 = []; y_c1 = []
for b in pts:
    z0, z1, z2, z3, z4, s, x5 = [(b >> j) & 1 for j in range(7)]
    x0, x1 = z0, z1
    x2, x3, x4 = z2 ^ s, z3 ^ s, z4 ^ s
    a = (x0 ^ x2) & x3
    bv = (x1 ^ x2 ^ x4) & (x1 ^ x2 ^ x3 ^ a)
    zv = x4 & bv
    base = 1 ^ x4 ^ bv ^ zv ^ ((x3 ^ x4 ^ x5) & (x2 ^ x3 ^ x4 ^ bv))
    e = (x2 ^ x3 ^ x4 ^ x5 ^ bv) & (x1 ^ x3 ^ x4 ^ a ^ zv)
    e_out = 1 ^ x2 ^ e
    c1 = base ^ ((1 ^ s) & e_out)
    assert c1 == tr_c1[b], (b, c1, tr_c1[b])
    feats.append([1, z0, z1, z2, z3, z4, s, x5, a, bv, zv, base, e_out, c1])
    y_h0.append(int(tr_h0[b]))
    y_h1.append(int(tr_h1[b]))
    y_c1.append(int(tr_c1[b]))

F = np.array(feats, dtype=np.uint8)
def gf2_solve(A, y):
    Aug = np.column_stack([A.copy().astype(np.uint8), np.array(y, dtype=np.uint8)])
    m, n = A.shape
    r = 0; pivs = []
    for c_i in range(n):
        p = -1
        for i in range(r, m):
            if Aug[i, c_i]: p = i; break
        if p < 0: continue
        Aug[[r, p]] = Aug[[p, r]]
        for i in range(m):
            if i != r and Aug[i, c_i]: Aug[i] ^= Aug[r]
        pivs.append((r, c_i)); r += 1
    for i in range(r, m):
        if Aug[i, n]: return None
    v = np.zeros(n, dtype=np.uint8)
    for r_i, pc in pivs: v[pc] = Aug[r_i, n]
    return v

print("=== 1. CHECK IF h0, h1, OR h0^h1 IS AFFINE IN EXISTING skip/residue.py WIRES ===")
for nm, y in [("h0", y_h0), ("h1", y_h1), ("h0^h1", [a^b for a,b in zip(y_h0, y_h1)])]:
    sol = gf2_solve(F, y)
    print(f"  {nm:6s} affine in (1, z0..z4, s, c0, a, b, z, base, e_out, c1): {sol is not None}")

# Also check if h0 or h1 or h0^h1 is a 1-AND function of (z0..z4, s, c0, c1) WITHOUT base!
# Wait: skip already does h0 in 1 AND (using base) and h1 in 1 AND (without base).
# What if h0 AND h1 share a single AND?! Check if h0 ^ h1 is affine in (z0..z4, s, c0, a, b, z, base, e_out, c1)! Already checked above!

# 2. Check Grassmannian Gr(4, 6) / exact min AND count of c1(s=1) and c1(s=0) individually!
# Note: min_deg(s0)=4 and min_deg(s1)=4 => EACH individual cofactor needs >= 3 ANDs (since 2 ANDs has max deg <= 3 unless deg 4 = (L1&L2)&(L3&L4), which is ALSO 3 ANDs!).
# Wait: CAN s0 or s1 be computed in 3 ANDs?! Check with symmetry-broken CaDiCaL SAT!
from pysat.solvers import Solver

def sat_mc(n_in, pts_list, target_lists, n_and, timeout_conf=150000):
    vid = 1
    def newv():
        nonlocal vid
        v = vid; vid += 1; return v
    def new_arr(n): return [newv() for _ in range(n)]
    n_out = len(target_lists)
    clauses = []

    def add_xor(vs, outv):
        if not vs:
            clauses.append([-outv]); return
        cur = vs[0]
        for nxt in vs[1:]:
            t = newv()
            clauses.extend([[-t, cur, nxt], [-t, -cur, -nxt], [t, -cur, nxt], [t, cur, -nxt]])
            cur = t
        clauses.extend([[-outv, cur], [outv, -cur]])

    lm = []; rm = []; lc = []; rc = []
    for g in range(n_and):
        k = n_in + g
        lm.append(new_arr(k)); lc.append(newv())
        rm.append(new_arr(k)); rc.append(newv())
    om = [new_arr(n_in + n_and) for _ in range(n_out)]
    oc = new_arr(n_out)

    # Symmetry breaking:
    # 1) Every gate g must have at least one non-zero bit in lm[g] and rm[g]
    for g in range(n_and):
        clauses.append(lm[g][:])
        clauses.append(rm[g][:])
    # 2) Break L/R swap on each gate: require lm[g] != rm[g] and lex(lm[g]) < lex(rm[g]) on first differing bit
    #    Simpler & strong: for gate 0, enforce first non-zero bit of lm[0] < first non-zero bit of rm[0]?
    #    Even better: enforce lm[g] < rm[g] lexicographically!
    def add_lex_lt(a, b):
        # a < b MSB first (or LSB first)
        eq_prev = None
        for i in range(len(a)):
            # if eq_prev then (a[i] <= b[i]) i.e. (-eq_prev or -a[i] or b[i])
            if eq_prev is None:
                clauses.append([-a[i], b[i]])
                eq_cur = newv()
                # eq_cur <-> (a[i] == b[i]) (given a[i] <= b[i], eq_cur <-> (a[i] or -b[i]))
                clauses.extend([[-eq_cur, a[i], -b[i]], [eq_cur, -a[i]], [eq_cur, b[i]]])
            else:
                clauses.append([-eq_prev, -a[i], b[i]])
                eq_cur = newv()
                clauses.extend([[-eq_cur, eq_prev], [-eq_cur, a[i], -b[i]], [eq_cur, -eq_prev, -a[i]], [eq_cur, -eq_prev, b[i]]])
            eq_prev = eq_cur
        clauses.append([-eq_prev]) # strict <

    for g in range(n_and):
        add_lex_lt(lm[g], rm[g])
    # 3) Topological order symmetry breaking: for gate g >= 1, if gate g doesn't depend on gate g-1, enforce lm[g-1] <= lm[g] (skip for safety if depth>1)
    # 4) For n_out == 1, the last gate MUST be used in output!
    if n_out == 1:
        clauses.append([om[0][n_in + n_and - 1]])
    # Every gate must be used somewhere (either in a later gate or an output)
    for g in range(n_and):
        uses = [om[o][n_in + g] for o in range(n_out)]
        for h in range(g + 1, n_and):
            uses.append(lm[h][n_in + g]); uses.append(rm[h][n_in + g])
        clauses.append(uses)

    for pi, xb in enumerate(pts_list):
        gv_list = []
        for g in range(n_and):
            lt = [lc[g]] + [lm[g][j] for j in range(n_in) if xb[j]]
            rt = [rc[g]] + [rm[g][j] for j in range(n_in) if xb[j]]
            for h in range(g):
                al = newv(); u, v = lm[g][n_in+h], gv_list[h]
                clauses.extend([[-al, u], [-al, v], [al, -u, -v]]); lt.append(al)
                ar = newv(); u, v = rm[g][n_in+h], gv_list[h]
                clauses.extend([[-ar, u], [-ar, v], [ar, -u, -v]]); rt.append(ar)
            lv = newv(); rv = newv(); gv = newv()
            add_xor(lt, lv); add_xor(rt, rv)
            clauses.extend([[-gv, lv], [-gv, rv], [gv, -lv, -rv]])
            gv_list.append(gv)
        for o in range(n_out):
            if target_lists[o][pi] < 0: continue
            ot = [oc[o]] + [om[o][j] for j in range(n_in) if xb[j]]
            for h in range(n_and):
                ao = newv(); u, v = om[o][n_in+h], gv_list[h]
                clauses.extend([[-ao, u], [-ao, v], [ao, -u, -v]]); ot.append(ao)
            ov = newv(); add_xor(ot, ov)
            clauses.append([ov] if target_lists[o][pi] == 1 else [-ov])

    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=clauses) as sol:
        sol.conf_budget(timeout_conf)
        res = sol.solve_limited()
        dt = time.time() - t0
        if res is True:
            mod = set(v for v in sol.get_model() if v > 0)
            gs = [([j for j,v in enumerate(lm[g]) if v in mod] + ([-1] if lc[g] in mod else []),
                   [j for j,v in enumerate(rm[g]) if v in mod] + ([-1] if rc[g] in mod else [])) for g in range(n_and)]
            os_ = [[j for j,v in enumerate(om[o]) if v in mod] + ([-1] if oc[o] in mod else []) for o in range(n_out)]
            return "SAT", dt, gs, os_
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None, None

print("\n=== 2. SYMMETRY-BROKEN CADICAL SAT ON RECOVER COFACTORS ===")
# Check 3-AND for c1(s=1) alone and c1(s=0) alone (6 bits) -> if 3-AND exists, 4-AND carry_pair is super likely!
for sh_name, sh in [("shift=0", 0), ("shift=skip(z2,z3,z4)", 4|8|16)]:
    pts6 = []; vs0 = []; vs1 = []
    for idx6 in range(64):
        b0 = (idx6 & 31) | ((idx6 & 32) << 1)
        idx6_sh = idx6 ^ sh
        b1 = (idx6_sh & 31) | ((idx6_sh & 32) << 1) | 32
        if tr_c1[b0] >= 0 or tr_c1[b1] >= 0:
            pts6.append([(idx6 >> j) & 1 for j in range(6)])
            vs0.append(int(tr_c1[b0]))
            vs1.append(int(tr_c1[b1]))
    st1, dt1, g1, o1 = sat_mc(6, pts6, [vs1], 3, timeout_conf=150000)
    print(f"  [{sh_name}] 3-AND c1(s=1) alone: {st1} ({dt1:.2f}s)")
    if st1 == "SAT": print("    GATES:", g1, "OUT:", o1)
    st0, dt0, g0, o0 = sat_mc(6, pts6, [vs0], 3, timeout_conf=150000)
    print(f"  [{sh_name}] 3-AND c1(s=0) alone: {st0} ({dt0:.2f}s)")
    if st0 == "SAT": print("    GATES:", g0, "OUT:", o0)
    # Also check 4-AND (c1(s=1), c1(s=0)) with symmetry breaking!
    st4, dt4, g4, o4 = sat_mc(6, pts6, [vs1, vs0], 4, timeout_conf=250000)
    print(f"  [{sh_name}] 4-AND carry_pair:    {st4} ({dt4:.2f}s)")
    if st4 == "SAT": print("    GATES:", g4, "OUT:", o4)
