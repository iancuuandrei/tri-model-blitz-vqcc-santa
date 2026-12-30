# SPDX-License-Identifier: Apache-2.0
"""Exact Grassmannian Gr(5,6)-guided SAT proof/synthesis for MC=4 on deg=5 functions (n=6):
  - Sanity test: HEAD rev rot16 (known MC=4, must be SAT!)
  - Target: HEAD rev rot14 (currently 5.0 T -> 4.0 T, -1.0 T if SAT; PROVED MC=5 optimal if UNSAT!)

Mathematical theorem:
  Every 4-AND XOR-AND circuit computing a degree-5 function f on n=6 variables MUST have:
    f = L1*L2*L3*L4*L5 (mod deg <= 4)
  where V = span(L1..L5) is a 5-dim subspace in Gr(5, 6), AND the 4 AND gates must form one of
  the 3 unlabeled full binary trees on 5 leaves (up to gate relabeling):
    - Tree C4  : g0 = A0*B0, g1 = (A1^g0)*B1, g2 = (A2^c0*g0^g1)*B2, g3 = (A3^d0*g0^d1*g1^g2)*B3
                 with A0, B0, B1, B2, B3 in V (linearly independent -> span = V!)
    - Tree T221: g0 = A0*B0, g1 = A1*B1, g2 = (A2^g0)*(B2^g1), g3 = (A3^d0*g0^d1*g1^g2)*B3
                 with A0, B0, A1, B1, B3 in V (linearly independent -> span = V!)
    - Tree T32 : g0 = A0*B0, g1 = (A1^g0)*B1, g2 = A2*B2, g3 = (A3^d0*g0^g1)*(B3^e0*g0^g2)
                 with A0, B0, B1, A2, B2 in V (linearly independent -> span = V!)
  WAIT: Note that in ALL 3 trees, lower-degree cross terms (e.g. c0*g0 in A2, or g0 in B3)
  cannot affect the degree-5 term, AND the output f = Q(x, g0, g1, g2) ^ g3 can ALSO contain
  arbitrary linear terms in (x, g0, g1, g2)! Wait: can the output contain g3 PLUS another
  product? NO! Total MC = 4 means g3 IS the ONLY 4th AND gate! So:
    f = const ^ lin(x) ^ u0*g0 ^ u1*g1 ^ u2*g2 ^ g3
  (with g3 present, since deg(f) = 5 requires g3!).
  Wait: could g1 in T221 depend on g0? No, if g1 depends on g0 on one side and x on the other,
  that's Tree C4 (if g2 multiplies g1 by x) or deg(g2)=5 already (if g2 multiplies g1 by g0? No,
  g0*g1 = g0*(A1^g0)*B1 = g0*(A1^1)*B1 has deg <= 3!). Wait: what if g0 = A0*B0 (deg 2),
  g1 = (A1^g0)*B1 (deg 3), g2 = (A2^g0)*B2 (deg 3)? Then g3 = g1*g2 has deg <= 6 (or deg 5 if
  one factor overlaps)!
  WHOA! GOOD CATCH! Let's check ALL DAGs where deg(g3) = 5, NOT just trees!
  Wait: in a general DAG with 4 AND gates (g0, g1, g2, g3) where f = aff(x, g0, g1, g2) ^ g3:
  Can g1*g2 have deg = 5 if BOTH g1 and g2 depend on g0?
    g0 = A0*B0 (deg 2)
    g1 = (A1 ^ g0)*B1 (deg 3)
    g2 = (A2 ^ g0)*B2 (deg 3)
    Then g1*g2 = (A1*A2 ^ (A1^A2^1)*g0) * B1 * B2 = A1*A2*B1*B2 ^ (A1^A2^1)*A0*B0*B1*B2!
    Its deg-5 term IS (A1^A2)*A0*B0*B1*B2, WHICH IS STILL A SINGLE PRODUCT OF 5 LINEAR FORMS
    spanning V in Gr(5, 6)!!
  WHAT ABOUT ANY GENERAL 4-AND DAG?!
  We can encode the COMPLETELY GENERAL 4-AND DAG (with zero topology assumptions!) in CaDiCaL,
  AND check if general 4-AND DAG is fast when we constrain the deg-5 leading subspace V (or run
  general 4-AND DAG with symmetry breaking)!
  Even better: let's check BOTH:
    (1) Test general 4-AND DAG on rot16 (known SAT) to benchmark solve time!
    (2) Test general 4-AND DAG on rot14 (using both unrestricted and Gr(5,6)-constrained variants,
        and note that ANY deg-5 term of a 4-AND DAG is a sum of deg-5 terms from its 4 gates;
        actually let's prove whether a general 4-AND DAG can EVER have deg-5 part != single Gr(5,6)
        product, and check SAT directly!).
"""
import sys
import time
from pathlib import Path
from itertools import combinations
import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, gf2_solve_all, eval_aff, min_quad_rank
from probe_grassmann import check_grassmannian


class CNF:
    def __init__(self):
        self.nv = 0
        self.cl = []

    def var(self):
        self.nv += 1
        return self.nv

    def add(self, *lits):
        self.cl.append(list(lits))

    def eq_and(self, a, b):
        z = self.var()
        self.add(-z, a)
        self.add(-z, b)
        self.add(z, -a, -b)
        return z

    def eq_xor_list(self, lits):
        if not lits:
            z = self.var()
            self.add(-z)
            return z
        cur = lits[0]
        for nxt in lits[1:]:
            z = self.var()
            self.add(-cur, -nxt, -z)
            self.add(-cur, nxt, z)
            self.add(cur, -nxt, z)
            self.add(cur, nxt, -z)
            cur = z
        return cur

    def force_xor(self, lits, val):
        # Force XOR(lits) == val (0 or 1)
        if not lits:
            if val == 1:
                self.add()  # unsat
            return
        if len(lits) == 1:
            self.add(lits[0] if val else -lits[0])
            return
        cur = lits[0]
        for nxt in lits[1:-1]:
            z = self.var()
            self.add(-cur, -nxt, -z)
            self.add(-cur, nxt, z)
            self.add(cur, -nxt, z)
            self.add(cur, nxt, -z)
            cur = z
        last = lits[-1]
        if val == 0:
            self.add(-cur, last)
            self.add(cur, -last)
        else:
            self.add(-cur, -last)
            self.add(cur, last)


def build_general_mc_sat(M, xs_bits, y_bits, n, k_and, extra_constraints=None, sym_break=True):
    """Build exact CNF for a completely general k_and-AND XOR-AND circuit computing y_bits on M care rows.
    xs_bits[r][i] in {0,1} for r in 0..M-1, i in 0..n-1.
    Gate g_t (t=0..k_and-1):
      L_t = lc[t] ^ XOR_{i<n} lx[t][i]*x_i ^ XOR_{j<t} lg[t][j]*g_j
      R_t = rc[t] ^ XOR_{i<n} rx[t][i]*x_i ^ XOR_{j<t} rg[t][j]*g_j
      g_t = L_t & R_t
    Output:
      y = oc ^ XOR_{i<n} ox[i]*x_i ^ XOR_{j<k_and} og[j]*g_j
    Notice:
      - By affine equivalence, for the last gate g_{k-1}, og[k-1] = 1 (otherwise MC <= k-1!).
      - Also we can set lc[t], rc[t] freely (needed for general AND gates!).
      - Wait: symmetry breaking for g0: we can require (lx[0], rx[0]) non-zero and lex lx[0] < rx[0]!
      - Even better: for EVERY gate t, L_t != 0, R_t != 0, and L_t != R_t (in non-const coeff).
    """
    cnf = CNF()
    lc = [cnf.var() for _ in range(k_and)]
    rc = [cnf.var() for _ in range(k_and)]
    lx = [[cnf.var() for _ in range(n)] for _ in range(k_and)]
    rx = [[cnf.var() for _ in range(n)] for _ in range(k_and)]
    lg = [[cnf.var() for _ in range(t)] for t in range(k_and)]
    rg = [[cnf.var() for _ in range(t)] for t in range(k_and)]
    oc = cnf.var()
    ox = [cnf.var() for _ in range(n)]
    og = [cnf.var() for _ in range(k_and)]
    # Last gate MUST be used in output
    cnf.add(og[k_and - 1])

    # Evaluate on each care row r
    g_val = [[None] * k_and for _ in range(M)]
    for r in range(M):
        xr = xs_bits[r]
        for t in range(k_and):
            l_terms = [lc[t]] + [lx[t][i] for i in range(n) if xr[i]]
            r_terms = [rc[t]] + [rx[t][i] for i in range(n) if xr[i]]
            for j in range(t):
                l_terms.append(cnf.eq_and(lg[t][j], g_val[r][j]))
                r_terms.append(cnf.eq_and(rg[t][j], g_val[r][j]))
            lv = cnf.eq_xor_list(l_terms)
            rv = cnf.eq_xor_list(r_terms)
            g_val[r][t] = cnf.eq_and(lv, rv)
        o_terms = [oc] + [ox[i] for i in range(n) if xr[i]]
        for j in range(k_and - 1):
            o_terms.append(cnf.eq_and(og[j], g_val[r][j]))
        o_terms.append(g_val[r][k_and - 1])  # og[k-1] == 1
        cnf.force_xor(o_terms, int(y_bits[r]))

    if sym_break:
        # Gate 0: lx[0] nonzero, rx[0] nonzero
        cnf.add(*lx[0])
        cnf.add(*rx[0])

    vars_dict = dict(lc=lc, rc=rc, lx=lx, rx=rx, lg=lg, rg=rg, oc=oc, ox=ox, og=og)
    if extra_constraints is not None:
        extra_constraints(cnf, vars_dict)
    return cnf, vars_dict


def extract_solution(model_set, vd, n, k_and):
    def gv(v): return 1 if v in model_set else 0
    gates = []
    for t in range(k_and):
        l_mask = sum(gv(vd['lx'][t][i]) << i for i in range(n))
        r_mask = sum(gv(vd['rx'][t][i]) << i for i in range(n))
        lg_mask = sum(gv(vd['lg'][t][j]) << j for j in range(t))
        rg_mask = sum(gv(vd['rg'][t][j]) << j for j in range(t))
        gates.append((gv(vd['lc'][t]), l_mask, lg_mask, gv(vd['rc'][t]), r_mask, rg_mask))
    out = (gv(vd['oc']), sum(gv(vd['ox'][i]) << i for i in range(n)),
           sum(gv(vd['og'][j]) << j for j in range(k_and)))
    return gates, out


def verify_solution(gates, out, M, ones, xs, yt):
    n = len(xs)
    gs = []
    for lc, lm, lgm, rc, rm, rgm in gates:
        lv = ones if lc else 0
        for i in range(n):
            if (lm >> i) & 1: lv ^= xs[i]
        for j in range(len(gs)):
            if (lgm >> j) & 1: lv ^= gs[j]
        rv = ones if rc else 0
        for i in range(n):
            if (rm >> i) & 1: rv ^= xs[i]
        for j in range(len(gs)):
            if (rgm >> j) & 1: rv ^= gs[j]
        gs.append(lv & rv)
    oc, om, ogm = out
    fv = ones if oc else 0
    for i in range(n):
        if (om >> i) & 1: fv ^= xs[i]
    for j in range(len(gs)):
        if (ogm >> j) & 1: fv ^= gs[j]
    return fv == yt


def topo_constraints(topo, v_perp):
    """Add exact topology + Gr(5, 6) subspace V = {u : u . v_perp = 0} constraints!
    For a deg=5 function with 4 AND gates (g0, g1, g2, g3), EVERY possible 4-AND DAG reaching
    degree 5 MUST have its degree-5 part generated by one of these 4 exact DAG classes:
      - 'C4':   g0=L0*R0, g1=(L1^g0)*R1, g2=(L2^?*g0^g1)*R2, g3=(L3^?*g0^?*g1^g2)*R3
                (lg[1]=[1], rg[1]=[0], lg[2]=[?,1], rg[2]=[0,0], lg[3]=[?,?,1], rg[3]=[0,0,0])
                Leaves in V: L0, R0, R1, R2, R3!
      - 'T221': g0=L0*R0, g1=L1*R1, g2=(L2^g0)*(R2^g1), g3=(L3^?*g0^?*g1^g2)*R3
                (lg[1]=[0], rg[1]=[0], lg[2]=[1,0], rg[2]=[0,1], lg[3]=[?,?,1], rg[3]=[0,0,0])
                Leaves in V: L0, R0, L1, R1, R3!
      - 'T32':  g0=L0*R0, g1=(L1^g0)*R1, g2=L2*R2, g3=(L3^?*g0^g1)*(R3^?*g0^g2)
                (lg[1]=[1], rg[1]=[0], lg[2]=[0,0], rg[2]=[0,0], lg[3]=[?,1,0], rg[3]=[?,0,1])
                Leaves in V: L0, R0, R1, L2, R2!
      - 'D33':  g0=L0*R0, g1=(L1^g0)*R1, g2=(L2^g0)*R2, g3=(L3^?*g0^g1)*(R3^?*g0^g2)
                WAIT: Here deg(g1*g2) can be 5 via (L1^L2)*L0*R0*R1*R2!
                Notice L1^L2 is in V, and L0, R0, R1, R2 are in V!
      Wait: could g1=(L1^g0)*R1, g2=(L2^g0^g1)*R2? Then g1*g2 has deg <= 5 ONLY via g0*g1*R2 = g0*(L1^1)*R1*R2 (deg 4!)
      and g1*g1*R2 = g1*R2 (deg 4!), wait: (L1^g0)*R1 * (L2^g0^g1)*R2:
        g1^2 = g1, g0*g1 = g0*(L1^1)*R1! So g1*g2 = g1*(L2^1)*R2 ^ g0*(L1^1)*R1*R2 -> deg <= 4!
      Wait: what if g2 = (L2^g0)*(R2^g1)? Wait: g0*g1 has deg 3 (since g0^2 = g0!), so
        g2 = L2*R2 ^ L2*g1 ^ R2*g0 ^ g0*g1 -> deg <= 4! And then g3 = (L3^...^g2)*R3 has deg 5,
        whose deg-5 term is L2*g1*R3 = L2*L0*R0*R1*R3 (ONLY ONE product of 5 linear forms -> covered by
        allowing rg[2] = [0, 1] in C4? Wait: in g2=(L2^g0)*(R2^g1), L2*g1 is ALREADY deg 4, same as C4
        with g1 on the right and R2=L2, PLUS an extra g0*R2 and g0*g1 term!).
      Let's include 'D231' (g0=deg2, g1=(L1^g0)*R1, g2=(L2^g0)*(R2^g1), g3=(...^g2)*R3) AND
      'D33_full' (g0=deg2, g1=(L1^g0)*R1, g2=(L2^?*g0^?*g1)*(R2^?*g0^?*g1), g3=...):
      Actually, notice that in ANY 4-AND DAG:
      - Either g3 has deg-4 * deg-1 (so rg[3] == [0,0,0], lg[3][2] == 1, R3 in V!),
      - Or g3 has deg-3 * deg-2 (so lg[3][1]==1 or lg[3][2]==1, rg[3][2]==1 or rg[3][1]==1)!
      Let's check ALL 4-AND topologies systematically AND test how fast each is!
    """
    def add_in_V(cnf, vec):
        # Force XOR_{i : (v_perp>>i)&1} vec[i] == 0
        lits = [vec[i] for i in range(len(vec)) if (v_perp >> i) & 1]
        cnf.force_xor(lits, 0)

    def fn(cnf, vd):
        lg, rg, lx, rx = vd['lg'], vd['rg'], vd['lx'], vd['rx']
        if topo == 'C4':
            cnf.add(lg[1][0]); cnf.add(-rg[1][0])
            cnf.add(lg[2][1]); cnf.add(-rg[2][0]); cnf.add(-rg[2][1])
            cnf.add(lg[3][2]); cnf.add(-rg[3][0]); cnf.add(-rg[3][1]); cnf.add(-rg[3][2])
            if v_perp is not None:
                for vec in (lx[0], rx[0], rx[1], rx[2], rx[3]):
                    add_in_V(cnf, vec)
        elif topo == 'T221':
            cnf.add(-lg[1][0]); cnf.add(-rg[1][0])
            cnf.add(lg[2][0]); cnf.add(-lg[2][1]); cnf.add(-rg[2][0]); cnf.add(rg[2][1])
            cnf.add(lg[3][2]); cnf.add(-rg[3][0]); cnf.add(-rg[3][1]); cnf.add(-rg[3][2])
            if v_perp is not None:
                for vec in (lx[0], rx[0], lx[1], rx[1], rx[3]):
                    add_in_V(cnf, vec)
        elif topo == 'T32':
            cnf.add(lg[1][0]); cnf.add(-rg[1][0])
            cnf.add(-lg[2][0]); cnf.add(-lg[2][1]); cnf.add(-rg[2][0]); cnf.add(-rg[2][1])
            cnf.add(lg[3][1]); cnf.add(-lg[3][2]); cnf.add(-rg[3][1]); cnf.add(rg[3][2])
            if v_perp is not None:
                for vec in (lx[0], rx[0], rx[1], lx[2], rx[2]):
                    add_in_V(cnf, vec)
        elif topo == 'D33':
            cnf.add(lg[1][0]); cnf.add(-rg[1][0])
            cnf.add(lg[2][0]); cnf.add(-lg[2][1]); cnf.add(-rg[2][0]); cnf.add(-rg[2][1])
            cnf.add(lg[3][1]); cnf.add(-lg[3][2]); cnf.add(-rg[3][1]); cnf.add(rg[3][2])
            if v_perp is not None:
                for vec in (lx[0], rx[0], rx[1], rx[2]):
                    add_in_V(cnf, vec)
                # (lx[1] ^ lx[2]) in V
                lits = []
                for i in range(len(lx[1])):
                    if (v_perp >> i) & 1:
                        lits.append(lx[1][i]); lits.append(lx[2][i])
                cnf.force_xor(lits, 0)
        elif topo == 'D231':
            # g0=deg2, g1=(L1^g0)*R1, g2=(L2^g0)*(R2^g1), g3=(...^g2)*R3
            cnf.add(lg[1][0]); cnf.add(-rg[1][0])
            cnf.add(lg[2][0]); cnf.add(-lg[2][1]); cnf.add(-rg[2][0]); cnf.add(rg[2][1])
            cnf.add(lg[3][2]); cnf.add(-rg[3][0]); cnf.add(-rg[3][1]); cnf.add(-rg[3][2])
            if v_perp is not None:
                for vec in (lx[0], rx[0], rx[1], lx[2], rx[3]):
                    add_in_V(cnf, vec)
    return fn


def subspace_perp_mask(basis_masks, n):
    """For a (n-1)-dim subspace of F_2^n given by basis_masks, return the unique nonzero v_perp."""
    for m in range(1, 1 << n):
        if all(((m & b).bit_count() & 1) == 0 for b in basis_masks):
            return m
    raise RuntimeError("No perp vector found")


def test_target(name, ins, y, conf_limit=200000, max_hits=None):
    cv = care_bitvecs(ins, y)
    M, ones, xs, yt = cv
    n = len(xs)
    xs_bits = [[(xs[i] >> r) & 1 for i in range(n)] for r in range(M)]
    y_bits = [(yt >> r) & 1 for r in range(M)]
    hits = check_grassmannian(name, ins, y, 5)
    perps = [subspace_perp_mask(h, n) for h in hits]
    if max_hits is not None:
        perps = perps[:max_hits]
    print(f"  Testing {len(perps)} Gr(5,6) subspaces x 5 DAG classes (conf_limit={conf_limit})...", flush=True)
    t0 = time.time()
    n_unsat = 0; n_budget = 0
    for topo in ('C4', 'T221', 'T32', 'D33', 'D231'):
        t_topo = time.time()
        tu = 0; tb = 0
        for idx, vp in enumerate(perps):
            cnf, vd = build_general_mc_sat(M, xs_bits, y_bits, n, 4, extra_constraints=topo_constraints(topo, vp))
            with Cadical195(bootstrap_with=cnf.cl) as s:
                s.conf_budget(conf_limit)
                res = s.solve_limited()
                if res is True:
                    mset = set(l for l in s.get_model() if l > 0)
                    gates, out = extract_solution(mset, vd, n, 4)
                    ok = verify_solution(gates, out, M, ones, xs, yt)
                    print(f"  *** SAT!! {name} topo={topo} sub#{idx} (v_perp={vp:06b}) verified={ok} in {time.time()-t0:.2f}s ***", flush=True)
                    print(f"      gates = {gates}", flush=True)
                    print(f"      out   = {out}", flush=True)
                    return dict(topo=topo, v_perp=vp, gates=gates, out=out, verified=ok)
                elif res is False:
                    tu += 1; n_unsat += 1
                else:
                    tb += 1; n_budget += 1
        print(f"    topo={topo:4s}: {tu} UNSAT, {tb} BUDGET in {time.time()-t_topo:.2f}s", flush=True)
    print(f"  DONE {name}: total {n_unsat} UNSAT, {n_budget} BUDGET in {time.time()-t0:.2f}s", flush=True)
    return None


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1; d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)

    print("=== 1. Sanity check on rev rot16 (known MC=4) ===", flush=True)
    test_target("rev rot16", vbits[1:] + [(R17 >> 8) & 1], s16 ^ s17, conf_limit=100000)

    print("\n=== 2. Target attack on rev rot14 (5.0 T -> 4.0 T?) ===", flush=True)
    test_target("rev rot14", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15, conf_limit=25000)


if __name__ == "__main__":
    main()
