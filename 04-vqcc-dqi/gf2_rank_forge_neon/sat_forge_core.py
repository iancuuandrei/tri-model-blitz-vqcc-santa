#!/usr/bin/env python3
"""
sat_forge_core.py — Exact CaDiCaL 1.9.5 SAT Synthesis & Lower-Bound Prover
for gf2-rank-forge (VQCC DQI).

Targets:
  1. phase_inv6: Exact Free-CZ quadratic-span SAT at T=2 (sanity UNSAT), T=3 (BEAT 4-T SOTA!), T=4 (sanity SAT)
  2. inv6_z6:    Frobenius Z_6-equivariant GF(2^6) inversion at M=12, 13, 14, 15, 16, 18 ANDs
  3. inv6_z3:    Frobenius Z_3-equivariant GF(2^6) inversion at M=12, 13, 14, 15 ANDs
  4. inv6_stage3: Exact Stage-3 compression on cubic_inverse130 (x^20, x^21) at M3=8, 7, 6, 5, 4
  5. quad_exact: Exact pure-quadratic MC via bivector SAT for x^9 (M=5), x^5 (M=7), x^3 (M=6,7), JOINT8 (M=12)
  6. leaf_phase12: Exact Free-CZ quadratic-span SAT for <B, inv4(C)> at T=4 (BEAT 5-T SOTA!)
"""

import sys
import os
import time
import json
from pathlib import Path

# Add cached pysat to sys.path
PYSAT_DIR = "/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/cache/uv/archive-v0/S7LF7h-80uBmc40w"
if os.path.isdir(PYSAT_DIR) and PYSAT_DIR not in sys.path:
    sys.path.insert(0, PYSAT_DIR)

from pysat.solvers import Solver

OUT_DIR = Path(__file__).resolve().parent

# ============================================================================
# GF(2^6) mod 0x43 arithmetic + Optimal Type-I Normal Basis (g=41)
# ============================================================================
POLY6 = 0x43  # x^6 + x + 1

def gf6_mul(a: int, b: int) -> int:
    r = 0
    for _ in range(6):
        if b & 1:
            r ^= a
        hi = a & 32
        a = (a << 1) & 63
        if hi:
            a ^= (POLY6 & 63)
        b >>= 1
    return r

def gf6_pow(a: int, e: int) -> int:
    r = 1
    while e:
        if e & 1:
            r = gf6_mul(r, a)
        a = gf6_mul(a, a)
        e >>= 1
    return r

def gf6_inv(a: int) -> int:
    return 0 if a == 0 else gf6_pow(a, 62)

# Build Type-I Normal Basis (g = 41 -> g^{2^i})
NB_G = 41
NB_BASIS = [gf6_pow(NB_G, 1 << i) for i in range(6)]
# Map NB vector (0..63) -> std poly element (0..63) and back
NB_TO_STD = [0] * 64
STD_TO_NB = [0] * 64
for nb in range(64):
    s = 0
    for i in range(6):
        if (nb >> i) & 1:
            s ^= NB_BASIS[i]
    NB_TO_STD[nb] = s
    STD_TO_NB[s] = nb
assert len(set(NB_TO_STD)) == 64

def rotl6(x: int, k: int) -> int:
    k %= 6
    return ((x << k) | (x >> (6 - k))) & 63

# Verify normal basis squaring = rotl6(x, 1)
for nb in range(64):
    assert STD_TO_NB[gf6_mul(NB_TO_STD[nb], NB_TO_STD[nb])] == rotl6(nb, 1)

def nb_inv6(nb: int) -> int:
    return STD_TO_NB[gf6_inv(NB_TO_STD[nb])]

def nb_pow6(nb: int, e: int) -> int:
    return STD_TO_NB[gf6_pow(NB_TO_STD[nb], e)]

def nb_trace(nb: int) -> int:
    return bin(nb).count("1") & 1

# GF(2^4) mod 0x13 (x^4 + x + 1)
def gf4_mul(a: int, b: int) -> int:
    r = 0
    for _ in range(4):
        if b & 1:
            r ^= a
        hi = a & 8
        a = (a << 1) & 15
        if hi:
            a ^= 0x3
        b >>= 1
    return r

def gf4_inv(a: int) -> int:
    if a == 0:
        return 0
    r = 1
    b = a
    e = 14
    while e:
        if e & 1:
            r = gf4_mul(r, b)
        b = gf4_mul(b, b)
        e >>= 1
    return r

# ============================================================================
# Compact CNF Builder Helper
# ============================================================================
class CNFBuilder:
    def __init__(self, solver_name="cadical195"):
        self.solver = Solver(name=solver_name)
        self.nvars = 0
        self.nclauses = 0

    def new_var(self) -> int:
        self.nvars += 1
        return self.nvars

    def new_vars(self, k: int):
        return [self.new_var() for _ in range(k)]

    def add_clause(self, cl):
        self.solver.add_clause(cl)
        self.nclauses += 1

    def fix_var(self, v: int, val: int):
        self.add_clause([v if val else -v])

    def add_and(self, a: int, b: int, out: int):
        # out <=> a & b
        self.add_clause([-a, -b, out])
        self.add_clause([a, -out])
        self.add_clause([b, -out])

    def make_and(self, a: int, b: int) -> int:
        out = self.new_var()
        self.add_and(a, b, out)
        return out

    def add_xor2(self, a: int, b: int, out: int):
        # out <=> a ^ b
        self.add_clause([-a, -b, -out])
        self.add_clause([a, b, -out])
        self.add_clause([a, -b, out])
        self.add_clause([-a, b, out])

    def add_xor3(self, a: int, b: int, c: int, out: int):
        # out <=> a ^ b ^ c
        self.add_clause([a, b, c, -out])
        self.add_clause([a, -b, -c, -out])
        self.add_clause([-a, b, -c, -out])
        self.add_clause([-a, -b, c, -out])
        self.add_clause([-a, -b, -c, out])
        self.add_clause([-a, b, c, out])
        self.add_clause([a, -b, c, out])
        self.add_clause([a, b, -c, out])

    def make_xor_list(self, lits, const=0) -> int:
        """Return a literal (possibly negative, or 0 for constant 0, None handled) representing XOR(lits) ^ const."""
        # Simplify: remove duplicates mod 2
        items = list(lits)
        if not items:
            v = self.new_var()
            self.fix_var(v, const & 1)
            return v
        # Chain using 3-input XOR where possible (fewer vars & clauses!)
        while len(items) > 1:
            if len(items) >= 3:
                a, b, c = items.pop(), items.pop(), items.pop()
                t = self.new_var()
                self.add_xor3(a, b, c, t)
                items.append(t)
            else:
                a, b = items.pop(), items.pop()
                t = self.new_var()
                self.add_xor2(a, b, t)
                items.append(t)
        res = items[0]
        if const & 1:
            return -res
        return res

    def assert_xor_eq(self, lits, target_val: int):
        """Assert XOR(lits) == target_val (0 or 1)."""
        items = list(lits)
        t = target_val & 1
        if len(items) == 0:
            if t == 1:
                self.add_clause([])  # UNSAT
            return
        if len(items) == 1:
            self.add_clause([items[0] if t else -items[0]])
            return
        if len(items) == 2:
            a, b = items
            if t == 0:
                self.add_clause([a, -b])
                self.add_clause([-a, b])
            else:
                self.add_clause([a, b])
                self.add_clause([-a, -b])
            return
        if len(items) == 3:
            a, b, c = items
            # a ^ b ^ c == t
            if t == 0:
                self.add_clause([-a, -b, -c])
                self.add_clause([-a, b, c])
                self.add_clause([a, -b, c])
                self.add_clause([a, b, -c])
            else:
                self.add_clause([a, b, c])
                self.add_clause([a, -b, -c])
                self.add_clause([-a, b, -c])
                self.add_clause([-a, -b, c])
            return
        # Reduce via xor3 until <= 3
        while len(items) > 3:
            a, b, c = items.pop(), items.pop(), items.pop()
            nv = self.new_var()
            self.add_xor3(a, b, c, nv)
            items.append(nv)
        self.assert_xor_eq(items, t)

    def add_lex_lt(self, A, B):
        """Assert bitvector A < B (MSB at index 0)."""
        n = len(A)
        # eq_prev[i] means A[0..i-1] == B[0..i-1]
        eq = None
        for i in range(n):
            ai, bi = A[i], B[i]
            if i == 0:
                # ai <= bi: (-ai | bi)
                self.add_clause([-ai, bi])
                if n > 1:
                    eq = self.new_var()
                    # eq <=> (ai == bi)
                    self.add_clause([-ai, -bi, eq])
                    self.add_clause([ai, bi, eq])
                    self.add_clause([-ai, bi, -eq])
                    self.add_clause([ai, -bi, -eq])
                else:
                    # strict: ai=0, bi=1
                    self.add_clause([-ai])
                    self.add_clause([bi])
            elif i < n - 1:
                # eq => (ai <= bi)
                self.add_clause([-eq, -ai, bi])
                eq_next = self.new_var()
                # eq_next <=> eq & (ai == bi)
                self.add_clause([-eq_next, eq])
                self.add_clause([-eq_next, -ai, bi])
                self.add_clause([-eq_next, ai, -bi])
                self.add_clause([-eq, -ai, -bi, eq_next])
                self.add_clause([-eq, ai, bi, eq_next])
                eq = eq_next
            else:
                # strict at last bit if still equal: eq => (-ai & bi)
                self.add_clause([-eq, -ai])
                self.add_clause([-eq, bi])

    def solve(self):
        return self.solver.solve()

    def get_model(self):
        m = self.solver.get_model()
        return {abs(x): (1 if x > 0 else 0) for x in m}

# ============================================================================
# TARGET 1: Free-CZ Phase Synthesis (phase_inv6 & leaf_phase12)
# ============================================================================
def solve_free_cz_phase(name: str, n_in: int, tt: list, T: int,
                        timeout_note: str = "", init_rows=None, z6_sym=False):
    """
    Find T Toffoli wires w_0..w_{T-1} where w_k = L_k(x, w_<k) * R_k(x, w_<k)
    and a quadratic form Q(1, x_0..x_{n_in-1}, w_0..w_{T-1}) == tt[x] for all x in 0..2^n_in - 1.
    Uses incremental CEGAR on CaDiCaL 1.9.5!
    """
    t0 = time.time()
    N = 1 << n_in
    assert len(tt) == N
    cnf = CNFBuilder("cadical195")

    # Gate input masks: for gate k (0..T-1), available wires are x_0..x_{n_in-1} and w_0..w_{k-1}
    L_vars = []
    R_vars = []
    for k in range(T):
        nw = n_in + k
        Lv = cnf.new_vars(nw)
        Rv = cnf.new_vars(nw)
        L_vars.append(Lv)
        R_vars.append(Rv)
        # Symmetry break: L_k < R_k (eliminates L=R, swap, and R=0) and L_k != 0
        cnf.add_clause(Lv)  # at least one bit in L_k
        cnf.add_lex_lt(Lv, Rv)

    # Quadratic phase polynomial coefficients over all W = n_in + T wires:
    # q_const + sum_i q_lin[i]*v_i + sum_{i<j} q_quad[i,j]*v_i*v_j
    W = n_in + T
    q_const = cnf.new_var()
    q_lin = cnf.new_vars(W)
    q_quad = {}
    for i in range(W):
        for j in range(i + 1, W):
            q_quad[(i, j)] = cnf.new_var()

    # Notice: for x=0, all w_k=0 (since no constant +1 in L_k, R_k), so phase(0) == q_const!
    cnf.fix_var(q_const, tt[0])

    added_rows = set([0])

    def add_row_constraint(x: int):
        if x in added_rows:
            return
        added_rows.add(x)
        # Wire values for this input x:
        # x bits are constants 0/1; w_k are SAT variables
        xb = [(x >> i) & 1 for i in range(n_in)]
        w_vals = []
        for k in range(T):
            # L_val = XOR_{i: xb[i]=1} L_vars[k][i] ^ XOR_{j<k} (L_vars[k][n_in+j] & w_vals[j])
            l_terms = [L_vars[k][i] for i in range(n_in) if xb[i]]
            r_terms = [R_vars[k][i] for i in range(n_in) if xb[i]]
            for j in range(k):
                l_terms.append(cnf.make_and(L_vars[k][n_in + j], w_vals[j]))
                r_terms.append(cnf.make_and(R_vars[k][n_in + j], w_vals[j]))
            lv = cnf.make_xor_list(l_terms, 0)
            rv = cnf.make_xor_list(r_terms, 0)
            wv = cnf.make_and(lv, rv)
            w_vals.append(wv)

        # Phase equation: q_const ^ sum q_lin[i]*v_i ^ sum q_quad[i,j]*v_i*v_j == tt[x]
        p_terms = []
        # x linear terms
        for i in range(n_in):
            if xb[i]:
                p_terms.append(q_lin[i])
        # w linear terms
        for k in range(T):
            p_terms.append(cnf.make_and(q_lin[n_in + k], w_vals[k]))
        # x*x quad terms
        for i in range(n_in):
            if not xb[i]:
                continue
            for j in range(i + 1, n_in):
                if xb[j]:
                    p_terms.append(q_quad[(i, j)])
        # x*w quad terms
        for i in range(n_in):
            if not xb[i]:
                continue
            for k in range(T):
                p_terms.append(cnf.make_and(q_quad[(i, n_in + k)], w_vals[k]))
        # w*w quad terms
        for k1 in range(T):
            for k2 in range(k1 + 1, T):
                w12 = cnf.make_and(w_vals[k1], w_vals[k2])
                p_terms.append(cnf.make_and(q_quad[(n_in + k1, n_in + k2)], w12))

        cnf.assert_xor_eq(p_terms, tt[x] ^ tt[0])

    # Seed initial rows
    if init_rows is None:
        init_rows = list(range(1, min(N, 24)))
    for x in init_rows:
        add_row_constraint(x)

    cegar_round = 0
    while True:
        cegar_round += 1
        sat = cnf.solve()
        if not sat:
            dt = time.time() - t0
            print(f"[{name} T={T}] CERTIFIED UNSAT in {dt:.3f}s (rounds={cegar_round}, rows={len(added_rows)}/{N}, vars={cnf.nvars}, clauses={cnf.nclauses})", flush=True)
            return None
        # Extract model & verify on ALL N inputs
        m = cnf.get_model()
        L_masks = [sum(m[v] << i for i, v in enumerate(Lv)) for Lv in L_vars]
        R_masks = [sum(m[v] << i for i, v in enumerate(Rv)) for Rv in R_vars]
        ql = [m[v] for v in q_lin]
        qq = {k: m[v] for k, v in q_quad.items()}
        qc = m[q_const]

        errs = []
        for x in range(N):
            vec = x
            for k in range(T):
                lv = bin(vec & L_masks[k]).count("1") & 1
                rv = bin(vec & R_masks[k]).count("1") & 1
                if lv & rv:
                    vec |= (1 << (n_in + k))
            val = qc
            for i in range(W):
                if ((vec >> i) & 1) and ql[i]:
                    val ^= 1
            for (i, j), c in qq.items():
                if c and ((vec >> i) & 1) and ((vec >> j) & 1):
                    val ^= 1
            if val != tt[x]:
                errs.append(x)

        if not errs:
            dt = time.time() - t0
            print(f"[{name} T={T}] *** EXACT SAT BREAKTHROUGH VERIFIED {N}/{N} in {dt:.3f}s (rounds={cegar_round}, rows={len(added_rows)}) ***", flush=True)
            sol = {
                "name": name, "n_in": n_in, "T": T,
                "L_masks": L_masks, "R_masks": R_masks,
                "q_const": qc, "q_lin": ql,
                "q_quad": [[i, j] for (i, j), c in qq.items() if c],
                "elapsed_s": dt,
            }
            out_path = OUT_DIR / f"sat_{name}_T{T}.json"
            out_path.write_text(json.dumps(sol, indent=2))
            print(f"  Saved to {out_path}", flush=True)
            return sol

        # Add up to 4 counterexamples
        for ex in errs[:4]:
            add_row_constraint(ex)
        if cegar_round % 5 == 0:
            print(f"  [{name} T={T} r={cegar_round}] rows={len(added_rows)}/{N} errs={len(errs)} t={time.time()-t0:.2f}s", flush=True)

# ============================================================================
# TARGET 2: Pure Quadratic Bivector Exact SAT (x^9, x^5, x^3, JOINT8)
# ============================================================================
def solve_pure_quadratic_sat(name: str, n_in: int, target_bivecs: list, M: int,
                             max_conflicts: int = 0):
    r"""
    Exact SAT over Lambda^2(F_2^{n_in}):
    Find M planes L_k /\ R_k (k=0..M-1) and output coefficients C[o, k] such that
    for every output o and every pair 0 <= i < j < n_in:
      XOR_k C[o, k] & ((L[k,i] & R[k,j]) ^ (L[k,j] & R[k,i])) == target_bivecs[o][(i,j)]
    """
    t0 = time.time()
    n_out = len(target_bivecs)
    pairs = [(i, j) for i in range(n_in) for j in range(i + 1, n_in)]
    cnf = CNFBuilder("cadical195")

    L = [cnf.new_vars(n_in) for _ in range(M)]
    R = [cnf.new_vars(n_in) for _ in range(M)]
    C = [cnf.new_vars(M) for _ in range(n_out)]

    # Symmetry breaking:
    # 1. For each gate k: L_k != 0 and L_k < R_k
    for k in range(M):
        cnf.add_clause(L[k])
        cnf.add_lex_lt(L[k], R[k])
    # 2. Order gates lexicographically by L_k (L_0 <= L_1 <= ... <= L_{M-1})?
    # Better: order by (L_k, R_k) strictly since duplicate planes are redundant!
    for k in range(M - 1):
        cnf.add_lex_lt(L[k] + R[k], L[k + 1] + R[k + 1])

    # Precompute bivector bit b[k, p] = (L[k,i]&R[k,j]) ^ (L[k,j]&R[k,i])
    B = [[None] * len(pairs) for _ in range(M)]
    for k in range(M):
        for p_idx, (i, j) in enumerate(pairs):
            t1 = cnf.make_and(L[k][i], R[k][j])
            t2 = cnf.make_and(L[k][j], R[k][i])
            bv = cnf.new_var()
            cnf.add_xor2(t1, t2, bv)
            B[k][p_idx] = bv

    # Output equations
    for o in range(n_out):
        for p_idx, (i, j) in enumerate(pairs):
            terms = [cnf.make_and(C[o][k], B[k][p_idx]) for k in range(M)]
            tgt = (target_bivecs[o] >> p_idx) & 1
            cnf.assert_xor_eq(terms, tgt)

    if max_conflicts > 0:
        cnf.solver.conf_budget(max_conflicts)
        res = cnf.solver.solve_limited()
    else:
        res = cnf.solve()

    dt = time.time() - t0
    if res is False:
        print(f"[{name} M={M}] CERTIFIED UNSAT in {dt:.3f}s (vars={cnf.nvars}, clauses={cnf.nclauses})", flush=True)
        return False
    elif res is None:
        print(f"[{name} M={M}] BUDGET HIT ({max_conflicts} conflicts) in {dt:.3f}s", flush=True)
        return None
    else:
        m = cnf.get_model()
        L_masks = [sum(m[v] << i for i, v in enumerate(Lv)) for Lv in L]
        R_masks = [sum(m[v] << i for i, v in enumerate(Rv)) for Rv in R]
        C_masks = [sum(m[v] << k for k, v in enumerate(Cv)) for Cv in C]
        # Independent verification!
        for o in range(n_out):
            bv = 0
            for k in range(M):
                if (C_masks[o] >> k) & 1:
                    for p_idx, (i, j) in enumerate(pairs):
                        bit = (((L_masks[k] >> i) & 1) & ((R_masks[k] >> j) & 1)) ^ \
                              (((L_masks[k] >> j) & 1) & ((R_masks[k] >> i) & 1))
                        bv ^= (bit << p_idx)
            assert bv == target_bivecs[o], f"Verification failed on out {o}"
        print(f"[{name} M={M}] *** EXACT SAT VERIFIED in {dt:.3f}s! *** L={L_masks} R={R_masks}", flush=True)
        sol = {"name": name, "n_in": n_in, "M": M, "L_masks": L_masks, "R_masks": R_masks, "C_masks": C_masks, "elapsed_s": dt}
        (OUT_DIR / f"sat_{name}_M{M}.json").write_text(json.dumps(sol, indent=2))
        return sol

# ============================================================================
# TARGET 3: Frobenius Z_6 / Z_3 Equivariant inv6 Exact SAT (M=12..15!)
# ============================================================================
def solve_equivariant_inv6(orbit_spec: list, group_order: int, max_conflicts: int = 0):
    """
    orbit_spec: list of layer types, e.g.:
      For Z_6 (group_order=6, shift s=1):
        '6'  : 6-orbit (L, R) shifted by 0..5 -> 6 ANDs
        '3A' : 3-orbit where L, R are fixed by rotl6(.,3) -> 3 ANDs (shifted by 0..2)
        '3B' : 3-orbit swap-norm: R = rotl6(L, 3) -> 3 ANDs (shifted by 0..2)
        '2A' : 2-orbit where L, R fixed by rotl6(.,2) -> 2 ANDs (shifted by 0..1)
        '1'  : 1-orbit norm: L fixed by rotl6(.,2), R = rotl6(L, 1) -> 1 AND
      For Z_3 (group_order=3, shift s=2):
        '3'  : 3-orbit (L, R) shifted by 0,2,4 -> 3 ANDs
        '1'  : 1-orbit fixed by rotl6(.,2) -> 1 AND
    """
    t0 = time.time()
    M = sum(int(t[0]) for t in orbit_spec)
    spec_str = "+".join(orbit_spec)
    name = f"inv6_Z{group_order}_{spec_str}_M{M}"

    # Group elements acting on wires:
    # Maintain wire metadata: each wire belongs to a layer of size sz in {6,3,2,1}
    # Base layer 0: input x_0..x_5 (size 6, shifted by rotl6(., 1) under sigma)
    # Define permutation of wire index under sigma (for Z_6) or sigma^2 (for Z_3):
    layers = [(6, 0)]  # (size, start_wire_idx)
    cur_w = 6
    for typ in orbit_spec:
        sz = int(typ[0])
        layers.append((sz, cur_w))
        cur_w += sz
    total_w = cur_w

    def shift_wire(w: int, k: int) -> int:
        # Apply sigma^k (for Z_6, step=1; for Z_3, step=2 -> here k is number of sigma^{6/G} steps)
        # Find layer containing w
        for sz, st in layers:
            if st <= w < st + sz:
                if group_order == 6:
                    # sigma shifts a layer of size sz by +1 mod sz
                    return st + ((w - st + k) % sz)
                else:
                    # group_order == 3: generator is sigma^2
                    if sz == 6:
                        # orbits of sigma^2 on 0..5 are {0,2,4} and {1,3,5}
                        rel = w - st
                        return st + ((rel + 2 * k) % 6)
                    elif sz == 3:
                        return st + ((w - st + k) % 3)
                    else:  # sz == 1
                        return st
        raise ValueError(w)

    # Orbit representatives of GF(2^6) \ {0} under group
    seen = set([0])
    reps = []
    for x in range(1, 64):
        if x in seen:
            continue
        reps.append(x)
        cur = x
        for _ in range(group_order):
            seen.add(cur)
            cur = rotl6(cur, 6 // group_order)

    # Number of output bits we must match (rest follow by equivariance!)
    n_out_bits = 6 // group_order  # 1 for Z_6, 2 for Z_3

    cnf = CNFBuilder("cadical195")

    # For each layer l (1..len(orbit_spec)), define generator mask vars L_l, R_l over available wires (0..st-1)
    L_layers = []
    R_layers = []
    for l_idx, typ in enumerate(orbit_spec):
        sz, st = layers[l_idx + 1]
        Lv = cnf.new_vars(st)
        if typ == "3B":
            # R = sigma^3(L) -> no new vars!
            Rv = [Lv[shift_wire(w, 3)] for w in range(st)]
            # Symmetry: L != 0
            cnf.add_clause(Lv)
        elif typ == "1" and group_order == 6:
            # L fixed by sigma^2, R = sigma(L)
            for w in range(st):
                w2 = shift_wire(w, 2)
                if w < w2:
                    cnf.add_clause([Lv[w], -Lv[w2]])
                    cnf.add_clause([-Lv[w], Lv[w2]])
            Rv = [Lv[shift_wire(w, 1)] for w in range(st)]
            cnf.add_clause(Lv)
        else:
            Rv = cnf.new_vars(st)
            if typ == "3A":
                # L, R fixed by sigma^3
                for w in range(st):
                    w3 = shift_wire(w, 3)
                    if w < w3:
                        cnf.add_clause([Lv[w], -Lv[w3]])
                        cnf.add_clause([-Lv[w], Lv[w3]])
                        cnf.add_clause([Rv[w], -Rv[w3]])
                        cnf.add_clause([-Rv[w], Rv[w3]])
            elif typ == "2A" or (typ == "1" and group_order == 3):
                # L, R fixed by sigma^2
                step = 2 if group_order == 6 else 1
                for w in range(st):
                    w2 = shift_wire(w, step)
                    if w < w2:
                        cnf.add_clause([Lv[w], -Lv[w2]])
                        cnf.add_clause([-Lv[w], Lv[w2]])
                        cnf.add_clause([Rv[w], -Rv[w2]])
                        cnf.add_clause([-Rv[w], Rv[w2]])
            cnf.add_clause(Lv)
            cnf.add_lex_lt(Lv, Rv)
        L_layers.append(Lv)
        R_layers.append(Rv)

    # Output linear combination vars for bit 0 (and bit 1 for Z_3) over all total_w wires
    O_vars = [cnf.new_vars(total_w) for _ in range(n_out_bits)]

    # Build constraints for ALL orbit reps directly (only 13 for Z_6, 21 for Z_3!)
    for x in reps:
        y = nb_inv6(x)
        # Wire values for input x
        wvals = [None] * total_w
        # First 6 wires are constants: create 2 fixed vars or handle directly
        c0 = cnf.new_var(); cnf.fix_var(c0, 0)
        c1 = cnf.new_var(); cnf.fix_var(c1, 1)
        for i in range(6):
            wvals[i] = c1 if ((x >> i) & 1) else c0

        for l_idx, typ in enumerate(orbit_spec):
            sz, st = layers[l_idx + 1]
            Lv = L_layers[l_idx]
            Rv = R_layers[l_idx]
            for s in range(sz):
                # Gate st+s has L = shift_wire(Lv, s), R = shift_wire(Rv, s)
                # Wait: shifting mask by +s means coefficient of wire w' is mask[shift_wire(w', -s)]
                l_terms = []
                r_terms = []
                for w in range(st):
                    wp = shift_wire(w, s)
                    # wire wp gets mask bit Lv[w] and Rv[w]
                    if wvals[wp] == c0:
                        continue
                    elif wvals[wp] == c1:
                        l_terms.append(Lv[w])
                        r_terms.append(Rv[w])
                    else:
                        l_terms.append(cnf.make_and(Lv[w], wvals[wp]))
                        r_terms.append(cnf.make_and(Rv[w], wvals[wp]))
                lv = cnf.make_xor_list(l_terms, 0)
                rv = cnf.make_xor_list(r_terms, 0)
                wvals[st + s] = cnf.make_and(lv, rv)

        # Output equations for ALL 6 bits of y = inv6(x) on this orbit representative!
        # By equivariance, matching all 6 bits on 1 rep per orbit matches all 6 bits on all 64 inputs!
        step_bits = 6 // group_order
        for ob in range(n_out_bits):
            for k in range(group_order):
                out_bit = (ob + k * step_bits) % 6
                oterms = []
                for w in range(total_w):
                    wp = shift_wire(w, k)
                    if wvals[wp] == c0:
                        continue
                    elif wvals[wp] == c1:
                        oterms.append(O_vars[ob][w])
                    else:
                        oterms.append(cnf.make_and(O_vars[ob][w], wvals[wp]))
                cnf.assert_xor_eq(oterms, (y >> out_bit) & 1)

    if max_conflicts > 0:
        cnf.solver.conf_budget(max_conflicts)
        res = cnf.solver.solve_limited()
    else:
        res = cnf.solve()

    dt = time.time() - t0
    if res is False:
        print(f"[{name}] CERTIFIED UNSAT in {dt:.3f}s (vars={cnf.nvars}, clauses={cnf.nclauses})", flush=True)
        return False
    elif res is None:
        print(f"[{name}] BUDGET HIT ({max_conflicts} conflicts) in {dt:.3f}s", flush=True)
        return None
    else:
        m = cnf.get_model()
        # Expand to flat M-gate SLP and verify EXHAUSTIVELY on all 64 inputs!
        flat_L, flat_R = [], []
        for l_idx, typ in enumerate(orbit_spec):
            sz, st = layers[l_idx + 1]
            Lv_bits = [m[v] for v in L_layers[l_idx]]
            Rv_bits = [m[v] for v in R_layers[l_idx]]
            for s in range(sz):
                lm, rm = 0, 0
                for w in range(st):
                    wp = shift_wire(w, s)
                    if Lv_bits[w]:
                        lm |= (1 << wp)
                    if Rv_bits[w]:
                        rm |= (1 << wp)
                flat_L.append(lm)
                flat_R.append(rm)
        flat_O = [0] * 6
        for ob in range(n_out_bits):
            base_o = [m[v] for v in O_vars[ob]]
            for k in range(group_order):
                out_bit = (ob + k * (6 // group_order)) % 6
                om = 0
                for w in range(total_w):
                    if base_o[w]:
                        om |= (1 << shift_wire(w, k))
                flat_O[out_bit] = om

        # Exhaustive 64-input verification!
        errs = 0
        for x in range(64):
            vec = x
            for g in range(M):
                lv = bin(vec & flat_L[g]).count("1") & 1
                rv = bin(vec & flat_R[g]).count("1") & 1
                if lv & rv:
                    vec |= (1 << (6 + g))
            y_got = 0
            for b in range(6):
                if bin(vec & flat_O[b]).count("1") & 1:
                    y_got |= (1 << b)
            if y_got != nb_inv6(x):
                errs += 1
        assert errs == 0, f"Equivariant inv6 verification failed: {errs} errs!"
        print(f"[{name}] *** EXACT VERIFIED {M}-AND inv6 BREAKTHROUGH (64/64 PASS) in {dt:.3f}s! ***", flush=True)
        sol = {
            "name": name, "M": M, "basis": "NB_g41_poly0x43",
            "orbit_spec": orbit_spec, "group_order": group_order,
            "L_masks": flat_L, "R_masks": flat_R, "O_masks": flat_O,
            "elapsed_s": dt,
        }
        (OUT_DIR / f"sat_{name}.json").write_text(json.dumps(sol, indent=2))
        return sol

# ============================================================================
# TARGET 4: Exact Stage-3 Compression on cubic_inverse130 (x^20, x^21) -> inv6
# ============================================================================
def solve_stage3_inv6(M3: int, include_x: bool = False, max_conflicts: int = 0):
    """
    Base wires: x^20 (6 bits in NB) + x^21 (2 bits in GF(4) subfield) [+ optionally x (6 bits)].
    Find M3 ANDs computing inv6(x) for all 64 inputs via CEGAR on CaDiCaL 1.9.5!
    Note: Voodoo achieves M3=8 (19-AND total). M3=7 => 18-AND! M3=6 => 17-AND! M3=5 => 16-AND! M3=4 => 15-AND!
    """
    t0 = time.time()
    # Build base wire table for all 64 inputs x (in NB)
    # x^21 in NB: check which 2 bits span x^21 (since x^21 in GF(4), (x^21)^4 = x^21 -> rotl6(v,2)=v, so bits 0,1 suffice!)
    base_rows = []
    for x in range(64):
        x20 = nb_pow6(x, 20)
        x21 = nb_pow6(x, 21)
        assert rotl6(x21, 2) == x21
        b21 = x21 & 3  # exact 2 bits of x^21 in NB!
        if include_x:
            row = x20 | (b21 << 6) | (x << 8)
        else:
            row = x20 | (b21 << 6)
        base_rows.append(row)
    n_base = 14 if include_x else 8
    tag = f"stage3_{'14w' if include_x else '8w'}_M3_{M3}"

    cnf = CNFBuilder("cadical195")
    L_vars, R_vars = [], []
    for k in range(M3):
        nw = n_base + k
        Lv = cnf.new_vars(nw)
        Rv = cnf.new_vars(nw)
        L_vars.append(Lv)
        R_vars.append(Rv)
        cnf.add_clause(Lv)
        cnf.add_lex_lt(Lv, Rv)
    O_vars = [cnf.new_vars(n_base + M3) for _ in range(6)]

    added = set([0])

    def add_row(x: int):
        if x in added:
            return
        added.add(x)
        brow = base_rows[x]
        y = nb_inv6(x)
        wvals = []
        for k in range(M3):
            l_terms = [L_vars[k][i] for i in range(n_base) if (brow >> i) & 1]
            r_terms = [R_vars[k][i] for i in range(n_base) if (brow >> i) & 1]
            for j in range(k):
                l_terms.append(cnf.make_and(L_vars[k][n_base + j], wvals[j]))
                r_terms.append(cnf.make_and(R_vars[k][n_base + j], wvals[j]))
            lv = cnf.make_xor_list(l_terms, 0)
            rv = cnf.make_xor_list(r_terms, 0)
            wvals.append(cnf.make_and(lv, rv))
        for b in range(6):
            oterms = [O_vars[b][i] for i in range(n_base) if (brow >> i) & 1]
            for k in range(M3):
                oterms.append(cnf.make_and(O_vars[b][n_base + k], wvals[k]))
            cnf.assert_xor_eq(oterms, (y >> b) & 1)

    # Seed 20 diverse rows
    for x in range(1, 21):
        add_row(x)

    rnd = 0
    while True:
        rnd += 1
        if max_conflicts > 0:
            cnf.solver.conf_budget(max_conflicts)
            res = cnf.solver.solve_limited()
        else:
            res = cnf.solve()
        if res is False:
            dt = time.time() - t0
            print(f"[{tag}] CERTIFIED UNSAT in {dt:.3f}s (rounds={rnd}, rows={len(added)}/64)", flush=True)
            return False
        if res is None:
            dt = time.time() - t0
            print(f"[{tag}] BUDGET HIT ({max_conflicts} conf) in {dt:.3f}s (rounds={rnd}, rows={len(added)}/64)", flush=True)
            return None
        m = cnf.get_model()
        Lm = [sum(m[v] << i for i, v in enumerate(Lv)) for Lv in L_vars]
        Rm = [sum(m[v] << i for i, v in enumerate(Rv)) for Rv in R_vars]
        Om = [sum(m[v] << i for i, v in enumerate(Ov)) for Ov in O_vars]
        errs = []
        for x in range(64):
            vec = base_rows[x]
            for k in range(M3):
                lv = bin(vec & Lm[k]).count("1") & 1
                rv = bin(vec & Rm[k]).count("1") & 1
                if lv & rv:
                    vec |= (1 << (n_base + k))
            yg = 0
            for b in range(6):
                if bin(vec & Om[b]).count("1") & 1:
                    yg |= (1 << b)
            if yg != nb_inv6(x):
                errs.append(x)
        if not errs:
            dt = time.time() - t0
            print(f"[{tag}] *** EXACT VERIFIED {11+M3}-AND inv6 BREAKTHROUGH (64/64 PASS) in {dt:.3f}s! ***", flush=True)
            sol = {"name": tag, "M3": M3, "total_ANDs": 11 + M3, "n_base": n_base,
                   "L_masks": Lm, "R_masks": Rm, "O_masks": Om, "elapsed_s": dt}
            (OUT_DIR / f"sat_{tag}.json").write_text(json.dumps(sol, indent=2))
            return sol
        for ex in errs[:3]:
            add_row(ex)

# ============================================================================
# Helper: extract bivectors of pure quadratic maps
# ============================================================================
def quadratic_bivecs_from_tt(n_in: int, out_tts: list):
    """Extract quadratic part as bitmask over pairs (i<j)."""
    pairs = [(i, j) for i in range(n_in) for j in range(i + 1, n_in)]
    bivecs = []
    for tt in out_tts:
        # Mobius transform to ANF
        anf = list(tt)
        for bit in range(n_in):
            step = 1 << bit
            for m in range(1 << n_in):
                if m & step:
                    anf[m] ^= anf[m ^ step]
        # Verify degree <= 2
        max_d = max((bin(m).count("1") for m, v in enumerate(anf) if v), default=0)
        assert max_d <= 2, f"Not pure quadratic: max_deg={max_d}"
        bv = 0
        for p_idx, (i, j) in enumerate(pairs):
            if anf[(1 << i) | (1 << j)]:
                bv |= (1 << p_idx)
        bivecs.append(bv)
    return bivecs

def get_joint8_bivecs():
    """Exact JOINT8 8->8 quadratic core from phase_inverse12 (Syed inverse_phase27)."""
    # Inputs (b, c) in GF(2^4)^2 (8 bits: b in bits 0..3, c in bits 4..7)
    # Outputs: (b^3 + c^3 + b*c^2, b^2*c + ...)? Wait: let's compute exact norm + trace terms
    # Actually read exact JOINT_GATES from Syed or verify from phase_inverse12!
    # In GF(2^4), b*c, b^2*c etc. Let's use the exact formula from inverse_phase27.py!
    # In GF((2^4)^3) mod y^3 + y + w? Let's compute b^2*c, b*c^2, b*c... wait:
    # From our earlier probe, JOINT8 = 13 ANDs from Syed's inverse_phase27.py!
    # Let's load exact JOINT_GATES directly from syed-asad-ali-v12/dqi_source.zip!
    import zipfile, re
    zpath = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-voodoo\vendor\syed-asad-ali-v12\dqi_source.zip"
    if not os.path.exists(zpath):
        zpath = "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-voodoo/vendor/syed-asad-ali-v12/dqi_source.zip"
    with zipfile.ZipFile(zpath) as zf:
        src = zf.read("dqi/phase_inverse12.py").decode() if "dqi/phase_inverse12.py" in zf.namelist() else None
        if src is None:
            for nm in zf.namelist():
                if nm.endswith("inverse_phase27.py"):
                    src = zf.read(nm).decode()
                    break
    ns = {}
    exec(src, ns)
    # Reconstruct 8->8 truth table of JOINT_GATES -> OUTPUT_MASKS
    # Check what names exist in ns
    return ns

# ============================================================================
# CLI Driver
# ============================================================================
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "quick"
    print(f"=== sat_forge_core.py mode={mode} ===", flush=True)

    if mode == "phase_inv6":
        tt = [nb_trace(nb_inv6(x)) for x in range(64)]
        print("Sanity check T=2 (must be UNSAT):", flush=True)
        solve_free_cz_phase("phase_inv6", 6, tt, T=2)
        print("ATTACK T=3 (beats 4-T SOTA!):", flush=True)
        solve_free_cz_phase("phase_inv6", 6, tt, T=3)

    elif mode == "inv6_z6":
        # Test ALL Z_6-equivariant partitions of M = 12, 13, 14, 15, 16, 17, 18!
        specs = [
            # M = 12
            ["6", "6"],
            ["3B", "3A", "6"],
            ["3B", "6", "3A"],
            # M = 13
            ["6", "6", "1"],
            ["6", "1", "6"],
            # M = 14
            ["6", "6", "2A"],
            ["6", "2A", "6"],
            ["2A", "6", "6"],
            ["3B", "3B", "2A", "6"],
            # M = 15 (THE LEGENDARY 15-AND TARGET!)
            ["6", "6", "3A"],
            ["6", "6", "3B"],
            ["6", "3A", "6"],
            ["6", "3B", "6"],
            ["3A", "6", "6"],
            ["3B", "6", "6"],
            ["3B", "3B", "3A", "6"],
            ["3B", "3B", "3B", "6"],
            ["3B", "3A", "3A", "6"],
            ["3B", "3A", "3B", "6"],
            ["3A", "3A", "3A", "6"],
            ["6", "3A", "3A", "3A"],
            ["6", "3B", "3A", "3A"],
            ["3B", "3B", "3A", "3A", "3A"],
            ["3B", "3B", "3A", "3B", "3A"],
            # M = 16
            ["6", "3B", "1", "6"],
            ["6", "2A", "2A", "6"],
            # M = 18
            ["6", "6", "6"],
        ]
        budget = int(sys.argv[2]) if len(sys.argv) > 2 else 300000
        for sp in specs:
            solve_equivariant_inv6(sp, group_order=6, max_conflicts=budget)

    elif mode == "inv6_z3":
        # Z_3 equivariant partitions: M = 12, 13, 14, 15!
        specs = [
            ["3", "3", "3", "3"],
            ["3", "3", "3", "3", "1"],
            ["3", "3", "3", "1", "3"],
            ["3", "3", "3", "3", "1", "1"],
            ["3", "3", "3", "1", "3", "1"],
            ["3", "3", "3", "3", "3"],
        ]
        budget = int(sys.argv[2]) if len(sys.argv) > 2 else 300000
        for sp in specs:
            solve_equivariant_inv6(sp, group_order=3, max_conflicts=budget)

    elif mode == "quad_exact":
        budget = int(sys.argv[2]) if len(sys.argv) > 2 else 500000
        # x^9 (norm to GF(8): 3 bits in NB, since x^9 fixed by rotl6(.,3) -> bits 0,1,2!)
        tt_x9 = [[(nb_pow6(x, 9) >> b) & 1 for x in range(64)] for b in range(3)]
        bv_x9 = quadratic_bivecs_from_tt(6, tt_x9)
        print("Testing x^9 (3 bits, norm GF(2^6)->GF(2^3)):", flush=True)
        for m in [4, 5, 6]:
            if solve_pure_quadratic_sat("x9_norm", 6, bv_x9, M=m, max_conflicts=budget):
                break
        # x^5 (6 bits, Stage 1 of cubic_inverse130 = 8 ANDs)
        tt_x5 = [[(nb_pow6(x, 5) >> b) & 1 for x in range(64)] for b in range(6)]
        bv_x5 = quadratic_bivecs_from_tt(6, tt_x5)
        print("Testing x^5 (6 bits, current SOTA = 8 ANDs):", flush=True)
        for m in [6, 7]:
            solve_pure_quadratic_sat("x5_quad", 6, bv_x5, M=m, max_conflicts=budget)
        # x^3 (6 bits, cubic squaring)
        tt_x3 = [[(nb_pow6(x, 3) >> b) & 1 for x in range(64)] for b in range(6)]
        bv_x3 = quadratic_bivecs_from_tt(6, tt_x3)
        print("Testing x^3 (6 bits):", flush=True)
        for m in [6, 7, 8]:
            if solve_pure_quadratic_sat("x3_quad", 6, bv_x3, M=m, max_conflicts=budget):
                break

    elif mode == "stage3":
        budget = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
        for inc in [False, True]:
            for m3 in [6, 7]:
                solve_stage3_inv6(m3, include_x=inc, max_conflicts=budget)

    elif mode == "leaf_phase12":
        # <B, inv4(C)> over GF(2^4)^2 (8 bits: B in 0..3, C in 4..7)
        tt = []
        for x in range(256):
            b = x & 15
            c = (x >> 4) & 15
            ic = gf4_inv(c)
            tt.append(bin(b & ic).count("1") & 1)
        solve_free_cz_phase("leaf_phase12", 8, tt, T=4,
                            init_rows=[1, 2, 4, 8, 16, 17, 18, 20, 24, 33, 34, 36, 48, 51, 65, 85, 102, 129, 170, 204, 240, 255])

    elif mode == "joint8":
        budget = int(sys.argv[2]) if len(sys.argv) > 2 else 500000
        # Reconstruct exact JOINT8 (8->8) from Syed's inverse_phase27:
        # In GF(2^4) mod 0x13:
        # Let's check exact keys of inverse_phase27.py
        ns = get_joint8_bivecs()
        print("inverse_phase27 keys:", [k for k in ns.keys() if not k.startswith("__")], flush=True)

if __name__ == "__main__":
    main()
