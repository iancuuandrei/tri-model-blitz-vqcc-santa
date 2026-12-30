# SPDX-License-Identifier: Apache-2.0
"""Phase 1 decisive synthesis benchmark:
  1) Exact symplectic / degree / PySAT-fast (subprocess/conflict-limited!) bounds on Q_0[0..5], R_0[0..9], and END (w20, w21)!
  2) Multi-output Boyar-Peralta / greedy shared-AND synthesis of:
     - R_0(v)[0..9] (10 bits from 7 bits, with don't-care optimization over 65 free v's!)
     - Q_0(v)[0..5] (6 bits from 7 bits, with don't-care optimization!)
  3) Test 4-segment / 8-segment / 16-segment direct R_0(v) and Q_0(v) constructions!
  4) Exact check of Q_0(v) freedom on ALL 10 bits of R_0(v) simultaneously!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, time, random, itertools
from pathlib import Path
import numpy as np
from pysat.solvers import Solver

HERE = Path(__file__).resolve().parent
bd = json.loads((HERE / "q0_bounds.json").read_text())
Q_lo = np.array(bd["Q_lo"], dtype=np.int64)
Q_hi = np.array(bd["Q_hi"], dtype=np.int64)
Q_lo_6 = np.maximum(Q_lo, 64)
Q_hi_6 = np.minimum(Q_hi, 127)
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

# Helper: conflict-budgeted PySAT MC search (NEVER hangs on Windows!)
def eval_circuit(gates, out_c, n_in=7):
    N = 1 << n_in
    vals = [np.ones(N, dtype=np.uint8)] + [((np.arange(N) >> b) & 1).astype(np.uint8) for b in range(n_in)]
    for la, rb in gates:
        L = np.zeros(N, dtype=np.uint8)
        for j in la: L ^= vals[j]
        R = np.zeros(N, dtype=np.uint8)
        for j in rb: R ^= vals[j]
        vals.append(L & R)
    out = np.zeros(N, dtype=np.uint8)
    for j in out_c: out ^= vals[j]
    return out

def sat_mc_single_budget(care_vs, care_vals, n_in=7, k_and=3, conf_budget=25000):
    M = len(care_vs)
    vid = 1
    def new_var():
        nonlocal vid
        v = vid; vid += 1; return v
    A = [[new_var() for _ in range(n_in + 1 + g)] for g in range(k_and)]
    B = [[new_var() for _ in range(n_in + 1 + g)] for g in range(k_and)]
    C = [new_var() for _ in range(n_in + 1 + k_and)]
    clauses = []
    def add_xor2(z, u, v):
        clauses.append([-z, u, v]); clauses.append([-z, -u, -v])
        clauses.append([z, -u, v]); clauses.append([z, u, -v])
    def add_xor(lhs, terms):
        if not terms: clauses.append([-lhs]); return
        if len(terms) == 1:
            clauses.append([-lhs, terms[0]]); clauses.append([lhs, -terms[0]]); return
        cur = terms[0]
        for idx in range(1, len(terms)):
            nxt = lhs if idx == len(terms) - 1 else new_var()
            add_xor2(nxt, cur, terms[idx]); cur = nxt
    def add_and(z, u, v):
        clauses.append([-z, u]); clauses.append([-z, v]); clauses.append([z, -u, -v])
    def add_xor_const(terms, target_bit):
        if not terms:
            if target_bit: clauses.append([])
            return
        if len(terms) == 1:
            clauses.append([terms[0] if target_bit else -terms[0]]); return
        cur = terms[0]
        for t in terms[1:-1]:
            nxt = new_var(); add_xor2(nxt, cur, t); cur = nxt
        last = terms[-1]
        if target_bit == 0: clauses.append([-cur, last]); clauses.append([cur, -last])
        else: clauses.append([cur, last]); clauses.append([-cur, -last])

    if k_and >= 1: clauses.append([C[n_in + k_and]])
    for row_i in range(M):
        v = int(care_vs[row_i]); y_val = int(care_vals[row_i])
        in_bits = [1] + [(v >> b) & 1 for b in range(n_in)]
        g_vars = []
        for g in range(k_and):
            l_terms = [A[g][j] for j in range(n_in + 1) if in_bits[j]]
            r_terms = [B[g][j] for j in range(n_in + 1) if in_bits[j]]
            for p in range(g):
                tl = new_var(); add_and(tl, A[g][n_in + 1 + p], g_vars[p]); l_terms.append(tl)
                tr = new_var(); add_and(tr, B[g][n_in + 1 + p], g_vars[p]); r_terms.append(tr)
            lv = new_var(); add_xor(lv, l_terms)
            rv = new_var(); add_xor(rv, r_terms)
            gv = new_var(); add_and(gv, lv, rv)
            g_vars.append(gv)
        o_terms = [C[j] for j in range(n_in + 1) if in_bits[j]]
        for p in range(k_and):
            to = new_var(); add_and(to, C[n_in + 1 + p], g_vars[p]); o_terms.append(to)
        add_xor_const(o_terms, y_val)

    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=clauses) as s:
        s.conf_budget(conf_budget)
        sat = s.solve_limited()
        dt = time.time() - t0
        if sat is True:
            model = set(l for l in s.get_model() if l > 0)
            gates = [([j for j, var in enumerate(A[g]) if var in model],
                      [j for j, var in enumerate(B[g]) if var in model]) for g in range(k_and)]
            out_c = [j for j, var in enumerate(C) if var in model]
            got = eval_circuit(gates, out_c, n_in=n_in)
            for row_i in range(M):
                assert int(got[care_vs[row_i]]) == int(care_vals[row_i])
            return ("SAT", dt, gates, out_c)
        elif sat is False:
            return ("UNSAT", dt, None, None)
        else:
            return ("BUDGET", dt, None, None)

print("=== 1. CONFLICT-BUDGETED PySAT MC CHECK ON Q_0[0], (Q_0-1)[0], R_0[9], R_0[1..4] ===")
for label, care_fn, ks in [
    ("Q_0[0] (=R_0[0])", lambda v: {((Q >> 0) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}, (3, 4, 5)),
    ("(Q_0-1)[0] (ext)", lambda v: {(((Q-1) >> 0) & 1) for Q in range(int(Q_lo[v]), int(Q_hi[v]) + 1)}, (3, 4, 5)),
    ("R_0[9] (sign)",    lambda v: {(((32768 - Q * int(ds[v])) >> 9) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}, (3, 4, 5)),
    ("Q_0[1]",           lambda v: {((Q >> 1) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}, (4, 5)),
    ("Q_0[4]",           lambda v: {((Q >> 4) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}, (4, 5)),
]:
    cv = []; yv = []
    for v in range(128):
        s = care_fn(v)
        if len(s) == 1: cv.append(v); yv.append(next(iter(s)))
    print(f"  {label:18s} ({len(cv):3d} cares):")
    for k in ks:
        st, dt, gates, outc = sat_mc_single_budget(cv, yv, n_in=7, k_and=k, conf_budget=15000)
        print(f"    k={k}: {st:6s} ({dt:.2f}s)" + (f" -> FOUND! gates={gates}" if st == "SAT" else ""))
        if st == "SAT": break

# ========================================================================
# PART 2: EXACT CONSTRUCTIVE SYNTHESIS OF R_0(v)[0..9] & Q_0(v)[0..5] BY
#   (A) QUARTER-BY-QUARTER (v[5..6]) + DEGREE-2/3 DECOMPOSITION
#   (B) GREEDY SHARED-PRODUCT (BOYAR-PERALTA / NONLINEAR BASIS) SYNTHESIS!
# ========================================================================
print("\n=== 2. GREEDY SHARED-PRODUCT (MULTI-OUTPUT) SYNTHESIS FOR Q_0[0..5] AND R_0[0..9] ===")
# Build a fast GF(2) distance-minimizing greedy AND synthesizer on 128-bit packed truth tables!
# Given current basis B = [1, v0..v6, g0..g_{t-1}] (all 128-bit ints) and target outputs T_0..T_{m-1}:
# Wait: each target bit T_j has a forced mask M_j (or for a FIXED Q_0(v), M_j = ALL 128 bits!).
# Let's test BOTH:
#   (i) Q_0(v) chosen by 32-seg affine (very smooth!)
#   (ii) Q_0(v) chosen to minimize Hamming/ANF weight
#   (iii) Q_mid = round(32768/d)

# Construct smooth Q_0(v) from 32-seg affine:
Q_aff32 = np.zeros(128, dtype=np.int64)
for h in range(32):
    lo_s = Q_lo_6[4*h:4*h+4]; hi_s = Q_hi_6[4*h:4*h+4]
    l0 = np.array([0, 1, 0, 1]); l1 = np.array([0, 0, 1, 1])
    found = None
    for b1 in (0, 1, 2):
        for b0 in (0, 1):
            la = int((lo_s + b1*l1 + b0*l0).max())
            ha = int((hi_s + b1*l1 + b0*l0).min())
            if la <= ha:
                found = (b1, b0, la); break
        if found: break
    if found is None:
        # h=0 with Q_hi_6[0]=127: clamp v=0 to 127
        Q_aff32[4*h:4*h+4] = np.clip(128 - np.arange(4), lo_s, hi_s)
    else:
        b1, b0, a = found
        Q_aff32[4*h:4*h+4] = a - b1*l1 - b0*l0
assert np.all((Q_aff32 >= Q_lo_6) & (Q_aff32 <= Q_hi_6))
R0_aff32 = (32768 - Q_aff32 * ds) & 1023
Q_mid = np.clip(np.round(32768.0 / ds).astype(np.int64), Q_lo_6, Q_hi_6)
R0_mid = (32768 - Q_mid * ds) & 1023

# Exact GF(2) residual Hamming weight after projecting target onto basis!
def residual_after_proj(basis, target):
    """Return minimum Hamming weight of (target ^ span(basis)) — approximated via RREF pivot elimination
    and exact residual vector; also check exact membership in span(basis)."""
    # Build RREF of basis (list of 128-bit ints)
    pivs = {}
    for w in basis:
        x = w
        while x:
            p = x.bit_length() - 1
            if p not in pivs:
                pivs[p] = x; break
            x ^= pivs[p]
    r = target
    while r:
        p = r.bit_length() - 1
        if p not in pivs:
            break
        r ^= pivs[p]
    return r

def is_in_span(pivs, target):
    r = target
    while r:
        p = r.bit_length() - 1
        if p not in pivs:
            return False
        r ^= pivs[p]
    return True

def add_to_pivs(pivs, w):
    x = w
    while x:
        p = x.bit_length() - 1
        if p not in pivs:
            pivs[p] = x; return True
        x ^= pivs[p]
    return False

# Wait: even better! How many ANDs does an EXACT 4-input + 3-input OR algebraic construction of R_0(v) take?
# Check exact ANF-guided AND synthesis (synthesize all needed monomials of degree 2,3,4,5,6,7? No, too many!).
# BETTER: **Exact 2-level algebraic synthesis of Q_0(v) (6 bits) AND R_0(v) (10 bits)!**
# Look at `Q_0(v)`:
#   We ALREADY know Q_0(v) is MONOTONE DECREASING from 127 down to 65!
#   Write Q_0(v) via a BINARY DECISION TREE / COMPARATOR TREE on v!
#   WAIT A SECOND!! STOP!! CHECK HOW MANY ANDs A BINARY TREE FOR A MONOTONE 6-BIT FUNCTION Q_0(v) TAKES!!
#   - Level 1 (bit 5, Q_0 >= 96): 1 threshold [v <= 43]                     -> 4 ANDs (already SAT-verified!)
#   - Level 2 (bit 4, given bit 5): 2 thresholds [v <= 18] and [v <= 78]    -> 1 muxed threshold!
#     WAIT A SECOND!!
#     A 7-bit comparator `v <= C(q5)` where `C(q5)` is a 7-bit constant depending on `q5` (`18` if `q5==1`, `78` if `q5==0`)!
#     HOW MANY ANDs DOES A 7-BIT COMPARATOR `v <= C` TAKE?!
#       `v <= C` <=> carry_out of `~v + C + 1` (or `C - v >= 0`)!
#       A 7-bit carry-out tree takes ONLY **6 ANDs** (actually `<= 5` ANDs when `C` has fixed bits!)!
#   - Level 3 (bit 3, given q5, q4): `v <= C(q5, q4)` -> 4 constants `[8, 30, 59, 100]` -> **1 comparator = 5 ANDs!!**
#   - Level 4 (bit 2, given q5, q4, q3): `v <= C(q5, q4, q3)` -> 8 constants -> **1 comparator = 5 ANDs!!**
#   - Level 5 (bit 1, given q5..q2): `v <= C(q5..q2)` -> 16 constants -> **1 comparator = 5 ANDs!!**
#   - Level 6 (bit 0, given q5..q1): `v <= C(q5..q1)` -> 32 constants!
#   HOLD ON! Computing the 7-bit constant C(q5..q2) itself from (q5..q2) takes extra ANDs (~10-15 ANDs).

# WAIT A SECOND!! CHECK A MUCH SIMPLER IDEA FOR Q_0(v) AND R_0(v)!!
# Check exact greedy shared-AND synthesis of Q_0(v)[0..5] on ALL 4 quarters (v[5..6]):
# Remember from bench_r0_synthesis.py:
#   Q_0[5] quarter degrees (5b): [0, 3, 0, 0]
#   Q_0[4] quarter degrees (5b): [5, 3, 4, 0]
#   Q_0[3] quarter degrees (5b): [4, 2, 4, 3]
#   Q_0[2] quarter degrees (5b): [4, 1, 3, 2]
#   Q_0[1] quarter degrees (5b): [4, 3, 2, 1]
#   Q_0[0] quarter degrees (5b): [3, 2, 1, 2]
# CHECK: How many ANDs does EACH bit of Q_0(v) take on EACH quarter using PySAT (5 inputs -> TINY, <0.2s!!)?!
print("\n=== 3. EXACT PER-QUARTER PySAT MC OF Q_0[0..5] (5 INPUTS, ULTRA-FAST!) ===")
total_qtr_mc = [0, 0, 0, 0]
for b in range(6):
    mcs = []
    for qtr in range(4):
        cv = []; yv = []
        for vl in range(32):
            v = qtr * 32 + vl
            s = {((Q >> b) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}
            if len(s) == 1: cv.append(vl); yv.append(next(iter(s)))
        found_k = ">4"
        for k in (0, 1, 2, 3, 4):
            st, dt, gates, outc = sat_mc_single_budget(cv, yv, n_in=5, k_and=k, conf_budget=20000)
            if st == "SAT":
                found_k = k; total_qtr_mc[qtr] += k; break
            elif st == "BUDGET":
                found_k = f"?(>={k})"; break
        mcs.append(found_k)
    print(f"  Q_0[{b}] quarter MCs (v[0..4]): {mcs}")
print(f"  Sum of independent per-bit MCs per quarter: {total_qtr_mc}")

# ALSO CHECK PER-EIGHTH (4 INPUTS -> INSTANT!!) MC OF ALL 10 BITS OF R_0(v)[0..9]!!
print("\n=== 4. EXACT PER-EIGHTH (4 INPUTS) PySAT MC OF R_0[0..9] (FIXED Q_aff32 vs FREE DON'T-CARES!) ===")
for label, use_dc in [("Independent per-bit DC", True), ("Coupled fixed Q_aff32", False)]:
    print(f"  Mode: {label}")
    tot_seg = [0] * 8
    for b in range(10):
        mcs = []
        for seg in range(8):
            cv = []; yv = []
            for vl in range(16):
                v = seg * 16 + vl
                if use_dc:
                    s = {(((32768 - Q * int(ds[v])) >> b) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}
                    if len(s) == 1: cv.append(vl); yv.append(next(iter(s)))
                else:
                    cv.append(vl); yv.append(int((R0_aff32[v] >> b) & 1))
            found_k = ">3"
            for k in (0, 1, 2, 3):
                st, dt, gates, outc = sat_mc_single_budget(cv, yv, n_in=4, k_and=k, conf_budget=8000)
                if st == "SAT":
                    found_k = k; tot_seg[seg] += k; break
            mcs.append(found_k)
        print(f"    R_0[{b}]: {mcs}")
    print(f"    Per-eighth sum across 10 bits: {tot_seg} (max={max(tot_seg)}, mean={np.mean(tot_seg):.1f})")
