#!/usr/bin/env python3
"""Fast targeted synthesis for Q35 m=7 MAIN + END components:
1. Find verified 29-bit POST_Q2_STUMP & p9 (without q17)!
2. Test CaDiCaL SAT for width-2 Family-S0 (0 extra T) and Family-S1 (+0.5 T) circuits for SPEC[16..13] and w22!
3. Check w22 without q18 (using w23) and check 1-clean-wire q18/q19/w23 costs!
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path
from pysat.solvers import Solver

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import core, formulae, reduced, scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from class_opt import one_product

# ==================== 1. Find 29-bit POST_Q2_STUMP ====================
print("=== 1. Searching 29-bit POST_Q2_STUMP (no q17) ===", flush=True)
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
h_cor = folded.correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X29 = np.column_stack([np.ones(255, dtype=np.int64)] + post29)

def map30_to_29(m):
    assert ((m >> 28) & 1) == 0
    return (m & ((1 << 28) - 1)) | ((m >> 29) << 28)

Q1_29 = tuple(map30_to_29(m) for m in scale.POST_Q1)
q1_v = scale._mask_eval(X29, Q1_29[0]) ^ (scale._mask_eval(X29, Q1_29[1]) & scale._mask_eval(X29, Q1_29[2]))
surv = np.flatnonzero(q1_v == 1)
tgt = (k_orig[surv] >= 8).astype(np.uint8)
Xs = X29[surv].astype(np.uint8)  # (132, 30)

# Pack rows as 30-bit ints and cols as 132-bit ints for super-fast GF(2) ops!
row_ints = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(len(surv))]
col_ints = [sum(int(Xs[i, j]) << i for i in range(len(surv))) for j in range(30)]
tgt_int = sum(int(tgt[i]) << i for i in range(len(surv)))

def solve_subset_affine(mask_rows, y_bits):
    # Return 30-bit coeff mask m such that (X[i] . m) == y[i] for all i with (mask_rows>>i)&1, else None
    # Gaussian elimination on columns restricted to mask_rows
    c_sub = [c & mask_rows for c in col_ints]
    y_sub = y_bits & mask_rows
    return solve(c_sub, y_sub)

def find_nullspace_vec(mask_rows):
    # Find all nonzero 30-bit m such that (X[i] . m) == 0 for all i in mask_rows
    basis = {}
    for i in range(len(surv)):
        if not ((mask_rows >> i) & 1):
            continue
        r = row_ints[i]
        while r:
            p = r.bit_length() - 1
            if p not in basis:
                basis[p] = r
                break
            r ^= basis[p]
    # Back-substitute basis
    pivs = sorted(basis.keys())
    for p in pivs:
        for q in pivs:
            if q > p and ((basis[q] >> p) & 1):
                basis[q] ^= basis[p]
    free = [j for j in range(30) if j not in basis]
    vecs = []
    for f in free:
        v = 1 << f
        for p, r in basis.items():
            if (r >> f) & 1:
                v |= 1 << p
        vecs.append(v)
    return vecs

def eval_mask_132(m):
    res = 0
    for j in range(30):
        if (m >> j) & 1:
            res ^= col_ints[j]
    return res

def find_post_q2_stump_29():
    rng = random.Random(12345)
    all_mask = (1 << len(surv)) - 1
    # Hill climb L0_b to weight <= 29 errors on surv (using 1-bit + 2-bit flips on 30-bit coeff)
    for restart in range(200):
        # Start from exact solution on 29 random rows
        sub = rng.sample(range(len(surv)), 29)
        sm = sum(1 << i for i in sub)
        m0 = solve_subset_affine(sm, tgt_int)
        if m0 is None:
            continue
        err = eval_mask_132(m0) ^ tgt_int
        w = err.bit_count()
        # Greedy 1-bit descent
        improved = True
        while improved:
            improved = False
            best_j = -1; best_w = w
            for j in range(30):
                nw = (err ^ col_ints[j]).bit_count()
                if nw < best_w:
                    best_w = nw; best_j = j
            if best_j >= 0:
                m0 ^= (1 << best_j)
                err ^= col_ints[best_j]
                w = best_w
                improved = True
        # Also try 2-bit moves if w > 28
        if w > 28:
            for j1 in range(30):
                e1 = err ^ col_ints[j1]
                for j2 in range(j1 + 1, 30):
                    nw = (e1 ^ col_ints[j2]).bit_count()
                    if nw < w:
                        m0 ^= (1 << j1) | (1 << j2)
                        err = e1 ^ col_ints[j2]
                        w = nw
                        if w <= 28: break
                if w <= 28: break
        if w > 29:
            continue
        # Find affine form w2 == 1 on ALL err rows -> i.e. (w2 ^ 1) == 0 on ALL err rows!
        # Wait: w2 == 1 on err means (const_bit=1 ^ linear) = 0 on err -> any nullspace vec with bit 0 == 1?
        # No, ANY nullspace vec v on err has v.X[i] == 0 on err -> so (v ^ 1).X[i] == 1 on err!
        ns = find_nullspace_vec(err)
        if not ns:
            continue
        # Try random combinations of ns (with bit 0 flipped -> w2 == 1 on err!)
        for _ in range(min(16, 1 << len(ns))):
            v = 0
            for bv in ns:
                if rng.getrandbits(1): v ^= bv
            if v == 0 or v == 1:
                continue
            w2_m = v ^ 1
            w2_val = eval_mask_132(w2_m)
            assert (err & ~w2_val) == 0
            # Now we need err on (w2_val) to be rank-1 quadratic: L0_m ^ (La & Lb)!
            # Equivalent to: find affine L0_m on W1 = w2_val such that err2 = (err ^ L0_m) & W1 has rank <= 29,
            # so there is La == 1 on err2 AND Lb == err2 on (W1 & La)!!
            #Wait: on W1 (~70 rows), err ALREADY has weight <= 29!!
            # If we set L0_m = 0? No, if err ALREADY has weight <= 29 on W1, wait:
            # We just need La == 1 on err2 AND on (W1 & La), err2 is AFFINE (Lb)!!
            # Even better: pick ANY La with La == 1 on (err & W1) (we ALREADY HAVE `ns`! Pick ANOTHER vec u from ns -> La = u ^ 1!!)
            #Wait: if La = u ^ 1 is 1 on err AND 0 on ~half of W1, then on (W1 & La) there are only ~45 rows!
            # Better: try hill-climbing L0_m on W1 so err2 = (err ^ L0_m) & W1 has small weight (<= 22),
            # then check if there exists La == 1 on err2 such that err2 is affine on (W1 & La)!!
            w1_idx = [i for i in range(len(surv)) if (w2_val >> i) & 1]
            # Try 30 restarts of L0_m on W1
            for _t in range(40):
                sub2 = rng.sample(w1_idx, min(28, len(w1_idx)))
                l0m = solve_subset_affine(sum(1 << i for i in sub2), err)
                if l0m is None: continue
                e2 = (err ^ eval_mask_132(l0m)) & w2_val
                # Greedy descent on W1
                while True:
                    bj = -1; bw = e2.bit_count()
                    for j in range(30):
                        nw = (e2 ^ (col_ints[j] & w2_val)).bit_count()
                        if nw < bw: bw = nw; bj = j
                    if bj < 0: break
                    l0m ^= (1 << bj); e2 ^= (col_ints[bj] & w2_val)
                if e2.bit_count() > 28:
                    continue
                ns2 = find_nullspace_vec(e2)
                if not ns2:
                    continue
                for _k in range(min(32, 1 << len(ns2))):
                    u = 0
                    for bv in ns2:
                        if rng.getrandbits(1): u ^= bv
                    if u == 0 or u == 1: continue
                    la_m = u ^ 1
                    la_val = eval_mask_132(la_m)
                    assert (e2 & ~la_val) == 0
                    # Check if e2 is affine on (w2_val & la_val)!
                    lb_m = solve_subset_affine(w2_val & la_val, e2)
                    if lb_m is not None:
                        # Check linear independence of (w2_m, la_m, lb_m) for _ccz_affine_triple!
                        a0, a1, a2 = w2_m >> 1, la_m >> 1, lb_m >> 1
                        if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
                            stump = (m0, w2_m, l0m, la_m, lb_m)
                            # Verify on ALL 255 rows!
                            q2_v = scale._mask_eval(X29, m0) ^ (
                                scale._mask_eval(X29, w2_m) & (
                                    scale._mask_eval(X29, l0m) ^ (
                                        scale._mask_eval(X29, la_m) & scale._mask_eval(X29, lb_m)
                                    )
                                )
                            )
                            assert np.array_equal(q1_v & q2_v, (k_orig >= 8).astype(np.int64))
                            print(f"  FOUND 29-BIT POST_Q2_STUMP on restart {restart}! masks={stump}", flush=True)
                            return stump
    return None

t0 = time.time()
stump29 = find_post_q2_stump_29()
print(f"  Search took {time.time()-t0:.2f}s, found={stump29 is not None}", flush=True)

# ==================== 2. CaDiCaL SAT for 2-clean-wire SPEC[16..13] ====================
print("\n=== 2. Synthesizing 2-clean-wire SPEC[16..13] via CaDiCaL ===", flush=True)

def get_spec_care_set(t):
    # Extract exact input->output care set of SPEC[t] by running reduced.rotate AND filtering by reachable states!
    g = reduced.SPEC[t]
    n = g[1]
    c = core.Tape(36); ins = list(range(n)); piv = n; c.free = [25, 26, 27]
    reduced.rotate(c, ins, piv, g)
    s = core.K.Sim(1 << n, 36)
    s.set_word(ins, np.arange(1 << n, dtype=np.int64))
    s.run(c.ops)
    tt = s.q[piv].astype(int)
    # Wait: if we match ALL 2^n inputs (100% truth-table identical to reduced.SPEC[t]), it is guaranteed
    # drop-in equivalent on EVERY input with zero risk of missing a care state!
    # Also compute exact reachable care set from reduced.py just in case full 2^n is UNSAT!
    return n, tt

def sat_synth_2wire(n, tt, cares, mode, n_out_prods=1, timeout_s=15.0):
    """Synthesize a 2-clean-wire circuit for f(x_0..x_{n-1}) on cares:
    mode == 'S0': (0.0 T overhead, 0 CANDC!)
      a = L0a(x) & L0b(x)           (1 AND, erased via HMR+CZ = 0 T!)
      b = L1a(x) & L1b(x)           (1 AND, independent of a! erased via HMR+CZ = 0 T!)
      a' = a ^ (L2a(x, b) & L2b(x, b))  (1 AND, overwrites a! HMR(a') = 0 T since a'=P0(x)^P2(x,b)!)
      out = Lin(x, b, a') ^ sum_{r=0}^{n_out_prods-1} O_{r,a}(x, b, a') & O_{r,b}(x, b, a')
    mode == 'S1': (+0.5 T overhead, shear.py style!)
      a = L0a(x) & L0b(x)           (1 AND)
      b = a ^ (L1a(x, a) & L1b(x, a))   (1 AND)
      a' = a ^ (L2a(x, b) & L2b(x, b))  (1 AND, overwrites a! HMR(a') = 0 T!)
      out = Lin(x, b, a') ^ sum_{r=0}^{n_out_prods-1} O_{r,a}(x, b, a') & O_{r,b}(x, b, a')
      (HMR(b) uses CANDC(P0(x)) -> +0.5 T!)
    mode == 'S0_3': ONLY 2 hidden ANDs (total 3+n_out_prods-1 = 3 T on 2 clean wires!)
      a = L0a(x) & L0b(x)
      b = L1a(x, a) & L1b(x, a)
      out = Lin(x, a, b) ^ sum O_r(x, a, b)
    """
    pts = list(cares)
    M = len(pts)
    nxt = [1]
    def var():
        v = nxt[0]; nxt[0] += 1; return v

    clauses = []
    def add_xor(vs, rhs=0):
        # Tseitin XOR chain for len(vs)
        if not vs:
            if rhs: clauses.append([])
            return
        cur = vs[0]
        for w in vs[1:]:
            t = var()
            clauses.extend([[-t, cur, w], [-t, -cur, -w], [t, cur, -w], [t, -cur, w]])
            cur = t
        clauses.append([cur] if rhs else [-cur])

    def xor_expr(coeffs, vals):
        # Return var representing XOR of (coeffs[j] & vals[j]) where coeffs[j] is SAT var, vals[j] is 0/1 or SAT var
        terms = []
        for c_v, x_v in zip(coeffs, vals):
            if isinstance(x_v, int) and x_v in (0, 1):
                if x_v == 1:
                    terms.append(c_v)
            else:
                # product of two SAT vars c_v & x_v
                p = var()
                clauses.extend([[-p, c_v], [-p, x_v], [p, -c_v, -x_v]])
                terms.append(p)
        if not terms:
            z = var(); clauses.append([-z]); return z
        cur = terms[0]
        for w in terms[1:]:
            t = var()
            clauses.extend([[-t, cur, w], [-t, -cur, -w], [t, cur, -w], [t, -cur, w]])
            cur = t
        return cur

    def and_var(u, v):
        p = var()
        clauses.extend([[-p, u], [-p, v], [p, -u, -v]])
        return p

    def xor2(u, v):
        t = var()
        clauses.extend([[-t, u, v], [-t, -u, -v], [t, u, -v], [t, -u, v]])
        return t

    # Allocate parameter bits (const + inputs)
    def mk_lin(k):
        return [var() for _ in range(k + 1)]  # [const, c_0, ..., c_{k-1}]

    # Gate 0: a = P0(x) (depends on x_0..x_{n-1})
    g0a, g0b = mk_lin(n), mk_lin(n)
    if mode == 'S0':
        g1a, g1b = mk_lin(n), mk_lin(n)
        g2a, g2b = mk_lin(n + 1), mk_lin(n + 1)  # inputs: x + [b]
        n_fin = n + 2  # x + [b, a']
    elif mode == 'S1':
        g1a, g1b = mk_lin(n + 1), mk_lin(n + 1)  # inputs: x + [a]
        g2a, g2b = mk_lin(n + 1), mk_lin(n + 1)  # inputs: x + [b]
        n_fin = n + 2  # x + [b, a']
    elif mode == 'S0_3':
        g1a, g1b = mk_lin(n + 1), mk_lin(n + 1)  # inputs: x + [a]
        n_fin = n + 2  # x + [a, b]
    outs_ab = [(mk_lin(n_fin), mk_lin(n_fin)) for _ in range(n_out_prods)]
    out_lin = mk_lin(n_fin)

    for p_idx, x_int in enumerate(pts):
        xv = [1] + [(x_int >> j) & 1 for j in range(n)]
        a0 = and_var(xor_expr(g0a, xv), xor_expr(g0b, xv))
        if mode == 'S0':
            b0 = and_var(xor_expr(g1a, xv), xor_expr(g1b, xv))
            xb = xv + [b0]
            p2 = and_var(xor_expr(g2a, xb), xor_expr(g2b, xb))
            ap = xor2(a0, p2)
            fin = xv + [b0, ap]
        elif mode == 'S1':
            xa = xv + [a0]
            p1 = and_var(xor_expr(g1a, xa), xor_expr(g1b, xa))
            b0 = xor2(a0, p1)
            xb = xv + [b0]
            p2 = and_var(xor_expr(g2a, xb), xor_expr(g2b, xb))
            ap = xor2(a0, p2)
            fin = xv + [b0, ap]
        elif mode == 'S0_3':
            xa = xv + [a0]
            b0 = and_var(xor_expr(g1a, xa), xor_expr(g1b, xa))
            fin = xv + [a0, b0]
        terms = [xor_expr(out_lin, fin)]
        for oa, ob in outs_ab:
            terms.append(and_var(xor_expr(oa, fin), xor_expr(ob, fin)))
        add_xor(terms, int(tt[x_int]))

    with Solver(name="cadical195", bootstrap_with=clauses) as s:
        # Use conflict budget to bound runtime cleanly
        s.conf_budget(150000)
        res = s.solve_limited()
        if res is True:
            mod = set(v for v in s.get_model() if v > 0)
            def dec(lst): return [int(v in mod) for v in lst]
            sol = {"mode": mode, "n": n, "g0": (dec(g0a), dec(g0b)), "g1": (dec(g1a), dec(g1b)),
                   "outs": [(dec(oa), dec(ob)) for oa, ob in outs_ab], "lin": dec(out_lin)}
            if mode in ('S0', 'S1'):
                sol["g2"] = (dec(g2a), dec(g2b))
            return True, sol
        return res, None

for t in (16, 15, 14, 13):
    n, tt = get_spec_care_set(t)
    cares = list(range(1 << n))
    n_out = 1 if t != 13 else 2
    for mode in ('S0_3', 'S0', 'S1'):
        t0 = time.time()
        res, sol = sat_synth_2wire(n, tt, cares, mode, n_out_prods=n_out)
        dt = time.time() - t0
        status = "SAT!!" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  SPEC[{t}] (n={n}, full 2^{n}, out={n_out}) mode={mode:4s}: {status:7s} ({dt:.2f}s)", flush=True)
        if res is True:
            break
