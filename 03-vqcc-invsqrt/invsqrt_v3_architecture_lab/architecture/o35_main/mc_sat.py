# SPDX-License-Identifier: Apache-2.0
"""Exact SAT-based XOR-AND / multiplicative complexity synthesizer using PySAT.

Supports:
  - General k-AND DAGs (for `via` / `CP.schedule`)
  - Bounded-depth (m internal ANDs + r output-only ANDs) for `rotate` (m <= C clean wires, cost = m + r)
  - Phase-repayment circuits (m internal ANDs + quadratic phase in (x, a), expected cost = 0.5 * m)
"""
import time
import numpy as np
from pysat.solvers import Solver


class CNFBuilder:
    def __init__(self):
        self.nv = 0
        self.clauses = []

    def var(self):
        self.nv += 1
        return self.nv

    def add(self, *lits):
        self.clauses.append(list(lits))

    def eq_and(self, a, b, out=None):
        """out <=> a & b"""
        if out is None:
            out = self.var()
        self.add(-out, a)
        self.add(-out, b)
        self.add(-a, -b, out)
        return out

    def eq_xor2(self, a, b, out=None):
        """out <=> a ^ b"""
        if out is None:
            out = self.var()
        self.add(-a, -b, -out)
        self.add(-a, b, out)
        self.add(a, -b, out)
        self.add(a, b, -out)
        return out

    def eq_xor_list(self, lits, const=0, out=None):
        """out <=> const ^ xor(lits)"""
        if not lits:
            if out is None:
                out = self.var()
                self.add(out if const else -out)
                return out
            self.add(out if const else -out)
            return out
        cur = lits[0]
        if const:
            cur = -cur
        if len(lits) == 1:
            if out is None:
                return cur
            self.add(-out, cur)
            self.add(out, -cur)
            return out
        for x in lits[1:-1]:
            cur = self.eq_xor2(cur, x)
        return self.eq_xor2(cur, lits[-1], out)


def extract_care_table(ins, y):
    """Deduplicate (ins, y) into (X_care [M, n], y_care [M]). Returns None on conflict."""
    n = len(ins)
    X = np.column_stack([np.asarray(col, dtype=np.uint8) & 1 for col in ins])
    y = np.asarray(y, dtype=np.uint8) & 1
    keys = np.zeros(len(y), dtype=np.int64)
    for i in range(n):
        keys |= X[:, i].astype(np.int64) << i
    _, idx, inv = np.unique(keys, return_index=True, return_inverse=True)
    if np.any(y[idx][inv] != y):
        return None
    return X[idx], y[idx]


def solve_xor_and(X, y, n_internal, n_output_ands=0, timeout_sec=10.0, solver_name="cadical195",
                  use_const_in_factors=True):
    """Find a circuit with `n_internal` chained AND gates (each can feed later gates & output)
    and `n_output_ands` output-only AND gates (each only XORed into output, costing 1 CCX each,
    needing 0 extra clean wires beyond `n_internal`).

    Total Toffolis when executed with `n_internal` clean wires = n_internal + n_output_ands.
    For general DAG (where last gate is also output-only), pass n_internal=k-1, n_output_ands=1
    (or n_output_ands=0 if output can be linear in internal gates).
    """
    M, n = X.shape
    cnf = CNFBuilder()

    # Symmetry breaking & coefficient variables
    # Internal gates g = 0 .. n_internal - 1 can depend on inputs 0..n-1 and gates 0..g-1
    L_int = []
    R_int = []
    Lc_int = []
    Rc_int = []
    for g in range(n_internal):
        dim = n + g
        L_int.append([cnf.var() for _ in range(dim)])
        R_int.append([cnf.var() for _ in range(dim)])
        if use_const_in_factors:
            Lc_int.append(cnf.var())
            Rc_int.append(cnf.var())
        else:
            Lc_int.append(None)
            Rc_int.append(None)

    # Output-only AND gates h = 0 .. n_output_ands - 1 depend on inputs 0..n-1 and all internal gates
    dim_all = n + n_internal
    L_out = [[cnf.var() for _ in range(dim_all)] for _ in range(n_output_ands)]
    R_out = [[cnf.var() for _ in range(dim_all)] for _ in range(n_output_ands)]
    Lc_out = [cnf.var() if use_const_in_factors else None for _ in range(n_output_ands)]
    Rc_out = [cnf.var() if use_const_in_factors else None for _ in range(n_output_ands)]

    # Linear output weights on inputs + internal gates + constant
    O_lin = [cnf.var() for _ in range(dim_all)]
    O_const = cnf.var()

    # Symmetry breaking: force every internal gate to actually be used, or break L/R symmetry lightly?
    # Keep it clean and sound: no risky symmetry breaking that could miss solutions.

    # Encode each care point p in 0..M-1
    for p in range(M):
        xp = X[p]
        a_vals = []
        for g in range(n_internal):
            # L_g(p) = Lc ^ xor_{i: xp[i]=1} L[i] ^ xor_{j<g} (L[n+j] & a_vals[j])
            l_terms = [L_int[g][i] for i in range(n) if xp[i]]
            r_terms = [R_int[g][i] for i in range(n) if xp[i]]
            if use_const_in_factors:
                l_terms.append(Lc_int[g])
                r_terms.append(Rc_int[g])
            for j in range(g):
                l_terms.append(cnf.eq_and(L_int[g][n + j], a_vals[j]))
                r_terms.append(cnf.eq_and(R_int[g][n + j], a_vals[j]))
            lv = cnf.eq_xor_list(l_terms)
            rv = cnf.eq_xor_list(r_terms)
            a_vals.append(cnf.eq_and(lv, rv))

        o_terms = [O_const] + [O_lin[i] for i in range(n) if xp[i]]
        for j in range(n_internal):
            o_terms.append(cnf.eq_and(O_lin[n + j], a_vals[j]))
        for h in range(n_output_ands):
            l_terms = [L_out[h][i] for i in range(n) if xp[i]]
            r_terms = [R_out[h][i] for i in range(n) if xp[i]]
            if use_const_in_factors:
                l_terms.append(Lc_out[h])
                r_terms.append(Rc_out[h])
            for j in range(n_internal):
                l_terms.append(cnf.eq_and(L_out[h][n + j], a_vals[j]))
                r_terms.append(cnf.eq_and(R_out[h][n + j], a_vals[j]))
            lv = cnf.eq_xor_list(l_terms)
            rv = cnf.eq_xor_list(r_terms)
            o_terms.append(cnf.eq_and(lv, rv))

        # Target output must equal y[p]
        out_v = cnf.eq_xor_list(o_terms)
        cnf.add(out_v if y[p] else -out_v)

    t0 = time.time()
    # Solve with budget/timer interrupt
    with Solver(name=solver_name, bootstrap_with=cnf.clauses) as s:
        if timeout_sec is not None:
            import threading
            timer = threading.Timer(timeout_sec, s.interrupt)
            timer.start()
            try:
                sat = s.solve_limited(expect_interrupt=True)
            finally:
                timer.cancel()
        else:
            sat = s.solve()
        dt = time.time() - t0
        if not sat:
            return None, sat, dt
        model = set(v for v in s.get_model() if v > 0)

    def decode_form(var_list, cvar):
        bits = [i for i, v in enumerate(var_list) if v in model]
        cbit = 1 if (cvar is not None and cvar in model) else 0
        return bits, cbit

    internal = []
    for g in range(n_internal):
        internal.append((decode_form(L_int[g], Lc_int[g]), decode_form(R_int[g], Rc_int[g])))
    output_ands = []
    for h in range(n_output_ands):
        output_ands.append((decode_form(L_out[h], Lc_out[h]), decode_form(R_out[h], Rc_out[h])))
    lin_out = decode_form(O_lin, O_const)

    # Verify solution on all care states!
    vals = [X[:, i].copy() for i in range(n)]
    def eval_form(bits, cbit):
        res = np.full(M, cbit, dtype=np.uint8)
        for i in bits:
            res ^= vals[i]
        return res
    for (lb, lc), (rb, rc) in internal:
        vals.append(eval_form(lb, lc) & eval_form(rb, rc))
    out = eval_form(*lin_out)
    for (lb, lc), (rb, rc) in output_ands:
        out ^= (eval_form(lb, lc) & eval_form(rb, rc))
    assert np.array_equal(out, y), "Decoded SAT solution failed verification!"

    return dict(n=n, internal=internal, output_ands=output_ands, lin_out=lin_out,
                cost=n_internal + n_output_ands), True, dt


def find_min_circuit(name, ins, y, max_cost=6, max_internal=3, timeout_per_try=4.0):
    """Search increasing total cost (m + r) with m <= max_internal."""
    tbl = extract_care_table(ins, y)
    if tbl is None:
        return None
    X, yc = tbl
    # Check cost 0 (affine) first
    sol, sat, dt = solve_xor_and(X, yc, 0, 0, timeout_sec=1.0)
    if sol is not None:
        return sol
    for total in range(1, max_cost + 1):
        # Try pairs (m, r) with m + r = total, m <= max_internal, prefer smaller m (fewer clean wires!)
        # Note: if r == 0 and m > 0, the last internal gate is output-only anyway, so r >= 1 suffices!
        for m in range(0, min(max_internal, total - 1) + 1):
            r = total - m
            sol, sat, dt = solve_xor_and(X, yc, m, r, timeout_sec=timeout_per_try)
            if sol is not None:
                return sol
    return None


def find_min_phase_mc(name, ins, y, max_internal=3, timeout_per_try=4.0):
    """For phase repayment (-1)^(bit * f(x)): quadratic terms in (x, a_0..a_{m-1}) cost 0 T!
    Find minimum m such that f(x) is quadratic in (x, a_0..a_{m-1}) (or has <= 1 extra CCZ).
    Note: any quadratic form in d vars has rank <= d // 2, so we test n_output_ands = d // 2!
    Even better, for m internal ANDs we can test if f is in span of all pairs of (x, a) —
    Wait: for small m, r = min(4, (n+m)//2) suffices!
    """
    tbl = extract_care_table(ins, y)
    if tbl is None:
        return None
    X, yc = tbl
    n = X.shape[1]
    for m in range(0, max_internal + 1):
        r = (n + m) // 2
        sol, sat, dt = solve_xor_and(X, yc, m, r, timeout_sec=timeout_per_try)
        if sol is not None:
            return dict(m_hidden=m, phase_exp_cost=0.5 * m, sol=sol)
    return None


if __name__ == "__main__":
    # Quick smoke test on Design A's 9 HEAD functions!
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1] / "council58"
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "engine"))
    sys.path.insert(0, str(ROOT / "engine" / "vendor"))
    from short_body import front, formula, batches

    db = front(0)
    t_arr, q_arr, c3_arr = formula(0)
    f = ((q_arr + np.minimum(c3_arr, 60) + 1) & ~1) + (t_arr & 1)
    seen = set()
    for sl in batches():
        d0 = db[sl]
        p = d0['p'].astype(np.int64)
        v = d0['q'].astype(np.int64) - 64
        u = 2 * p + f[(p >> 6) + 8192]
        seen.update(np.unique((v << 7) | ((u >> 14) & 127)).tolist())
    keys = np.array(sorted(seen), dtype=np.int64)
    v = keys >> 7
    X = keys & 127
    Xs = np.where(X >= 64, X - 128, X)
    d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d
    s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d
    s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d
    s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d
    s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d
    s13 = (R14 < 0).astype(np.int64)

    tests = [
        ("A fwd f17 (old 3T)", vbits[2:] + [(R18 >> 9) & 1], s17, 2, 3),
        ("A fwd f16 (old 3T)", vbits[2:] + [(R17 >> 9) & 1], s17 ^ s16, 2, 3),
        ("A fwd f15 (old 3T)", vbits[2:] + [(R16 >> 9) & 1], s16 ^ s15, 2, 3),
        ("A fwd w23 (old 4T)", vbits[1:] + [s14], s15, 2, 4),
        ("A rev w22 (old 6T)", vbits + [s13], s14, 3, 6),
        ("A rev rot14 (old 5T)", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15, 3, 5),
        ("A rev rot15 (old 4T)", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16, 3, 4),
        ("A rev rot16 (old 4T)", vbits[1:] + [(R17 >> 8) & 1], s16 ^ s17, 3, 4),
        ("A rev rot17 (old 4T)", vbits[2:] + [(R18 >> 8) & 1], s17, 3, 4),
    ]
    for name, ins, y, max_int, old_c in tests:
        sol = find_min_circuit(name, ins, y, max_cost=old_c, max_internal=max_int, timeout_per_try=3.0)
        if sol:
            print(f"{name:24s} -> cost={sol['cost']} (m={len(sol['internal'])}, r={len(sol['output_ands'])})  saved={old_c - sol['cost']}", flush=True)
        else:
            print(f"{name:24s} -> none <= {old_c}", flush=True)
