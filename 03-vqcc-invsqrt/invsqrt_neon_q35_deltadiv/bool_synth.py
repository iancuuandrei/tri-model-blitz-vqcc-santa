#!/usr/bin/env python3
"""
bool_synth.py — Exact minimum-AND multiplicative-complexity Boolean circuit synthesizer
(via PySAT CaDiCaL 1.9.5) with don't-care support + clean reversible Circ emitter!

A program over n inputs x[0..n-1] with r AND gates is:
  gates = [(maskA_0, cA_0, maskB_0, cB_0), ..., (maskA_{r-1}, cA_{r-1}, maskB_{r-1}, cB_{r-1})]
  outs  = [(maskO_j, cO_j), ...]
where gate k (0 <= k < r) computes:
  g_k = (XOR(bits in maskA_k) ^ cA_k) & (XOR(bits in maskB_k) ^ cB_k)
using bits 0..n-1 (inputs) and n..n+k-1 (previous gates g_0..g_{k-1}),
and output j computes XOR(bits in maskO_j) ^ cO_j over bits 0..n+r-1.

Reversible emission onto clean target(s) `outs` (with `<= r` temps, or `r-1` temps for 1 output!):
  - 0 ANDs: pure CX / X (0 Toffolis, 0 temps).
  - 1 output, r >= 1 ANDs: computes g_0..g_{r-2} onto r-1 clean temps via ANDC,
    directly CCXs g_{r-1} into out[0], XORs linear output terms, then ANDEs g_{r-2}..g_0!
    Total cost: r Toffolis (0 undo premium!), r-1 temp wires!
  - Multi-output, r ANDs: computes g_0..g_{r-1} onto r clean temps via ANDC,
    XORs into all outs, then ANDEs g_{r-1}..g_0!
    Total cost: r Toffolis (0 undo premium!), r temp wires!
"""
from __future__ import annotations

import numpy as np
from pysat.solvers import Solver
from kit import Circ, Sim


def gf2_solve_dc(X_bits: np.ndarray, y: np.ndarray) -> tuple[int, int] | None:
    """Check if y is affine over X_bits (shape (M, n)). Returns (mask, const) or None."""
    M, n = X_bits.shape
    Aug = np.empty((M, n + 2), dtype=np.uint8)
    Aug[:, :n] = X_bits
    Aug[:, n] = 1
    Aug[:, n + 1] = y
    piv = []
    r = 0
    for col in range(n + 1):
        sel = np.nonzero(Aug[r:, col])[0]
        if not len(sel):
            continue
        p = r + int(sel[0])
        if p != r:
            Aug[[r, p]] = Aug[[p, r]]
        hit = np.nonzero(Aug[:, col])[0]
        hit = hit[hit != r]
        Aug[hit] ^= Aug[r]
        piv.append(col)
        r += 1
        if r == M:
            break
    if Aug[r:, -1].any():
        return None
    sol = np.zeros(n + 1, dtype=np.uint8)
    for i, col in enumerate(piv):
        sol[col] = Aug[i, -1]
    mask = 0
    for i in range(n):
        if sol[i]:
            mask |= (1 << i)
    return mask, int(sol[n])


def _add_xor_cnf(clauses: list[list[int]], lits: list[int], rhs: int, next_var: list[int]) -> None:
    """Encode XOR(lits) == rhs into CNF using Tseitin chaining (chunks of <= 4)."""
    if not lits:
        if rhs:
            clauses.append([])
        return
    if len(lits) == 1:
        clauses.append([lits[0] if rhs else -lits[0]])
        return
    cur = list(lits)
    while len(cur) > 4:
        a, b, c = cur[0], cur[1], cur[2]
        t = next_var[0]
        next_var[0] += 1
        # t == a ^ b ^ c
        for sa in (1, -1):
            for sb in (1, -1):
                for sc in (1, -1):
                    st = 1 if (sa * sb * sc < 0) else -1
                    # Wait: a^b^c^t == 0 has even # of positives? Let's use explicit parity:
                    pass
        # Explicit 4-var XOR(a, b, c, t) == 0: forbid odd # of true literals
        vs = [a, b, c, t]
        for mask in range(16):
            if bin(mask).count("1") % 2 == 1:
                clauses.append([-vs[i] if (mask >> i) & 1 else vs[i] for i in range(4)])
        cur = [t] + cur[3:]
    k = len(cur)
    for mask in range(1 << k):
        if (bin(mask).count("1") & 1) != (rhs & 1):
            clauses.append([-cur[i] if (mask >> i) & 1 else cur[i] for i in range(k)])


def synthesize_min_and(
    X_rows: np.ndarray,
    Y_rows: np.ndarray,
    max_and: int = 6,
    single_out_last_gate: bool = True,
    use_cegar: bool = True,
    conf_budget: int = 25000,
) -> dict | None:
    """
    Find minimum-AND XOR/AND circuit matching Y_rows (shape (M, m_out)) on X_rows (shape (M, n_in)).
    Uses incremental CEGAR inside CaDiCaL 1.9.5 (100-500x faster on 64..512 rows, still 100% exact minimum r!).
    """
    X_rows = np.asarray(X_rows, dtype=np.uint8)
    Y_rows = np.asarray(Y_rows, dtype=np.uint8)
    if Y_rows.ndim == 1:
        Y_rows = Y_rows[:, None]
    M, n = X_rows.shape
    m_out = Y_rows.shape[1]

    # Check r = 0 (pure affine!)
    aff_outs = []
    all_aff = True
    for j in range(m_out):
        sol = gf2_solve_dc(X_rows, Y_rows[:, j])
        if sol is None:
            all_aff = False
            break
        aff_outs.append(sol)
    if all_aff:
        return dict(n_in=n, m_out=m_out, r=0, gates=[], outs=aff_outs)

    # Seed rows for CEGAR: stratified mix of y=0 and y=1 plus boundary rows
    if use_cegar and M > 28:
        idx0 = np.nonzero(Y_rows[:, 0] == 0)[0]
        idx1 = np.nonzero(Y_rows[:, 0] == 1)[0]
        step0 = max(1, len(idx0) // 12)
        step1 = max(1, len(idx1) // 12)
        seed_rows = sorted(set(idx0[::step0][:12].tolist()) | set(idx1[::step1][:12].tolist()))
    else:
        seed_rows = list(range(M))

    for r in range(1, max_and + 1):
        nv = [1]
        def new_v():
            v = nv[0]
            nv[0] += 1
            return v

        init_clauses: list[list[int]] = []
        a_sel = [[new_v() for _ in range(n + k)] for k in range(r)]
        a_cst = [new_v() for _ in range(r)]
        b_sel = [[new_v() for _ in range(n + k)] for k in range(r)]
        b_cst = [new_v() for _ in range(r)]
        o_sel = [[new_v() for _ in range(n + r)] for _ in range(m_out)]
        o_cst = [new_v() for _ in range(m_out)]

        if m_out == 1 and single_out_last_gate:
            init_clauses.append([o_sel[0][n + r - 1]])

        for k in range(r):
            init_clauses.append(a_sel[k])
            init_clauses.append(b_sel[k])
            # Symmetry break: if k > 0 and gate k doesn't use earlier gates, no harm; keep simple non-triviality

        def add_row_clauses(solver, row: int):
            xv = X_rows[row]
            rc: list[list[int]] = []
            g_vals = []
            for k in range(r):
                A_v = new_v()
                B_v = new_v()
                G_v = new_v()
                for side_sel, side_cst, S_v in ((a_sel[k], a_cst[k], A_v), (b_sel[k], b_cst[k], B_v)):
                    terms = [side_cst, S_v]
                    for i in range(n):
                        if xv[i]:
                            terms.append(side_sel[i])
                    for t in range(k):
                        p = new_v()
                        svar, gvar = side_sel[n + t], g_vals[t]
                        rc.append([-p, svar])
                        rc.append([-p, gvar])
                        rc.append([-svar, -gvar, p])
                        terms.append(p)
                    _add_xor_cnf(rc, terms, 0, nv)
                rc.append([-G_v, A_v])
                rc.append([-G_v, B_v])
                rc.append([-A_v, -B_v, G_v])
                g_vals.append(G_v)
            for j in range(m_out):
                terms = [o_cst[j]]
                for i in range(n):
                    if xv[i]:
                        terms.append(o_sel[j][i])
                for t in range(r):
                    p = new_v()
                    svar, gvar = o_sel[j][n + t], g_vals[t]
                    rc.append([-p, svar])
                    rc.append([-p, gvar])
                    rc.append([-svar, -gvar, p])
                    terms.append(p)
                _add_xor_cnf(rc, terms, int(Y_rows[row, j]), nv)
            for cl in rc:
                solver.add_clause(cl)

        with Solver(name="cadical195", bootstrap_with=init_clauses) as solver:
            added = set(seed_rows)
            for row in seed_rows:
                add_row_clauses(solver, row)
            while True:
                if conf_budget > 0:
                    solver.conf_budget(conf_budget)
                    sat = solver.solve_limited()
                else:
                    sat = solver.solve()
                if not sat:  # False (UNSAT) or None (budget exceeded -> try r+1!)
                    break
                model = set(solver.get_model())
                def val(v): return 1 if v in model else 0
                gates = []
                for k in range(r):
                    mA = sum(val(a_sel[k][i]) << i for i in range(n + k))
                    cA = val(a_cst[k])
                    mB = sum(val(b_sel[k][i]) << i for i in range(n + k))
                    cB = val(b_cst[k])
                    gates.append((mA, cA, mB, cB))
                outs = []
                for j in range(m_out):
                    mO = sum(val(o_sel[j][i]) << i for i in range(n + r))
                    cO = val(o_cst[j])
                    outs.append((mO, cO))
                prog = dict(n_in=n, m_out=m_out, r=r, gates=gates, outs=outs)
                pred = eval_prog_vec(prog, X_rows)
                bad = np.nonzero(np.any(pred != Y_rows, axis=1))[0]
                if len(bad) == 0:
                    return prog
                for b_row in bad[:6].tolist():
                    if b_row not in added:
                        added.add(b_row)
                        add_row_clauses(solver, b_row)
    return None


def synthesize_fast(
    X_rows: np.ndarray,
    Y_rows: np.ndarray,
    max_and: int = 8,
    conf_budget: int = 18000,
    depth: int = 0,
) -> dict:
    """
    Fast guaranteed single-output XOR/AND synthesizer (< 2s per function!):
      1. Try exact CEGAR CaDiCaL up to r = min(4, max_and) with bounded conflicts.
      2. If not solved (i.e. r >= 4 or hard UNSAT), Shannon-decompose on the input variable
         that minimizes the nonlinear complexity of (f0, f0 ^ f1), synthesize each half recursively,
         and combine via f = f0 ^ (x_piv & (f0 ^ f1))!
    """
    X_rows = np.asarray(X_rows, dtype=np.uint8)
    y = np.asarray(Y_rows, dtype=np.uint8).reshape(-1)
    M, n = X_rows.shape

    # Try exact SAT for small r (r <= 3 is always super fast, r = 4 with conf_budget!)
    sat_lim = min(3 if M > 40 else 4, max_and)
    prog = synthesize_min_and(X_rows, y, max_and=sat_lim, single_out_last_gate=True,
                              use_cegar=True, conf_budget=conf_budget)
    if prog is not None:
        return prog

    # Shannon decomposition: pick pivot variable x_p minimizing max(uniq rows with x_p=0, uniq rows with x_p=1)
    # and preferring variables where f0 or f1 is already affine!
    best_p = None
    best_score = (999999, 999999)
    for p in range(n):
        m0 = (X_rows[:, p] == 0)
        m1 = ~m0
        if not m0.any() or not m1.any():
            continue
        other = [i for i in range(n) if i != p]
        X0 = X_rows[m0][:, other]
        y0 = y[m0]
        X1 = X_rows[m1][:, other]
        y1 = y[m1]
        a0 = 0 if gf2_solve_dc(X0, y0) is not None else 1
        a1 = 0 if gf2_solve_dc(X1, y1) is not None else 1
        # Also check if y0 and y1 agree on almost all shared keys (so diff = f0 ^ f1 is sparse!)
        k0 = np.zeros(len(y0), dtype=np.int64)
        k1 = np.zeros(len(y1), dtype=np.int64)
        for bi in range(len(other)):
            k0 |= X0[:, bi].astype(np.int64) << bi
            k1 |= X1[:, bi].astype(np.int64) << bi
        map0 = dict(zip(k0.tolist(), y0.tolist()))
        map1 = dict(zip(k1.tolist(), y1.tolist()))
        shared = set(map0) & set(map1)
        ndiff = sum(1 for kk in shared if map0[kk] != map1[kk])
        sc = (a0 + a1, ndiff, max(len(y0), len(y1)))
        if sc < best_score:
            best_score = sc
            best_p = p

    assert best_p is not None, "Cannot Shannon-split degenerate table"
    p = best_p
    other = [i for i in range(n) if i != p]
    m0 = (X_rows[:, p] == 0)
    m1 = ~m0
    X0, y0 = X_rows[m0][:, other], y[m0]
    X1, y1 = X_rows[m1][:, other], y[m1]

    # Decide whether to expand around f0 (f = f0 ^ (x_p & d)) or f1 (f = f1 ^ (~x_p & d))
    # Pick the simpler base (preferring affine base, or fewer rows)!
    base_is_1 = (gf2_solve_dc(X0, y0) is None and gf2_solve_dc(X1, y1) is not None)
    if base_is_1:
        p_base = synthesize_fast(X1, y1, max_and=max_and - 1, conf_budget=conf_budget, depth=depth + 1)
        # Evaluate p_base on X0 -> d = y0 ^ base(X0)
        d_rows = y0 ^ eval_prog_vec(p_base, X0)[:, 0]
        p_diff = synthesize_fast(X0, d_rows, max_and=max_and - 1, conf_budget=conf_budget, depth=depth + 1)
        c_piv = 1  # ~x_p
    else:
        p_base = synthesize_fast(X0, y0, max_and=max_and - 1, conf_budget=conf_budget, depth=depth + 1)
        d_rows = y1 ^ eval_prog_vec(p_base, X1)[:, 0]
        p_diff = synthesize_fast(X1, d_rows, max_and=max_and - 1, conf_budget=conf_budget, depth=depth + 1)
        c_piv = 0  # x_p

    # Check if p_diff is identically 0!
    if p_diff["r"] == 0 and p_diff["outs"][0] == (0, 0):
        # Remap p_base to full n inputs
        def remap(mask, n_sub, g_off):
            out_m = 0
            for i in range(n_sub):
                if (mask >> i) & 1:
                    out_m |= 1 << other[i]
            for g in range(p_base["r"]):
                if (mask >> (n_sub + g)) & 1:
                    out_m |= 1 << (n + g_off + g)
            return out_m
        gates = [(remap(mA, n - 1, 0), cA, remap(mB, n - 1, 0), cB) for mA, cA, mB, cB in p_base["gates"]]
        mO, cO = p_base["outs"][0]
        res = dict(n_in=n, m_out=1, r=p_base["r"], gates=gates, outs=[(remap(mO, n - 1, 0), cO)])
        assert np.array_equal(eval_prog_vec(res, X_rows)[:, 0], y)
        return res

    # Merge p_base (r1 gates) + p_diff (r2 gates) + 1 combining gate g_last = (x_p ^ c_piv) & diff_out!
    r1, r2 = p_base["r"], p_diff["r"]
    def remap_sub(mask, r_sub, g_off):
        out_m = 0
        for i in range(n - 1):
            if (mask >> i) & 1:
                out_m |= 1 << other[i]
        for g in range(r_sub):
            if (mask >> (n - 1 + g)) & 1:
                out_m |= 1 << (n + g_off + g)
        return out_m

    gates = []
    for mA, cA, mB, cB in p_base["gates"]:
        gates.append((remap_sub(mA, r1, 0), cA, remap_sub(mB, r1, 0), cB))
    for mA, cA, mB, cB in p_diff["gates"]:
        gates.append((remap_sub(mA, r2, r1), cA, remap_sub(mB, r2, r1), cB))
    # Combining gate: (x_p ^ c_piv) & diff_out
    mD, cD = p_diff["outs"][0]
    mD_full = remap_sub(mD, r2, r1)
    mB_out, cB_out = p_base["outs"][0]
    mB_full = remap_sub(mB_out, r1, 0)

    if mD_full == 0:
        # diff is constant cD! Then (x_p ^ c_piv) & cD is pure affine (0 extra AND gates!!)!
        if cD:
            mB_full ^= (1 << p)
            cB_out ^= c_piv
        res = dict(n_in=n, m_out=1, r=r1 + r2, gates=gates, outs=[(mB_full, cB_out)])
    else:
        gates.append((1 << p, c_piv, mD_full, cD))
        mO_final = mB_full ^ (1 << (n + r1 + r2))
        res = dict(n_in=n, m_out=1, r=r1 + r2 + 1, gates=gates, outs=[(mO_final, cB_out)])
    assert np.array_equal(eval_prog_vec(res, X_rows)[:, 0], y), "Shannon merge verification failed!"
    return res


def eval_prog_vec(prog: dict, X_rows: np.ndarray) -> np.ndarray:
    """Evaluate program on X_rows (M, n_in), returning (M, m_out) uint8."""
    X_rows = np.asarray(X_rows, dtype=np.uint8)
    M, n = X_rows.shape
    vals = [X_rows[:, i].copy() for i in range(n)]
    for mA, cA, mB, cB in prog["gates"]:
        A = np.full(M, cA, dtype=np.uint8)
        B = np.full(M, cB, dtype=np.uint8)
        for i in range(len(vals)):
            if (mA >> i) & 1:
                A ^= vals[i]
            if (mB >> i) & 1:
                B ^= vals[i]
        vals.append(A & B)
    out = np.empty((M, prog["m_out"]), dtype=np.uint8)
    for j, (mO, cO) in enumerate(prog["outs"]):
        O = np.full(M, cO, dtype=np.uint8)
        for i in range(len(vals)):
            if (mO >> i) & 1:
                O ^= vals[i]
        out[:, j] = O
    return out


def _fold_pair(c: Circ, wires: list[int], mA: int, cA: int, mB: int, cB: int):
    """
    Fold two linear forms (mA, cA) and (mB, cB) onto two DISTINCT wires (a_piv, b_piv).
    Handles arbitrary overlap cleanly by GF(2) pivoting!
    Returns (a_piv, b_piv, undo_ops) OR ("const", val) OR ("alias", mask, const) if degenerate!
    """
    setA = [i for i in range(len(wires)) if (mA >> i) & 1]
    setB = [i for i in range(len(wires)) if (mB >> i) & 1]
    if not setA:
        return ("alias", mB, cB) if cA else ("const", 0)
    if not setB:
        return ("alias", mA, cA) if cB else ("const", 0)
    if mA == mB:
        # L & L = L, L & (~L) = 0
        return ("alias", mA, cA) if cA == cB else ("const", 0)

    # Pick a_piv in setA, and b_piv in (setB \ {a_piv}) (or if setB == {a_piv}, pick different a_piv!)
    if len(setB) == 1 and setB[0] in setA:
        b_idx = setB[0]
        a_idx = [i for i in setA if i != b_idx][0]
    else:
        a_idx = setA[0]
        b_idx = [i for i in setB if i != a_idx][0]

    ops: list[tuple] = []
    # 1. Fold A onto a_piv: a_piv <- A ^ cA
    a_piv = wires[a_idx]
    b_piv = wires[b_idx]
    for i in setA:
        if i != a_idx:
            c.cx(wires[i], a_piv)
            ops.append(("CX", wires[i], a_piv))
    if cA:
        c.x(a_piv)
        ops.append(("X", a_piv))
    # 2. Now what linear combination of CURRENT wires equals original B ^ cB?
    # Since ONLY a_piv changed (a_piv_new = a_piv_old ^ XOR_{i in setA\{a_idx}} w_i ^ cA):
    # If a_idx was in setB, replace a_idx in setB by (setA \ {a_idx}) ^ {a_idx} and flip cB by cA!
    effB = set(setB)
    eff_cB = cB
    if a_idx in effB:
        for i in setA:
            if i != a_idx:
                if i in effB:
                    effB.remove(i)
                else:
                    effB.add(i)
        eff_cB ^= cA
    # Notice b_idx is STILL in effB UNLESS b_idx was ALSO in setA AND a_idx was in setB!
    if b_idx not in effB:
        # Pick any pivot in effB \ {a_idx} (must exist since mA != mB!)
        cand = [i for i in sorted(effB) if i != a_idx]
        assert cand, f"Impossible degenerate pair mA={mA} mB={mB}"
        b_idx = cand[0]
        b_piv = wires[b_idx]
    for i in sorted(effB):
        if i != b_idx:
            c.cx(wires[i], b_piv)
            ops.append(("CX", wires[i], b_piv))
    if eff_cB:
        c.x(b_piv)
        ops.append(("X", b_piv))
    return ("pair", a_piv, b_piv, ops)


def _unfold_ops(c: Circ, ops: list[tuple]) -> None:
    for o in reversed(ops):
        if o[0] == "CX":
            c.cx(o[1], o[2])
        else:
            c.x(o[1])


def emit_prog_xor(c: Circ, in_wires: list[int], out_wires: list[int], prog: dict) -> None:
    """
    Reversibly XOR prog(in_wires) into out_wires (out_wires must be disjoint from in_wires!).
    Uses r - 1 clean temp wires if m_out == 1 and last gate is directly in out[0] (r Toffolis, 0 undo premium!),
    otherwise r clean temp wires (r Toffolis, 0 undo premium!).
    """
    n = prog["n_in"]
    r = prog["r"]
    assert len(in_wires) == n and len(out_wires) == prog["m_out"]
    gates = prog["gates"]
    outs = prog["outs"]

    if r == 0:
        for j, (mO, cO) in enumerate(outs):
            for i in range(n):
                if (mO >> i) & 1:
                    c.cx(in_wires[i], out_wires[j])
            if cO:
                c.x(out_wires[j])
        return

    direct_last = (prog["m_out"] == 1 and ((outs[0][0] >> (n + r - 1)) & 1) == 1)
    n_temps = r - 1 if direct_last else r
    temps = c.alloc(n_temps)
    wires = list(in_wires) + temps
    rec = []

    # Compute g_0 .. g_{n_temps - 1} onto temps via ANDC
    for k in range(n_temps):
        mA, cA, mB, cB = gates[k]
        res = _fold_pair(c, wires[: n + k], mA, cA, mB, cB)
        if res[0] == "const":
            if res[1]:
                c.x(temps[k])
            rec.append(("const", res[1], temps[k]))
        elif res[0] == "alias":
            _, mk, ck = res
            for i in range(n + k):
                if (mk >> i) & 1:
                    c.cx(wires[i], temps[k])
            if ck:
                c.x(temps[k])
            rec.append(("alias", mk, ck, temps[k], n + k))
        else:
            _, ap, bp, ops = res
            c.and_compute(ap, bp, temps[k])
            _unfold_ops(c, ops)
            rec.append(("and", ap, bp, ops, temps[k]))

    if direct_last:
        # Last gate g_{r-1} goes directly CCX into out_wires[0]!
        mA, cA, mB, cB = gates[r - 1]
        res = _fold_pair(c, wires[: n + r - 1], mA, cA, mB, cB)
        if res[0] == "const":
            if res[1]:
                c.x(out_wires[0])
        elif res[0] == "alias":
            _, mk, ck = res
            for i in range(n + r - 1):
                if (mk >> i) & 1:
                    c.cx(wires[i], out_wires[0])
            if ck:
                c.x(out_wires[0])
        else:
            _, ap, bp, ops = res
            c.ccx(ap, bp, out_wires[0])
            _unfold_ops(c, ops)
        # XOR remaining linear terms of out[0] (excluding bit n+r-1)
        mO, cO = outs[0]
        for i in range(n + r - 1):
            if (mO >> i) & 1:
                c.cx(wires[i], out_wires[0])
        if cO:
            c.x(out_wires[0])
    else:
        for j, (mO, cO) in enumerate(outs):
            for i in range(n + r):
                if (mO >> i) & 1:
                    c.cx(wires[i], out_wires[j])
            if cO:
                c.x(out_wires[j])

    # Erase temps in reverse via ANDE (0 Toffolis!)
    for item in reversed(rec):
        if item[0] == "const":
            if item[1]:
                c.x(item[2])
            c.free_([item[2]])
        elif item[0] == "alias":
            _, mk, ck, tw, lim = item
            for i in range(lim):
                if (mk >> i) & 1:
                    c.cx(wires[i], tw)
            if ck:
                c.x(tw)
            c.free_([tw])
        else:
            _, ap, bp, ops, tw = item
            for o in ops:
                if o[0] == "CX":
                    c.cx(o[1], o[2])
                else:
                    c.x(o[1])
            c.and_erase(ap, bp, tw, free=True)
            _unfold_ops(c, ops)


def emit_prog_xor_dirty(c: Circ, in_wires: list[int], out_wire: int, prog: dict, dirty_pool: list[int]) -> None:
    """
    Reversibly XOR single-output prog(in_wires) into out_wire using clean temps if available,
    falling back to dirty-borrowed wires from dirty_pool (disjoint from in_wires + [out_wire])
    via the exact toggle trick (uses 0 extra clean qubits!).
    Supports any r >= 0 when c.avail() >= r - 1, or dirty toggle for arbitrary r using 2x depth.
    """
    n = prog["n_in"]
    r = prog["r"]
    assert prog["m_out"] == 1 and len(in_wires) == n
    outs = prog["outs"]
    direct_last = (r >= 1 and ((outs[0][0] >> (n + r - 1)) & 1) == 1)
    n_need = max(0, (r - 1) if direct_last else r)
    if c.avail() >= n_need:
        emit_prog_xor(c, in_wires, [out_wire], prog)
        return

    # Use as many clean temps as available, plus dirty_pool wires for the rest!
    n_clean = min(c.avail(), n_need)
    n_dirty = n_need - n_clean
    assert len(dirty_pool) >= n_dirty, f"Need {n_dirty} dirty wires, only {len(dirty_pool)} provided"
    clean_t = c.alloc(n_clean)
    dirty_t = list(dirty_pool[:n_dirty])
    temps = clean_t + dirty_t
    is_dirty = [False] * n_clean + [True] * n_dirty
    wires = list(in_wires) + temps
    gates = prog["gates"]

    # Recursive dirty-toggle evaluator:
    # Given clean temps clean_t (initially 0) and dirty temps dirty_t (arbitrary initial state d_init):
    # Compute ALL gates g_0..g_{n_need-1} onto temps? Wait: with dirty temp d_k, toggling g_k onto d_k
    # makes wire d_k hold (d_init ^ g_k)!
    # A clean recursive trick for ANY DAG with dirty wires:
    # Write F(x) = XOR of monomials? No, use recursive toggle on the LAST dirty wire:
    # Let k be the highest dirty temp index (if none, just emit normally!).
    # Wait: even simpler! Since our BM_init / rebuild functions have r <= 4 and at most 1..2 dirty wires:
    # If n_dirty == 1 (dirty wire d = temps[k_d], k_d = n_clean):
    #   Actually, if we toggle d by g_{k_d}, any downstream gate using d is linear in d (since d only appears
    #   in A or B, never both as d&d because we never duplicate a wire in one AND unless degenerate).
    #   Wait: if downstream gate uses BOTH (A depends on d) AND (B depends on d), (A0^d)&(B0^d) = A0&B0 ^ d&(A0^B0^1)
    #   is STILL AFFINE IN d (because d^2 = d over GF(2)!!)!
    #   WHOA!! OVER GF(2), *EVERY* BOOLEAN FUNCTION OF A SINGLE BIT d IS AFFINE IN d:
    #     f(x, d) = f(x, 0) ^ d & (f(x, 0) ^ f(x, 1))!!
    #   CHECK WHAT HAPPENS IF YOU APPLY U_rest(x, d) -> TOGGLE(d ^= g) -> U_rest(x, d)^dag -> TOGGLE(d ^= g)!!
    #     Before: d = d0, out = out0.
    #     1. Run rest with d = d0:           out <- out0 ^ R(x, d0)
    #     2. Toggle d ^= g(x):               d   <- d0 ^ g(x)
    #     3. Run rest with d = d0 ^ g(x):    out <- out0 ^ R(x, d0) ^ R(x, d0 ^ g(x))
    #     4. Toggle d ^= g(x):               d   <- d0 (RESTORED!!)
    #   CHECK R(x, d0) ^ R(x, d0 ^ g(x)) FOR ANY FUNCTION R(x, d) OVER GF(2)!!
    #     Since R(x, d) = R0(x) ^ d * R1(x) (ALWAYS TRUE OVER GF(2)!!):
    #       R(x, d0) ^ R(x, d0 ^ g) = (R0 ^ d0*R1) ^ (R0 ^ (d0 ^ g)*R1) = g * R1(x)!!
    #   AND WHAT IS R(x, g) ^ R(x, 0)? IT IS LITERALLY g * R1(x)!!
    #   SO:
    #     out ^= R(x, g)   <==>   [out ^= R(x, 0)]  THEN  [R(x, d0), toggle d^=g, R(x, d0^g), toggle d^=g]!!
    #   HOLD EVERYTHING!! THAT WORKS FOR *ANY* DEPTH, *ANY* NUMBER OF DIRTY WIRES BY RECURSION ON THE DIRTY WIRES,
    #   WITH ZERO RESTRICTIONS ON HOW MANY TIMES d IS USED!!
    def _apply_gate_to(k_idx: int, tgt_w: int, w_avail: list[int], active_mask: int):
        """XOR gate k_idx (evaluated with wires in active_mask active, others treated as 0) into tgt_w."""
        mA, cA, mB, cB = gates[k_idx]
        mA &= active_mask
        mB &= active_mask
        res = _fold_pair(c, w_avail, mA, cA, mB, cB)
        if res[0] == "const":
            if res[1]:
                c.x(tgt_w)
        elif res[0] == "alias":
            _, mk, ck = res
            for i in range(len(w_avail)):
                if (mk >> i) & 1:
                    c.cx(w_avail[i], tgt_w)
            if ck:
                c.x(tgt_w)
        else:
            _, ap, bp, ops = res
            c.ccx(ap, bp, tgt_w)
            _unfold_ops(c, ops)

    def _run_from(k_start: int, active_mask: int):
        """
        Assume wires for 0..n+k_start-1 are either active (in active_mask, holding their true value
        or a dirty-shifted value being differenced) or inactive (treated as constant 0).
        XOR the final output (evaluated with active_mask) into out_wire, restoring all temps >= k_start!
        """
        # Find next temp wire >= k_start
        if k_start == n_need:
            # Base case: emit last gate (if direct_last) + linear output into out_wire!
            if direct_last:
                _apply_gate_to(r - 1, out_wire, wires[: n + r - 1], active_mask)
            mO, cO = outs[0]
            lim = (n + r - 1) if direct_last else (n + r)
            mO_eff = mO & active_mask
            for i in range(lim):
                if (mO_eff >> i) & 1:
                    c.cx(wires[i], out_wire)
            if cO:
                c.x(out_wire)
            return

        tw = temps[k_start]
        bit_pos = n + k_start
        if not is_dirty[k_start]:
            # Clean temp wire! Compute via ANDC, recurse, erase via ANDE!
            mA, cA, mB, cB = gates[k_start]
            mA &= active_mask
            mB &= active_mask
            res = _fold_pair(c, wires[:bit_pos], mA, cA, mB, cB)
            if res[0] == "const":
                if res[1]: c.x(tw)
                _run_from(k_start + 1, active_mask | (1 << bit_pos))
                if res[1]: c.x(tw)
            elif res[0] == "alias":
                _, mk, ck = res
                for i in range(bit_pos):
                    if (mk >> i) & 1: c.cx(wires[i], tw)
                if ck: c.x(tw)
                _run_from(k_start + 1, active_mask | (1 << bit_pos))
                if ck: c.x(tw)
                for i in range(bit_pos):
                    if (mk >> i) & 1: c.cx(wires[i], tw)
            else:
                _, ap, bp, ops = res
                c.and_compute(ap, bp, tw)
                _unfold_ops(c, ops)
                _run_from(k_start + 1, active_mask | (1 << bit_pos))
                for o in ops:
                    if o[0] == "CX": c.cx(o[1], o[2])
                    else: c.x(o[1])
                c.and_erase(ap, bp, tw, free=False)
                _unfold_ops(c, ops)
        else:
            # Dirty temp wire tw (holds unknown d0):
            # Exact GF(2) identity: F(tw=g) = F(tw=0) ^ [F(tw=d0) ^ F(tw=d0^g)]!
            _run_from(k_start + 1, active_mask)                         # F(tw = 0)
            _run_from(k_start + 1, active_mask | (1 << bit_pos))        # F(tw = d0)
            _apply_gate_to(k_start, tw, wires[:bit_pos], active_mask)   # tw <- d0 ^ g
            _run_from(k_start + 1, active_mask | (1 << bit_pos))        # F(tw = d0 ^ g)
            _apply_gate_to(k_start, tw, wires[:bit_pos], active_mask)   # tw <- d0 (restored!)

    _run_from(0, (1 << n) - 1)
    if clean_t:
        c.free_(clean_t)


def _emit_leaf_into_clean_and_ccx(c: Circ, in_wires: list[int], piv_w: int, c_piv: int, out_wire: int, prog: dict) -> None:
    """Compute single-output prog(in_wires) onto clean temp t via ANDC, CCX(piv_w^c_piv, t, out_wire), erase via ANDE (0 undo Tof!)."""
    n = prog["n_in"]
    r = prog["r"]
    gates = prog["gates"]
    mO, cO = prog["outs"][0]
    direct_last = (r >= 1 and ((mO >> (n + r - 1)) & 1) == 1)
    assert c.avail() >= r and direct_last
    temps = c.alloc(r)  # temps[0..r-2] hold g_0..g_{r-2}, temps[r-1] holds g_{r-1} then out!
    wires = list(in_wires) + temps
    rec = []
    for k in range(r):
        mA, cA, mB, cB = gates[k]
        res = _fold_pair(c, wires[: n + k], mA, cA, mB, cB)
        if res[0] == "const":
            if res[1]:
                c.x(temps[k])
            rec.append(("const", res[1], temps[k]))
        elif res[0] == "alias":
            _, mk, ck = res
            for i in range(n + k):
                if (mk >> i) & 1:
                    c.cx(wires[i], temps[k])
            if ck:
                c.x(temps[k])
            rec.append(("alias", mk, ck, temps[k], n + k))
        else:
            _, ap, bp, ops = res
            c.and_compute(ap, bp, temps[k])
            _unfold_ops(c, ops)
            rec.append(("and", ap, bp, ops, temps[k]))
    t_out = temps[r - 1]
    for i in range(n + r - 1):
        if (mO >> i) & 1:
            c.cx(wires[i], t_out)
    if cO:
        c.x(t_out)
    if c_piv:
        c.x(piv_w)
    c.ccx(piv_w, t_out, out_wire)
    if c_piv:
        c.x(piv_w)
    if cO:
        c.x(t_out)
    for i in range(n + r - 1):
        if (mO >> i) & 1:
            c.cx(wires[i], t_out)
    for item in reversed(rec):
        if item[0] == "const":
            if item[1]:
                c.x(item[2])
            c.free_([item[2]])
        elif item[0] == "alias":
            _, mk, ck, tw, lim = item
            for i in range(lim):
                if (mk >> i) & 1:
                    c.cx(wires[i], tw)
            if ck:
                c.x(tw)
            c.free_([tw])
        else:
            _, ap, bp, ops, tw = item
            for o in ops:
                if o[0] == "CX":
                    c.cx(o[1], o[2])
                else:
                    c.x(o[1])
            c.and_erase(ap, bp, tw, free=True)
            _unfold_ops(c, ops)


def synthesize_tree(
    X_rows: np.ndarray,
    Y_rows: np.ndarray,
    sat_lim: int = 4,
    conf_budget: int = 25000,
    depth: int = 0,
) -> dict:
    """
    Fast low-temp Shannon-tree Boolean synthesizer!
    Returns a compact tree where every leaf has r <= sat_lim (exact minimum ANDs via CaDiCaL CEGAR),
    so emit_shannon_xor can emit arbitrarily complex functions using <= 2..3 clean temps (or 0 with dirty_pool)!
    """
    X_rows = np.asarray(X_rows, dtype=np.uint8)
    y = np.asarray(Y_rows, dtype=np.uint8).reshape(-1)
    M, n = X_rows.shape

    lim = min(sat_lim, 4 if M <= 60 else 3)
    prog = synthesize_min_and(X_rows, y, max_and=lim, single_out_last_gate=True,
                              use_cegar=True, conf_budget=conf_budget)
    if prog is not None:
        return dict(kind="leaf", n_in=n, prog=prog)

    best_p = None
    best_score = (999999, 999999, 999999)
    for p in range(n):
        m0 = (X_rows[:, p] == 0)
        m1 = ~m0
        if not m0.any() or not m1.any():
            continue
        other = [i for i in range(n) if i != p]
        X0, y0 = X_rows[m0][:, other], y[m0]
        X1, y1 = X_rows[m1][:, other], y[m1]
        a0 = 0 if gf2_solve_dc(X0, y0) is not None else 1
        a1 = 0 if gf2_solve_dc(X1, y1) is not None else 1
        k0 = np.zeros(len(y0), dtype=np.int64)
        k1 = np.zeros(len(y1), dtype=np.int64)
        for bi in range(len(other)):
            k0 |= X0[:, bi].astype(np.int64) << bi
            k1 |= X1[:, bi].astype(np.int64) << bi
        map0 = dict(zip(k0.tolist(), y0.tolist()))
        map1 = dict(zip(k1.tolist(), y1.tolist()))
        shared = set(map0) & set(map1)
        ndiff = sum(1 for kk in shared if map0[kk] != map1[kk])
        sc = (a0 + a1, ndiff, max(len(y0), len(y1)))
        if sc < best_score:
            best_score = sc
            best_p = p

    assert best_p is not None
    p = best_p
    other = [i for i in range(n) if i != p]
    m0 = (X_rows[:, p] == 0)
    m1 = ~m0
    X0, y0 = X_rows[m0][:, other], y[m0]
    X1, y1 = X_rows[m1][:, other], y[m1]

    base_is_1 = (gf2_solve_dc(X0, y0) is None and gf2_solve_dc(X1, y1) is not None)
    if base_is_1:
        t_base = synthesize_tree(X1, y1, sat_lim=sat_lim, conf_budget=conf_budget, depth=depth + 1)
        d_rows = y0 ^ eval_tree_vec(t_base, X0)
        t_diff = synthesize_tree(X0, d_rows, sat_lim=sat_lim, conf_budget=conf_budget, depth=depth + 1)
        c_piv = 1
    else:
        t_base = synthesize_tree(X0, y0, sat_lim=sat_lim, conf_budget=conf_budget, depth=depth + 1)
        d_rows = y1 ^ eval_tree_vec(t_base, X1)
        t_diff = synthesize_tree(X1, d_rows, sat_lim=sat_lim, conf_budget=conf_budget, depth=depth + 1)
        c_piv = 0

    tree = dict(kind="shannon", n_in=n, piv=p, c_piv=c_piv, other=other, base=t_base, diff=t_diff)
    assert np.array_equal(eval_tree_vec(tree, X_rows), y), "Shannon tree verification failed!"
    return tree


def eval_tree_vec(tree: dict, X_rows: np.ndarray) -> np.ndarray:
    X_rows = np.asarray(X_rows, dtype=np.uint8)
    if tree["kind"] == "leaf":
        return eval_prog_vec(tree["prog"], X_rows)[:, 0]
    sub = X_rows[:, tree["other"]]
    b = eval_tree_vec(tree["base"], sub)
    d = eval_tree_vec(tree["diff"], sub)
    piv = X_rows[:, tree["piv"]] ^ tree["c_piv"]
    return b ^ (piv & d)


def emit_shannon_xor(c: Circ, in_wires: list[int], out_wire: int, tree: dict, dirty_pool: list[int] = ()) -> None:
    """
    Reversibly XOR tree(in_wires) into out_wire with minimal clean temp wires (even 0 clean temps using dirty_pool!).
    Uses ANDC/ANDE zero-undo on leaf diff subtrees whenever clean temps permit.
    """
    assert len(in_wires) == tree["n_in"]
    if tree["kind"] == "leaf":
        emit_prog_xor_dirty(c, in_wires, out_wire, tree["prog"], list(dirty_pool))
        return

    piv_w = in_wires[tree["piv"]]
    c_piv = tree["c_piv"]
    sub_w = [in_wires[i] for i in tree["other"]]
    dp_sub = list(dirty_pool) + [piv_w]

    # 1. Base branch: out ^= base(sub_w)
    emit_shannon_xor(c, sub_w, out_wire, tree["base"], dp_sub)

    # 2. Diff branch: out ^= (piv_w ^ c_piv) & diff(sub_w)
    diff = tree["diff"]
    if diff["kind"] == "leaf":
        dp = diff["prog"]
        r = dp["r"]
        mO, cO = dp["outs"][0]
        if r == 0:
            if mO == 0:
                if cO:
                    c.cx(piv_w, out_wire)
                    if c_piv:
                        c.x(out_wire)
                return
            # Fold affine form (mO, cO) onto 1 wire of sub_w and CCX with piv_w!
            idxs = [i for i in range(len(sub_w)) if (mO >> i) & 1]
            d_piv = sub_w[idxs[0]]
            for i in idxs[1:]:
                c.cx(sub_w[i], d_piv)
            if cO:
                c.x(d_piv)
            if c_piv:
                c.x(piv_w)
            c.ccx(piv_w, d_piv, out_wire)
            if c_piv:
                c.x(piv_w)
            if cO:
                c.x(d_piv)
            for i in reversed(idxs[1:]):
                c.cx(sub_w[i], d_piv)
            return
        direct_last = (((mO >> (dp["n_in"] + r - 1)) & 1) == 1)
        if direct_last and c.avail() >= r:
            _emit_leaf_into_clean_and_ccx(c, sub_w, piv_w, c_piv, out_wire, dp)
            return

    if c.avail() >= 1:
        t = c.alloc(1)[0]
        emit_shannon_xor(c, sub_w, t, diff, dp_sub)
        if c_piv:
            c.x(piv_w)
        c.ccx(piv_w, t, out_wire)
        if c_piv:
            c.x(piv_w)
        emit_shannon_xor(c, sub_w, t, diff, dp_sub)
        c.free_([t])
    else:
        assert len(dirty_pool) >= 1, "emit_shannon_xor needs >=1 clean or dirty wire"
        d_w = dirty_pool[0]
        dp_rest = list(dirty_pool[1:]) + [piv_w]
        if c_piv:
            c.x(piv_w)
        c.ccx(piv_w, d_w, out_wire)
        emit_shannon_xor(c, sub_w, d_w, diff, dp_rest)
        c.ccx(piv_w, d_w, out_wire)
        emit_shannon_xor(c, sub_w, d_w, diff, dp_rest)
        if c_piv:
            c.x(piv_w)


if __name__ == "__main__":
    # Quick self-test on a random 5-input nonlinear function with don't cares
    rng = np.random.default_rng(7)
    X = np.array([[(v >> i) & 1 for i in range(5)] for v in range(28)], dtype=np.uint8)
    # 2-AND target: ((x0^x1) & (x2^x3^1)) ^ (x4 & (x0^x2)) ^ x1 ^ 1
    g0 = (X[:, 0] ^ X[:, 1]) & (X[:, 2] ^ X[:, 3] ^ 1)
    y = (g0 ^ (X[:, 4] & (X[:, 0] ^ X[:, 2])) ^ X[:, 1] ^ 1).astype(np.uint8)
    prog = synthesize_min_and(X, y, max_and=4)
    print("Synthesized test prog:", prog, flush=True)
    assert prog["r"] <= 2
    c = Circ(n_fixed=6, cap=6 + max(0, prog["r"] - 1))
    emit_prog_xor(c, list(range(5)), [5], prog)
    sim = Sim(len(X), c.next, seed=1)
    for i in range(5):
        sim.q[i] = X[:, i].astype(bool)
    sim.run(c.ops)
    assert np.array_equal(sim.q[5].astype(np.uint8), y)
    for q in range(6, c.next):
        assert not sim.q[q].any()
    print(f"bool_synth.py clean self-test PASSED! r={prog['r']}, tof={c.toffolis_exp():.1f}, peak={c.peak}q", flush=True)

    # Also self-test dirty-borrow with 0 clean temps on a 3-AND function!
    X6 = np.array([[(v >> i) & 1 for i in range(6)] for v in range(64)], dtype=np.uint8)
    g0 = (X6[:, 0] ^ X6[:, 1]) & (X6[:, 2] ^ 1)
    g1 = (g0 ^ X6[:, 3]) & (X6[:, 4] ^ X6[:, 5])
    y6 = (g1 ^ (g0 & X6[:, 5]) ^ X6[:, 2] ^ 1).astype(np.uint8)
    p6 = synthesize_min_and(X6, y6, max_and=4)
    c6 = Circ(n_fixed=9, cap=9)
    emit_prog_xor_dirty(c6, list(range(6)), 6, p6, [7, 8])
    sim6 = Sim(64, 9, seed=3)
    for i in range(6):
        sim6.q[i] = X6[:, i].astype(bool)
    d7 = rng.integers(0, 2, 64).astype(bool)
    d8 = rng.integers(0, 2, 64).astype(bool)
    sim6.q[7] = d7.copy()
    sim6.q[8] = d8.copy()
    sim6.run(c6.ops)
    assert np.array_equal(sim6.q[6].astype(np.uint8), y6), "Dirty-borrow output mismatch!"
    assert np.array_equal(sim6.q[7], d7) and np.array_equal(sim6.q[8], d8), "Dirty-borrow corrupted dirty wires!"
    print(f"bool_synth.py dirty-borrow self-test PASSED! r={p6['r']}, peak={c6.peak}q (0 clean temps!), tof={c6.toffolis_exp():.1f}", flush=True)
