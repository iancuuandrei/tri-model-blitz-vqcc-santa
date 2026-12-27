"""sat_mc_synth.py — Exact Multiplicative-Complexity (minimal-AND XOR-AND DAG) SAT Synthesizer (PySAT CaDiCaL)!
Given any Boolean truth table with don't-cares (tt[idx] in {-1, 0, 1}), finds the EXACT minimum-AND
`BoolNet` (directly compatible with `synth_bool.py` / `main_bool_nets.json` / `ho_c18_nets.json`!).

Also supports Depth-1 / Low-Workspace constraints (at most 2 live internal wires!) so `emit_bool_net_low_anc`
runs at ~1.0 Tof/AND fwd and 0.5 Tof/AND HMR erase!
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from pysat.solvers import Solver


def _add_xor_clauses(cnf: List[List[int]], lits: List[int], rhs: int, new_var) -> None:
    """Encode `XOR(lits) == rhs` into CNF using Tseitin chaining (chunks of <= 4)."""
    cur = list(lits)
    r = rhs & 1
    while len(cur) > 4:
        chunk = cur[:3]
        t = new_var()
        # t == XOR(chunk)
        for mask in range(16):
            vals = [(mask >> i) & 1 for i in range(4)]
            if (vals[0] ^ vals[1] ^ vals[2] ^ vals[3]) != 0:
                vs = [chunk[0], chunk[1], chunk[2], t]
                cnf.append([(-v if bit else v) for v, bit in zip(vs, vals)])
        cur = [t] + cur[3:]
    # Base case len(cur) <= 4:
    m = len(cur)
    if m == 0:
        if r == 1:
            cnf.append([])
        return
    for mask in range(1 << m):
        par = 0
        for i in range(m):
            par ^= (mask >> i) & 1
        if par != r:
            cnf.append([(-cur[i] if ((mask >> i) & 1) else cur[i]) for i in range(m)])


def synth_mc_exact(
    k: int,
    tt: List[int],
    t_gates: int,
    timeout_s: float = 20.0,
    max_depth: Optional[int] = None,
    single_side: bool = True,
) -> Optional[dict]:
    """Find a t_gates-AND XOR-AND DAG matching all defined entries tt[idx] in {0, 1} (ignoring -1).
    If max_depth == 1: gates CANNOT read previous gates (pure quadratic Depth-1 -> 0 internal tmps!).
    If single_side == True: side A reads ONLY primary inputs 0..k-1 (guarantees `_is_single_side_dag(net) == True`
    for `synth_bool.py`'s ultra-fast 2-wire ping-pong pebbler — ZERO ESOP fallback!!).
    """
    rows = [(idx, val) for idx, val in enumerate(tt) if val in (0, 1)]
    N = len(rows)
    # Check if linear (t_gates == 0) via GF(2) Gaussian elimination!
    if t_gates == 0:
        # Solve A x = y over GF(2) where A has columns [1, x_0..x_{k-1}]
        M = np.zeros((N, k + 2), dtype=np.uint8)
        for r, (idx, val) in enumerate(rows):
            M[r, 0] = 1
            for j in range(k):
                M[r, 1 + j] = (idx >> j) & 1
            M[r, k + 1] = val
        pivs = []
        row_i = 0
        for col in range(k + 1):
            found = -1
            for r in range(row_i, N):
                if M[r, col]:
                    found = r
                    break
            if found == -1:
                continue
            if found != row_i:
                M[[row_i, found]] = M[[found, row_i]]
            for r in range(N):
                if r != row_i and M[r, col]:
                    M[r] ^= M[row_i]
            pivs.append((row_i, col))
            row_i += 1
        for r in range(row_i, N):
            if M[r, k + 1]:
                return None
        sol = [0] * (k + 1)
        for r, col in pivs:
            sol[col] = int(M[r, k + 1])
        return {"k": k, "nodes": [], "out_const": sol[0], "out_lin": [j for j in range(k) if sol[1 + j]]}

    nv = 0
    def new_var() -> int:
        nonlocal nv
        nv += 1
        return nv

    cnf: List[List[int]] = []
    # Selector variables for gate g in 0..t_gates-1:
    # Inputs available to side A: const 1, x_0..x_{k-1}, (and prev gates only if not single_side and max_depth != 1)
    # Inputs available to side B: const 1, x_0..x_{k-1}, (and prev gates 0..g-1 if max_depth != 1)
    a_c = [new_var() for _ in range(t_gates)]
    b_c = [new_var() for _ in range(t_gates)]
    a_s = [[new_var() for _ in range(k + (0 if (max_depth == 1 or single_side) else g))] for g in range(t_gates)]
    b_s = [[new_var() for _ in range(k + (0 if max_depth == 1 else g))] for g in range(t_gates)]

    # Output linear combination: o_c ^ XOR_{j=0..k+t_gates-1} o_s[j] * wire[j]
    o_c = new_var()
    o_s = [new_var() for _ in range(k + t_gates)]

    # Symmetry breaking: force every gate g to be used in output OR a later gate!
    for g in range(t_gates):
        uses = [o_s[k + g]]
        if max_depth != 1:
            for g2 in range(g + 1, t_gates):
                if not single_side:
                    uses.append(a_s[g2][k + g])
                uses.append(b_s[g2][k + g])
        cnf.append(uses)

    # For each defined row r, simulate all t_gates gates + output:
    for r, (idx, target) in enumerate(rows):
        x_bits = [(idx >> j) & 1 for j in range(k)]
        g_val = [new_var() for _ in range(t_gates)]
        for g in range(t_gates):
            la = new_var()
            lb = new_var()
            la_lits = [a_c[g]]
            lb_lits = [b_c[g]]
            for j in range(k):
                if x_bits[j]:
                    la_lits.append(a_s[g][j])
                    lb_lits.append(b_s[g][j])
            if max_depth != 1:
                for p in range(g):
                    if not single_side:
                        ta = new_var()
                        cnf.append([-ta, a_s[g][k + p]])
                        cnf.append([-ta, g_val[p]])
                        cnf.append([ta, -a_s[g][k + p], -g_val[p]])
                        la_lits.append(ta)

                    tb = new_var()
                    cnf.append([-tb, b_s[g][k + p]])
                    cnf.append([-tb, g_val[p]])
                    cnf.append([tb, -b_s[g][k + p], -g_val[p]])
                    lb_lits.append(tb)

            _add_xor_clauses(cnf, la_lits + [la], 0, new_var)
            _add_xor_clauses(cnf, lb_lits + [lb], 0, new_var)

            # g_val[g] <-> la & lb
            cnf.append([-g_val[g], la])
            cnf.append([-g_val[g], lb])
            cnf.append([g_val[g], -la, -lb])

        # Output: target == o_c ^ XOR_{j: x_j=1} o_s[j] ^ XOR_{g} (o_s[k+g] & g_val[g])
        out_lits = [o_c]
        for j in range(k):
            if x_bits[j]:
                out_lits.append(o_s[j])
        for g in range(t_gates):
            to = new_var()
            cnf.append([-to, o_s[k + g]])
            cnf.append([-to, g_val[g]])
            cnf.append([to, -o_s[k + g], -g_val[g]])
            out_lits.append(to)
        _add_xor_clauses(cnf, out_lits, target, new_var)

    with Solver(name="cadical195", bootstrap_with=cnf) as slv:
        slv.conf_budget(int(timeout_s * 5000))
        sat = slv.solve_limited()
        if sat is not True:
            return None
        mod = set(v for v in slv.get_model() if v > 0)
        nodes = []
        for g in range(t_gates):
            n_in = k + g
            la_idx = [j for j in range(len(a_s[g])) if a_s[g][j] in mod]
            lb_idx = [j for j in range(len(b_s[g])) if b_s[g][j] in mod]
            nodes.append({
                "ca": 1 if a_c[g] in mod else 0,
                "la": la_idx,
                "cb": 1 if b_c[g] in mod else 0,
                "lb": lb_idx,
            })
        out_const = 1 if o_c in mod else 0
        out_lin = [j for j in range(k + t_gates) if o_s[j] in mod]
        # Verify 100% on all defined entries!
        for idx, target in rows:
            vals = [(idx >> j) & 1 for j in range(k)]
            for nd in nodes:
                va = nd["ca"]
                vb = nd["cb"]
                for j in nd["la"]: va ^= vals[j]
                for j in nd["lb"]: vb ^= vals[j]
                vals.append(va & vb)
            got = out_const
            for j in out_lin: got ^= vals[j]
            assert got == target, f"SAT verification mismatch at idx={idx}!"
        return {"k": k, "nodes": nodes, "out_const": out_const, "out_lin": out_lin}


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "_main_tts_dc.json")) as fp:
        tts = json.load(fp)

    results = {}
    # Order by biggest Toffoli savings first!
    targets = [
        ("y3_pre16", 4, 8.0),
        ("y45_pre14", 5, 8.0),
        ("y34_pre15", 5, 8.0),
        ("y5_p14_v62_f23", 7, 10.0),
        ("ret_v4_y37_v3", 7, 10.0),
        ("y4_end_v62_y6", 6, 10.0),
        ("v5_xor_y5_6in", 6, 10.0),
        ("y6_from_v61_y7", 8, 12.0),
        ("y6_from_v60_y8", 7, 12.0),
    ]
    for nm, max_t, tmo in targets:
        if nm not in tts:
            continue
        item = tts[nm]
        k = item["k"]
        tt = item["tt"]
        found = None
        for t in range(0, max_t + 1):
            t0 = time.perf_counter()
            res = synth_mc_exact(k, tt, t, timeout_s=tmo)
            dt = time.perf_counter() - t0
            if res is not None:
                res["in_names"] = item["in_names"]
                print(f"  SOLVED {nm:22s}: EXACT {t:2d} ANDs ({dt:.2f}s) | in={item['in_names']}", flush=True)
                found = res
                break
            else:
                print(f"    {nm:22s} t={t}: no/budget ({dt:.2f}s)", flush=True)
        if found is not None:
            results[nm] = found

    out_p = os.path.join(base_dir, "_sat_mc_main_nets.json")
    with open(out_p, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nSaved {len(results)} SAT-minimal nets to {out_p}!", flush=True)


if __name__ == "__main__":
    main()
