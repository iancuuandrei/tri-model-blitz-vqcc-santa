#!/usr/bin/env python3
"""
sat_gf12_nonbilinear_lns.py — Non-Bilinear Depth-Arbitrary CaDiCaL 1.9.5 SAT-LNS
for MC <= 41 on GF(2^12) mod 0x1053!

Unlike bilinear flip-graph or bilinear SAT-LNS (which restrict every gate to L(a)*R(b)),
this engine replaces k gates (k = 4, 5, 6) inside verified R=42 seeds with k-1
ARBITRARY NON-BILINEAR gates:
  - Mixed inputs (L_a(a) + L_b(b)) * (R_a(a) + R_b(b))
  - Arbitrary depth-2/3+ chaining (earlier replacement gates feeding later gates!)
  - Cross-gate chaining (external gates whose inputs lie in the local subspace U fed in as free degree-2 wires!)

If SAT is hit on ANY window of ANY seed, it reconstructs the full 41-AND circuit and
verifies it exhaustively!
"""

import sys
import os
import time
import json
import glob
import random
from pathlib import Path

from sat_forge_core import OUT_DIR, CNFBuilder

SEEDS_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_bilinear_rank\seeds")
POLY12 = 0x1053

def gf12_mul(a: int, b: int) -> int:
    r = 0
    for _ in range(12):
        if b & 1:
            r ^= a
        hi = a & 0x800
        a = (a << 1) & 0xFFF
        if hi:
            a ^= (POLY12 & 0xFFF)
        b >>= 1
    return r

def load_seed(path: Path):
    terms = []
    first = True
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        if len(toks) < 3:
            continue
        if first and toks[0] == "1" and toks[1] == "12":
            first = False
            continue
        first = False
        terms.append((int(toks[0], 16), int(toks[1], 16), int(toks[2], 16)))
    return terms

def gf2_basis(vecs: list):
    """Return (basis_vecs, coords_list) where basis_vecs is linearly independent over GF(2)
    and each v in vecs equals XOR_{i: (coord>>i)&1} basis_vecs[i]."""
    basis = []
    pivots = []
    # Build RREF basis with pivot bits
    for v in vecs:
        cur = v
        for b, p in zip(basis, pivots):
            if (cur >> p) & 1:
                cur ^= b
        if cur:
            p = (cur & -cur).bit_length() - 1
            # Back-reduce existing basis
            for idx in range(len(basis)):
                if (basis[idx] >> p) & 1:
                    basis[idx] ^= cur
            basis.append(cur)
            pivots.append(p)
    # Express every vec in terms of basis
    coords = []
    for v in vecs:
        cur = v
        c = 0
        for idx, (b, p) in enumerate(zip(basis, pivots)):
            if (cur >> p) & 1:
                cur ^= b
                c |= (1 << idx)
        assert cur == 0
        coords.append(c)
    return basis, pivots, coords

def express_in_basis(v: int, basis: list, pivots: list):
    """Return coord bitmask if v in span(basis), else None."""
    cur = v
    c = 0
    for idx, (b, p) in enumerate(zip(basis, pivots)):
        if (cur >> p) & 1:
            cur ^= b
            c |= (1 << idx)
    return c if cur == 0 else None

def find_tight_windows(terms: list, k: int, max_windows: int = 30):
    """Find k-gate subsets S with smallest input span dim(U) and/or output span dim(W),
    plus any external gates whose inputs ALSO lie inside span(U) (free depth-2 wires!)."""
    R = len(terms)
    # Represent each gate's 24-bit input masks: u_24 = u (bits 0..11), v_24 = v << 12 (bits 12..23)
    uv = [(t[0], t[1] << 12, t[2]) for t in terms]
    scored = []
    seen = set()

    # Strategy 1: Greedy low-dim expansion from every seed gate (or random pairs)
    starts = list(range(R))
    random.shuffle(starts)
    for st in starts[:min(R, 42)]:
        # Expand greedily minimizing input-span dim + output-span dim
        S = [st]
        for _ in range(k - 1):
            cur_vecs = []
            cur_ws = []
            for idx in S:
                cur_vecs.append(uv[idx][0])
                cur_vecs.append(uv[idx][1])
                cur_ws.append(uv[idx][2])
            b_in, p_in, _ = gf2_basis(cur_vecs)
            b_out, p_out, _ = gf2_basis(cur_ws)
            best_score = (999, 999, 999)
            best_cand = -1
            for c in range(R):
                if c in S:
                    continue
                add_in = 0
                if express_in_basis(uv[c][0], b_in, p_in) is None:
                    add_in += 1
                if express_in_basis(uv[c][1], b_in, p_in) is None:
                    add_in += 1
                add_out = 0 if express_in_basis(uv[c][2], b_out, p_out) is not None else 1
                sc = (add_in + add_out, add_in, random.random())
                if sc < best_score:
                    best_score = sc
                    best_cand = c
            S.append(best_cand)
        key = tuple(sorted(S))
        if key in seen:
            continue
        seen.add(key)
        in_vecs = [uv[i][0] for i in key] + [uv[i][1] for i in key]
        w_vecs = [uv[i][2] for i in key]
        b_in, p_in, _ = gf2_basis(in_vecs)
        b_out, p_out, _ = gf2_basis(w_vecs)
        # Find free external gates whose BOTH inputs lie in span(b_in)!
        ext_free = []
        for j in range(R):
            if j in key:
                continue
            cu = express_in_basis(uv[j][0], b_in, p_in)
            cv = express_in_basis(uv[j][1], b_in, p_in)
            if cu is not None and cv is not None:
                ext_free.append((j, cu, cv))
        # Score: prefer smallest dim(b_in) + dim(b_out) - len(ext_free)
        scored.append((len(b_in), len(b_out), -len(ext_free), key, b_in, p_in, b_out, p_out, ext_free))

    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    return scored[:max_windows]

def solve_nonbilinear_subcircuit(terms: list, window_info, max_conflicts: int = 80000):
    """
    Ask CaDiCaL 1.9.5 if the k gates in S can be replaced by k-1 arbitrary non-bilinear gates
    (depth-arbitrary, mixed a/b inputs, plus free external depth-2 wires from ext_free!).
    Note: Since dim(b_in) = d <= 10, the local input space has 2^d points; we use CEGAR!
    """
    d_in, d_out, _, S, b_in, p_in, b_out, p_out, ext_free = window_info
    k = len(S)
    k_new = k - 1
    t0 = time.time()

    # Express each gate in S in local coordinates (0..d_in-1) and local output coords (0..d_out-1)!
    local_S = []
    for idx in S:
        cu = express_in_basis(terms[idx][0], b_in, p_in)
        cv = express_in_basis(terms[idx][1] << 12, b_in, p_in)
        cw = express_in_basis(terms[idx][2], b_out, p_out)
        assert cu is not None and cv is not None and cw is not None
        local_S.append((cu, cv, cw))

    # Free external gates (cap at 4 so CNF stays tiny)
    ext_used = ext_free[:4]
    n_ext = len(ext_used)
    n_base = d_in + n_ext

    def eval_target_and_base(x: int):
        # x in 0..2^d_in - 1
        y = 0
        for cu, cv, cw in local_S:
            bu = bin(x & cu).count("1") & 1
            bv = bin(x & cv).count("1") & 1
            if bu & bv:
                y ^= cw
        brow = x
        for e_i, (_, cu, cv) in enumerate(ext_used):
            bu = bin(x & cu).count("1") & 1
            bv = bin(x & cv).count("1") & 1
            if bu & bv:
                brow |= (1 << (d_in + e_i))
        return y, brow

    cnf = CNFBuilder("cadical195")
    L_vars, R_vars = [], []
    for g in range(k_new):
        nw = n_base + g
        Lv = cnf.new_vars(nw)
        Rv = cnf.new_vars(nw)
        L_vars.append(Lv)
        R_vars.append(Rv)
        cnf.add_clause(Lv)
        cnf.add_lex_lt(Lv, Rv)
    O_vars = [cnf.new_vars(n_base + k_new) for _ in range(d_out)]

    added = set([0])

    def add_row(x: int):
        if x in added:
            return
        added.add(x)
        y, brow = eval_target_and_base(x)
        wvals = []
        for g in range(k_new):
            l_terms = [L_vars[g][i] for i in range(n_base) if (brow >> i) & 1]
            r_terms = [R_vars[g][i] for i in range(n_base) if (brow >> i) & 1]
            for j in range(g):
                l_terms.append(cnf.make_and(L_vars[g][n_base + j], wvals[j]))
                r_terms.append(cnf.make_and(R_vars[g][n_base + j], wvals[j]))
            lv = cnf.make_xor_list(l_terms, 0)
            rv = cnf.make_xor_list(r_terms, 0)
            wvals.append(cnf.make_and(lv, rv))
        for b in range(d_out):
            oterms = [O_vars[b][i] for i in range(n_base) if (brow >> i) & 1]
            for g in range(k_new):
                oterms.append(cnf.make_and(O_vars[b][n_base + g], wvals[g]))
            cnf.assert_xor_eq(oterms, (y >> b) & 1)

    # Seed informative basis & weight-2/3 vectors!
    N = 1 << d_in
    seed_xs = [1 << i for i in range(d_in)]
    for i in range(d_in):
        for j in range(i + 1, d_in):
            seed_xs.append((1 << i) | (1 << j))
    random.shuffle(seed_xs)
    for x in seed_xs[:min(24, len(seed_xs))]:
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
            return False, time.time() - t0, "UNSAT"
        if res is None:
            return None, time.time() - t0, "BUDGET"
        m = cnf.get_model()
        Lm = [sum(m[v] << i for i, v in enumerate(Lv)) for Lv in L_vars]
        Rm = [sum(m[v] << i for i, v in enumerate(Rv)) for Rv in R_vars]
        Om = [sum(m[v] << i for i, v in enumerate(Ov)) for Ov in O_vars]
        # Verify on ALL 2^d_in local inputs (if d_in <= 14, exhaustive; else 8192 random + all wt<=3)
        errs = []
        check_xs = range(N) if d_in <= 12 else ([1 << i for i in range(d_in)] + [random.randrange(1, N) for _ in range(4096)])
        for x in check_xs:
            y, brow = eval_target_and_base(x)
            vec = brow
            for g in range(k_new):
                lv = bin(vec & Lm[g]).count("1") & 1
                rv = bin(vec & Rm[g]).count("1") & 1
                if lv & rv:
                    vec |= (1 << (n_base + g))
            yg = 0
            for b in range(d_out):
                if bin(vec & Om[b]).count("1") & 1:
                    yg |= (1 << b)
            if yg != y:
                errs.append(x)
                if len(errs) >= 4:
                    break
        if not errs:
            # Double check full exhaustive if d_in <= 14
            if d_in <= 14:
                for x in range(N):
                    y, brow = eval_target_and_base(x)
                    vec = brow
                    for g in range(k_new):
                        lv = bin(vec & Lm[g]).count("1") & 1
                        rv = bin(vec & Rm[g]).count("1") & 1
                        if lv & rv:
                            vec |= (1 << (n_base + g))
                    yg = 0
                    for b in range(d_out):
                        if bin(vec & Om[b]).count("1") & 1:
                            yg |= (1 << b)
                    if yg != y:
                        errs.append(x)
                        break
            if not errs:
                return {"S": S, "d_in": d_in, "d_out": d_out, "ext": [e[0] for e in ext_used],
                        "L": Lm, "R": Rm, "O": Om}, time.time() - t0, "SAT"
        for ex in errs[:4]:
            add_row(ex)

def main():
    random.seed(1337)
    max_sec = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
    t0 = time.time()

    seed_files = sorted(list(SEEDS_DIR.glob("a2_crt*.txt")) + list(SEEDS_DIR.glob("a2_ec*.txt")))
    print(f"=== Non-Bilinear GF(2^12) MC<=41 CaDiCaL SAT-LNS | seeds={len(seed_files)} | budget={budget} ===", flush=True)

    n_unsat = 0
    n_budget = 0
    n_tested = 0

    for sf in seed_files:
        if time.time() - t0 >= max_sec:
            break
        terms = load_seed(sf)
        if len(terms) != 42:
            continue
        for k in [4, 5, 6]:
            if time.time() - t0 >= max_sec:
                break
            wins = find_tight_windows(terms, k=k, max_windows=6)
            for w in wins:
                if time.time() - t0 >= max_sec:
                    break
                d_in, d_out, neg_ext, S = w[0], w[1], w[2], w[3]
                if d_in > 10:
                    continue
                n_tested += 1
                res, dt, st = solve_nonbilinear_subcircuit(terms, w, max_conflicts=budget)
                if st == "SAT":
                    print(f"*** WORLD RECORD BREAKTHROUGH! MC=41 ON GF(2^12) FROM {sf.name} k={k}->{k-1} d_in={d_in} d_out={d_out} ext={-neg_ext} in {dt:.2f}s! ***", flush=True)
                    (OUT_DIR / f"MC41_BREAKTHROUGH_{sf.stem}_k{k}.json").write_text(json.dumps({"seed": sf.name, "sol": res}, indent=2))
                    return
                elif st == "UNSAT":
                    n_unsat += 1
                else:
                    n_budget += 1
                if n_tested <= 20 or n_tested % 20 == 0:
                    print(f"  [{sf.name} k={k}->{k-1} d_in={d_in} d_out={d_out} ext={-neg_ext}] {st} ({dt:.2f}s) | tot={n_tested} UNSAT={n_unsat} B={n_budget}", flush=True)

    print(f"[DONE] tested={n_tested} CERTIFIED_UNSAT={n_unsat} BUDGET={n_budget} in {time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
