#!/usr/bin/env python3
"""
sat_inv6_hunter.py — Laser-focused CaDiCaL 1.9.5 hunter for <=15-AND / <=18-AND GF(2^6) inversion
and sub-SOTA power maps (u^11, x^5, x^3, Stage-3 of GF((2^3)^2) and GF((2^2)^3)).
"""

import sys
import os
import time
import json
from pathlib import Path

from sat_forge_core import (
    OUT_DIR, CNFBuilder, nb_inv6, nb_pow6, rotl6,
    solve_equivariant_inv6, solve_stage3_inv6
)

def solve_equivariant_map(map_name: str, target_fn, orbit_spec: list, group_order: int,
                          max_conflicts: int = 300000):
    """General Z_6 or Z_3 equivariant SAT solver for ANY equivariant GF(2^6)->GF(2^6) map (e.g. inv6, u^11, x^5)."""
    t0 = time.time()
    M = sum(int(t[0]) for t in orbit_spec)
    spec_str = "+".join(orbit_spec)
    name = f"{map_name}_Z{group_order}_{spec_str}_M{M}"

    layers = [(6, 0)]
    cur_w = 6
    for typ in orbit_spec:
        sz = int(typ[0])
        layers.append((sz, cur_w))
        cur_w += sz
    total_w = cur_w

    def shift_wire(w: int, k: int) -> int:
        for sz, st in layers:
            if st <= w < st + sz:
                if group_order == 6:
                    return st + ((w - st + k) % sz)
                else:
                    if sz == 6:
                        return st + ((w - st + 2 * k) % 6)
                    elif sz == 3:
                        return st + ((w - st + k) % 3)
                    else:
                        return st
        raise ValueError(w)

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

    n_out_bits = 6 // group_order
    cnf = CNFBuilder("cadical195")

    L_layers, R_layers = [], []
    for l_idx, typ in enumerate(orbit_spec):
        sz, st = layers[l_idx + 1]
        Lv = cnf.new_vars(st)
        if typ == "3B":
            Rv = [Lv[shift_wire(w, 3)] for w in range(st)]
            cnf.add_clause(Lv)
        elif typ == "1" and group_order == 6:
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
                for w in range(st):
                    w3 = shift_wire(w, 3)
                    if w < w3:
                        cnf.add_clause([Lv[w], -Lv[w3]])
                        cnf.add_clause([-Lv[w], Lv[w3]])
                        cnf.add_clause([Rv[w], -Rv[w3]])
                        cnf.add_clause([-Rv[w], Rv[w3]])
            elif typ == "2A" or (typ == "1" and group_order == 3):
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

    O_vars = [cnf.new_vars(total_w) for _ in range(n_out_bits)]

    c0 = cnf.new_var(); cnf.fix_var(c0, 0)
    c1 = cnf.new_var(); cnf.fix_var(c1, 1)

    for x in reps:
        y = target_fn(x)
        wvals = [None] * total_w
        for i in range(6):
            wvals[i] = c1 if ((x >> i) & 1) else c0

        for l_idx, typ in enumerate(orbit_spec):
            sz, st = layers[l_idx + 1]
            Lv, Rv = L_layers[l_idx], R_layers[l_idx]
            for s in range(sz):
                l_terms, r_terms = [], []
                for w in range(st):
                    wp = shift_wire(w, s)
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
        print(f"[{name}] BUDGET HIT ({max_conflicts} conf) in {dt:.3f}s", flush=True)
        return None
    else:
        m = cnf.get_model()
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

        errs = 0
        for x in range(64):
            vec = x
            for g in range(M):
                lv = bin(vec & flat_L[g]).count("1") & 1
                rv = bin(vec & flat_R[g]).count("1") & 1
                if lv & rv:
                    vec |= (1 << (6 + g))
            yg = 0
            for b in range(6):
                if bin(vec & flat_O[b]).count("1") & 1:
                    yg |= (1 << b)
            if yg != target_fn(x):
                errs += 1
        assert errs == 0, f"VERIFICATION FAILED: {errs} errs!"
        print(f"[{name}] *** EXACT VERIFIED {M}-AND {map_name} BREAKTHROUGH (64/64 PASS) in {dt:.3f}s! ***", flush=True)
        sol = {
            "name": name, "map": map_name, "M": M, "basis": "NB_g41_poly0x43",
            "orbit_spec": orbit_spec, "group_order": group_order,
            "L_masks": flat_L, "R_masks": flat_R, "O_masks": flat_O,
            "elapsed_s": dt,
        }
        (OUT_DIR / f"sat_{name}.json").write_text(json.dumps(sol, indent=2))
        return sol


def solve_norm_stage3_inv6(M3: int, include_n: bool = True, max_conflicts: int = 200000):
    """
    Base wires from GF((2^3)^2) norm tower (cost = 9 ANDs: 6 for N=x^9, 3 for u=N^{-1}=x^{54}):
      x (6 bits) + u = x^{54} (3 bits) [+ N = x^9 (3 bits)].
    Find M3 ANDs computing inv6(x) = u * x^8 on all 64 inputs!
    Total ANDs = 9 + M3!
      M3=6 => 15-AND inv6!
      M3=5 => 14-AND inv6!
      M3=7 => 16-AND inv6!
      M3=8 => 17-AND inv6!
      M3=9 => 18-AND inv6!
    Also supports Z_6-equivariant final layer or unconstrained!
    """
    t0 = time.time()
    base_rows = []
    for x in range(64):
        x9 = nb_pow6(x, 9)
        x54 = nb_pow6(x, 54)
        assert rotl6(x9, 3) == x9 and rotl6(x54, 3) == x54
        b9 = x9 & 7
        b54 = x54 & 7
        if include_n:
            row = x | (b54 << 6) | (b9 << 9)
        else:
            row = x | (b54 << 6)
        base_rows.append(row)
    n_base = 12 if include_n else 9
    tag = f"norm_stage3_{n_base}w_M3_{M3}_tot{9+M3}"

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
            print(f"[{tag}] *** EXACT VERIFIED {9+M3}-AND inv6 BREAKTHROUGH (64/64 PASS) in {dt:.3f}s! ***", flush=True)
            sol = {"name": tag, "M3": M3, "total_ANDs": 9 + M3, "n_base": n_base,
                   "L_masks": Lm, "R_masks": Rm, "O_masks": Om, "elapsed_s": dt}
            (OUT_DIR / f"sat_{tag}.json").write_text(json.dumps(sol, indent=2))
            return sol
        for ex in errs[:4]:
            add_row(ex)


def main():
    mode = sys.argv[1]
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 200000

    if mode == "z6_deg5":
        # ONLY degree-5-viable Z_6 partitions (depth >= 3, last layer has 6 ANDs!)
        specs = [
            # M = 15 (the golden target!)
            ["3B", "3B", "3A", "6"],
            ["6", "3A", "6"],
            ["6", "3B", "6"],
            ["3B", "6", "6"],
            ["3A", "6", "6"],
            ["3B", "3A", "3A", "6"],
            ["3B", "3A", "3B", "6"],
            ["3B", "3B", "3B", "6"],
            # M = 14 (SUB-15 WORLD RECORD!)
            ["6", "2A", "6"],
            ["3B", "3B", "2A", "6"],
            ["2A", "6", "6"],
            # M = 13 (SUPER RECORD!)
            ["6", "1", "6"],
            ["3B", "3B", "1", "6"],
            # M = 16, 17, 18 (beats Voodoo 19 & Syed 20!)
            ["6", "3A", "1", "6"],
            ["6", "2A", "2A", "6"],
            ["6", "3B", "2A", "6"],
            ["6", "3A", "2A", "6"],
            ["3B", "3B", "3A", "3A", "6"],
            ["6", "6", "6"],
        ]
        for sp in specs:
            solve_equivariant_map("inv6", nb_inv6, sp, group_order=6, max_conflicts=budget)

    elif mode == "u11_and_stage3":
        # 1. Test Z_6-equivariant u -> u^11 (deg 3!) at M = 6, 7, 8, 9!
        # Remember: inv6(x) = ((x^5)^11)^8! So MC(inv6) <= MC(x^5) + MC(u^11)!
        u11_fn = lambda u: nb_pow6(u, 11)
        u11_specs = [
            ["1", "6"],        # M=7!
            ["2A", "6"],       # M=8!
            ["3A", "6"],       # M=9!
            ["3B", "6"],       # M=9!
            ["3B", "3A", "3B"],# M=9!
            ["3B", "3B", "3B"],# M=9!
            ["6", "6"],        # M=12
        ]
        print("=== Testing u^11 (deg 3) Z_6-equivariant ===", flush=True)
        for sp in u11_specs:
            solve_equivariant_map("u11", u11_fn, sp, group_order=6, max_conflicts=budget)

        # 2. Test Z_6-equivariant x^5 (deg 2!) at M = 6, 7, 8!
        x5_fn = lambda x: nb_pow6(x, 5)
        print("=== Testing x^5 (deg 2) Z_6-equivariant ===", flush=True)
        for sp in [["6"], ["6", "1"], ["6", "2A"], ["3B", "3B"], ["3B", "3B", "1"], ["3B", "3B", "2A"]]:
            solve_equivariant_map("x5", x5_fn, sp, group_order=6, max_conflicts=budget)

        # 3. Test GF((2^3)^2) Norm-tower Stage 3: (x, x^54, x^9) [9 ANDs] -> inv6 in M3 = 6, 7, 8, 9!
        print("=== Testing GF((2^3)^2) Norm-tower Stage 3 (9 + M3 ANDs) ===", flush=True)
        for m3 in [6, 7, 8]:
            solve_norm_stage3_inv6(m3, include_n=True, max_conflicts=budget)

        # 4. Test GF((2^2)^3) Cubic-tower Stage 3: (x^20, x^21) [11 ANDs] -> inv6 in M3 = 6, 7, 8!
        print("=== Testing GF((2^2)^3) Cubic-tower Stage 3 (11 + M3 ANDs) ===", flush=True)
        for m3 in [8, 7, 6]:
            solve_stage3_inv6(m3, include_x=False, max_conflicts=budget)

if __name__ == "__main__":
    main()
