#!/usr/bin/env python3
"""
sat_inv6_z3_strike.py — Exact CaDiCaL 1.9.5 Z_3-Equivariant inv6 Synthesis!
Why Z_3? Because GF(2^6) = GF((2^2)^3) has Z_3 Frobenius symmetry (x -> x^4, fixing GF(4)),
NOT Z_6 symmetry (we proved x^5 is UNSAT under Z_6 even at M=8!).
Every Z_3 layer is either '3' (3 ANDs) or '1' (1 AND fixed by x->x^4).
Degree-5 rank >= 6 requires at least two '3' layers in the final depth>=3 stage!
Targets: M = 15 (3+3+3+3+3), 14 (3+1+1+3+3+3, 3+3+1+1+3+3), 16 (3+3+1+3+3+3), 18 (6x3)!
Also runs a quick inv4 M=5 exact SAT check to verify our unconstrained SAT synthesizer!
"""

import sys
import time
import json
from sat_forge_core import OUT_DIR, CNFBuilder, nb_inv6, gf4_inv
from sat_inv6_hunter import solve_equivariant_map

def solve_inv4_exact(M: int = 5):
    t0 = time.time()
    cnf = CNFBuilder("cadical195")
    L_vars, R_vars = [], []
    for g in range(M):
        nw = 4 + g
        Lv = cnf.new_vars(nw)
        Rv = cnf.new_vars(nw)
        L_vars.append(Lv); R_vars.append(Rv)
        cnf.add_clause(Lv)
        cnf.add_lex_lt(Lv, Rv)
    O_vars = [cnf.new_vars(4 + M) for _ in range(4)]
    c0 = cnf.new_var(); cnf.fix_var(c0, 0)
    c1 = cnf.new_var(); cnf.fix_var(c1, 1)
    for x in range(1, 16):
        y = gf4_inv(x)
        wvals = [c1 if ((x >> i) & 1) else c0 for i in range(4)]
        for g in range(M):
            lt, rt = [], []
            for i in range(4 + g):
                if wvals[i] == c0: continue
                elif wvals[i] == c1: lt.append(L_vars[g][i]); rt.append(R_vars[g][i])
                else: lt.append(cnf.make_and(L_vars[g][i], wvals[i])); rt.append(cnf.make_and(R_vars[g][i], wvals[i]))
            wvals.append(cnf.make_and(cnf.make_xor_list(lt, 0), cnf.make_xor_list(rt, 0)))
        for b in range(4):
            ot = []
            for i in range(4 + M):
                if wvals[i] == c0: continue
                elif wvals[i] == c1: ot.append(O_vars[b][i])
                else: ot.append(cnf.make_and(O_vars[b][i], wvals[i]))
            cnf.assert_xor_eq(ot, (y >> b) & 1)
    res = cnf.solve()
    dt = time.time() - t0
    if not res:
        print(f"[inv4 exact M={M}] CERTIFIED UNSAT in {dt:.3f}s", flush=True)
        return None
    m = cnf.get_model()
    Lm = [sum(m[v] << i for i, v in enumerate(Lv)) for Lv in L_vars]
    Rm = [sum(m[v] << i for i, v in enumerate(Rv)) for Rv in R_vars]
    Om = [sum(m[v] << i for i, v in enumerate(Ov)) for Ov in O_vars]
    # Verify 16/16!
    for x in range(16):
        vec = x
        for g in range(M):
            if (bin(vec & Lm[g]).count("1") & 1) & (bin(vec & Rm[g]).count("1") & 1):
                vec |= (1 << (4 + g))
        yg = sum(((bin(vec & Om[b]).count("1") & 1) << b) for b in range(4))
        assert yg == gf4_inv(x)
    print(f"[inv4 exact M={M}] *** EXACT VERIFIED 5-AND inv4 (16/16 PASS) in {dt:.3f}s! *** L={Lm} R={Rm} O={Om}", flush=True)
    (OUT_DIR / f"sat_inv4_exact_M{M}.json").write_text(json.dumps({"M": M, "L": Lm, "R": Rm, "O": Om, "elapsed_s": dt}, indent=2))
    return (Lm, Rm, Om)

def main():
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 250000
    print("=== Sanity + Exact Optimal inv4 (M=4 UNSAT, M=5 SAT) ===", flush=True)
    solve_inv4_exact(4)
    solve_inv4_exact(5)

    print("\n=== Z_3-Equivariant inv6 SAT Attack (M=14, 15, 16, 17, 18) ===", flush=True)
    specs = [
        # M = 15 (THE 15-AND TARGET — 5 Z_3 layers!)
        ["3", "3", "3", "3", "3"],
        # M = 14 (SUB-15 WORLD RECORD!)
        ["3", "3", "1", "1", "3", "3"],
        ["3", "1", "3", "1", "3", "3"],
        # M = 13 (SUPER RECORD!)
        ["3", "3", "1", "3", "3"],
        # M = 16 (BEATS VOODOO 19 BY 3 T!)
        ["3", "3", "1", "3", "3", "3"],
        ["3", "3", "3", "1", "3", "3"],
        # M = 17 (BEATS VOODOO 19 BY 2 T!)
        ["3", "3", "1", "1", "3", "3", "3"],
        # M = 18 (BEATS VOODOO 19 BY 1 T!)
        ["3", "3", "3", "3", "3", "3"],
    ]
    for sp in specs:
        solve_equivariant_map("inv6", nb_inv6, sp, group_order=3, max_conflicts=budget)

if __name__ == "__main__":
    main()
