#!/usr/bin/env python3
"""5-second exact min-AND synthesizer for the remaining two subproblems:
  1. m6_c3_m1_c1 split on s -> 2 x (5 inputs, ~30 rows -> <1s each!)
  2. m6_q17 split on (w25, w24, w23) -> 8 x (5 inputs, ~24 rows -> <0.5s each!)
"""
import json, sys, time
from pathlib import Path

WORK = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools")
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m6_progs"
sys.path.insert(0, str(TOOLS))

import invsqrt_fk_minand_sb as SB
from pysat.solvers import Solver


def load_prob(p):
    d = json.load(open(p))
    rows = int(d["rows"])
    names = [x["name"] for x in d["inputs"]]
    ins = [int(x["tt"], 16) for x in d["inputs"]]
    tg = int(d["target"], 16)
    pats = {}
    for r in range(rows):
        x = tuple((t >> r) & 1 for t in ins)
        pats[x] = ((tg >> r) & 1,)
    return names, pats


def solve_minand(names, pats, kmin=0, kmax=5, out_path=None):
    n = len(names)
    t0 = time.time()
    # Try k=0 (affine!) via quick GF(2) check
    if kmin == 0:
        import numpy as np
        rows = list(pats.items())
        M = np.zeros((len(rows), n + 2), dtype=np.uint8)
        for ri, (x, (y,)) in enumerate(rows):
            M[ri, 0] = 1
            for j in range(n): M[ri, 1 + j] = x[j]
            M[ri, -1] = y
        r = 0; piv = []
        for c in range(n + 1):
            p = np.where(M[r:, c] == 1)[0]
            if len(p) == 0: continue
            p = p[0] + r
            if p != r: M[[r, p]] = M[[p, r]]
            mk = M[:, c] == 1; mk[r] = False; M[mk] ^= M[r]
            piv.append((r, c)); r += 1
        if not M[r:, -1].any():
            sol = [0] * (n + 1)
            for rr, cc in piv: sol[cc] = int(M[rr, -1])
            out = ([-1] if sol[0] else []) + [j for j in range(n) if sol[1 + j]]
            prog = {"inputs": list(names), "gates": [], "outputs": [out]}
            if out_path: json.dump(prog, open(out_path, "w"))
            print(f"  {out_path.name}: k=0 AFFINE ({len(pats)} rows, 0.00s)", flush=True)
            return prog
        kmin = 1
    for k in range(kmin, kmax + 1):
        cls, coef = SB.encode(pats, n, 1, k)
        with Solver(name="cadical195", bootstrap_with=cls) as S:
            if S.solve():
                mod = set(S.get_model())
                gates = []
                for t in range(k):
                    L = [j for j in range(n + t) if coef[(t, "L", j)] in mod]
                    R = [j for j in range(n + t) if coef[(t, "R", j)] in mod]
                    gates.append({"left": L, "right": R})
                out = [-1] if coef[("o", 0, 0)] in mod else []
                out += [j - 1 for j in range(1, 1 + n + k) if coef[("o", 0, j)] in mod]
                prog = {"inputs": list(names), "gates": gates, "outputs": [out]}
                for x, (y,) in pats.items():
                    v = list(x)
                    for g in gates:
                        a = 0
                        for i in g["left"]: a ^= v[i]
                        b = 0
                        for i in g["right"]: b ^= v[i]
                        v.append(a & b)
                    o = 0
                    for i in out: o ^= (1 if i == -1 else v[i])
                    assert o == y
                if out_path: json.dump(prog, open(out_path, "w"))
                print(f"  {out_path.name}: k={k} SAT ({len(pats)} rows, {time.time()-t0:.2f}s)", flush=True)
                return prog
    raise RuntimeError(f"Failed up to k={kmax}")


def main():
    # 1. m6_c3_m1_c1 split on s (idx 6) -> 5 inputs [m0..m4]
    names3, pats3 = load_prob(PROGS / "prob_c3.json")
    for sv in (0, 1):
        sub = {x[:5]: y for x, y in pats3.items() if x[5] == 1 and x[7] == 1 and x[6] == sv}
        solve_minand(names3[:5], sub, kmin=0, kmax=5, out_path=PROGS / f"m6_c3_m1_c1_s{sv}.prog.json")

    # 2. m6_q17 split on (w25=idx7, w24=idx6, w23=idx5) -> 5 inputs [q16, w19, w20, w21, w22]
    names17, pats17 = load_prob(PROGS / "prob_q17.json")
    for idx3 in range(8):
        w23, w24, w25 = idx3 & 1, (idx3 >> 1) & 1, (idx3 >> 2) & 1
        sub = {x[:5]: y for x, y in pats17.items() if x[5] == w23 and x[6] == w24 and x[7] == w25}
        solve_minand(names17[:5], sub, kmin=0, kmax=5, out_path=PROGS / f"m6_q17_b{w25}{w24}{w23}.prog.json")

    print("ALL REMAINING SUBPROGRAMS DONE!", flush=True)


if __name__ == "__main__":
    main()
