#!/usr/bin/env python3
"""Fast exact min-AND synthesizer for all small m=6 Boolean subfunctions (each <= 55 care rows -> 1-5s each!).
Synthesizes:
  1. m6_du_b0, b1, b2 (5 inputs, 32 rows each)
  2. m6_cub5_b0, b1, b2, b3, b4 (5 inputs, 32 rows each)
  3. m6_c3 split on (M6[5], c2) -> 4 x (6 inputs, ~50 rows each)
  4. m6_q17 split on (w25, w24) -> 4 x (6 inputs, ~48 rows each)
"""
import json, os, sys, time
from pathlib import Path

WORK = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m6_progs"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SRC))

import invsqrt_fk_minand_sb as SB
import invsqrt_fw_chiprog as CP
from pysat.solvers import Solver


def solve_minand(names, pats, kmin=1, kmax=7, out_path=None):
    """Exact min-AND search for a single-output partial truth table pats: dict[tuple->(0|1,)]."""
    n = len(names)
    t0 = time.time()
    # Check k = 0 (affine!) first!
    for k in range(kmin, kmax + 1):
        cls, coef = SB.encode(pats, n, 1, k)
        with Solver(name="cadical195", bootstrap_with=cls) as S:
            sat = S.solve()
            dt = time.time() - t0
            if sat:
                mod = set(S.get_model())
                gates = []
                for t in range(k):
                    L = [j for j in range(n + t) if coef[(t, "L", j)] in mod]
                    R = [j for j in range(n + t) if coef[(t, "R", j)] in mod]
                    gates.append({"left": L, "right": R})
                out = [-1] if coef[("o", 0, 0)] in mod else []
                out += [j - 1 for j in range(1, 1 + n + k) if coef[("o", 0, j)] in mod]
                prog = {"inputs": list(names), "gates": gates, "outputs": [out]}
                # Verify 100% on pats!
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
                    assert o == y, (x, o, y)
                if out_path:
                    json.dump(prog, open(out_path, "w"))
                print(f"  {out_path.name if out_path else 'prog'}: k={k} SAT ({len(pats)} rows, {dt:.2f}s)", flush=True)
                return prog
            else:
                print(f"  {out_path.name if out_path else 'prog'}: k={k} UNSAT ({dt:.2f}s)", flush=True)
    raise RuntimeError(f"Failed up to k={kmax}")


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


def main():
    # 1. delta_u bits 0, 1, 2
    for b in range(3):
        outp = PROGS / f"m6_du_b{b}.prog.json"
        if not outp.exists():
            names, pats = load_prob(PROGS / f"prob_du_b{b}.json")
            solve_minand(names, pats, kmin=1, kmax=6, out_path=outp)

    # 2. CUB5 bits 0..4 (for clean 1-bit-at-a-time budget<=2 emission!)
    for b in range(5):
        outp = PROGS / f"m6_cub5_b{b}.prog.json"
        if not outp.exists():
            names = [f"a{i}" for i in range(5)]
            pats = {tuple((a >> i) & 1 for i in range(5)): ((CP.CUB5[a] >> b) & 1,) for a in range(32)}
            solve_minand(names, pats, kmin=1, kmax=6, out_path=outp)

    # 3. c3 split on (M6[5]=idx 5, c2=idx 7) -> remaining 6 inputs [m0,m1,m2,m3,m4,s]
    names3, pats3 = load_prob(PROGS / "prob_c3.json")
    sub3_names = [names3[i] for i in (0, 1, 2, 3, 4, 6)]
    for m5 in (0, 1):
        for c2v in (0, 1):
            outp = PROGS / f"m6_c3_m{m5}_c{c2v}.prog.json"
            if not outp.exists():
                sub = {}
                for x, y in pats3.items():
                    if x[5] == m5 and x[7] == c2v:
                        sx = (x[0], x[1], x[2], x[3], x[4], x[6])
                        sub[sx] = y
                solve_minand(sub3_names, sub, kmin=1, kmax=7, out_path=outp)

    # 4. q17 split on (w25=idx 7, w24=idx 6) -> remaining 6 inputs [q16,w19,w20,w21,w22,w23]
    names17, pats17 = load_prob(PROGS / "prob_q17.json")
    sub17_names = names17[:6]
    for w25 in (0, 1):
        for w24 in (0, 1):
            outp = PROGS / f"m6_q17_w{w25}{w24}.prog.json"
            if not outp.exists():
                sub = {}
                for x, y in pats17.items():
                    if x[7] == w25 and x[6] == w24:
                        sub[x[:6]] = y
                solve_minand(sub17_names, sub, kmin=1, kmax=7, out_path=outp)

    print("ALL SMALL M6 MIN-AND PROGRAMS SYNTHESIZED!!", flush=True)


if __name__ == "__main__":
    main()
