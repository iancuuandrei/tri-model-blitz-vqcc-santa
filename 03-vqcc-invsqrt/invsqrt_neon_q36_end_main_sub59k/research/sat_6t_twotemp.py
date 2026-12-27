# SPDX-License-Identifier: Apache-2.0
"""Test ALL 2-temp 6.00-T exact DAG topologies for q18 (7.0->6.0 T!) and w22 (6.5->6.0 T!) plus k=5 check."""
import numpy as np, time, random
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate

z = np.load(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research\states_cache.npz"))
v = z["v"]; signs = {t: z[f"signs_{t}"] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

targets = [
    ("q18", [B[2], w[20], w[21], w[22], w[23], w[24], w[25]], B[3]),
    ("w22", [B[6], B[5], B[4], B[3], B[2], B[1], w[21]], w[22]),
]

# All exact 2-temp 6.00-T DAG topologies (every internal gate computed on 2 clean temps, erased free!):
topos = [
    ("k5_unrest", 5, None),
    ("k6_star2",  6, {0:set(), 1:{0}, 2:{0,1}, 3:{0,1}, 4:{0,1}, 5:{0,1}}),
    ("k6_3+3",    6, {0:set(), 1:{0}, 2:{0,1}, 3:set(), 4:{3}, 5:{3,4}}),
    ("k6_2+4",    6, {0:set(), 1:{0}, 2:set(), 3:{2}, 4:{2,3}, 5:{2,3}}),
    ("k6_1+5",    6, {0:set(), 1:set(), 2:{1}, 3:{1,2}, 4:{1,2}, 5:{1,2}}),
    # Also "sliding 2-temp" where gate 0 is erased after gate 2! Wait: if gate 2 uses {0,1} and gate 0 is erased,
    # we STILL can't erase gate 0 after gate 2 if gate 1 depends on gate 0 unless gate 1 doesn't depend on gate 0!
    # CHECK THAT!! If gate 1 does NOT depend on gate 0, we can:
    #   C(0) on a, C(1) on b, D(2) using {0,1}, E(0) [free!], C(3) on a using {1}, D(4), D(5) using {1,3}, E(3), E(1)!!
    ("k6_slide",  6, {0:set(), 1:set(), 2:{0,1}, 3:{1}, 4:{1,3}, 5:{1,3}}),
    # And what about storing gate 2 in target t (since t starts at |0>!) — "acc" schedule!
    # In schedule_acc: C(0)->a, C(1)->b (using 0), S(2)->t (using 0,1), E(1), E(0),
    # now t holds g2, and a,b are BOTH FREE!! Wait: g3,g4,g5 can't read t if they write to t unless t is last!
    # Better: S(0)->t (t=g0), C(1)->a (uses 0), C(2)->b (uses 0,1), D(3)->t? NO, t holds g0 so if 3 doesn't read g0 it can CCX into t, wait then g0 is destroyed!
    # So only if g0 is ONLY used by g1,g2 and NOT by g3,g4,g5 — wait, then we can't erase g1,g2 after modifying t!
    # HOWEVER: C(0)->a, C(1)->b (uses 0), C(2)->t (NO: S(2)->t), then D(3)->a? No, keep clean!
    # Also test 2-temp + HMR on 1 gate (6.50 T for q18! Wait: we want 6.00 T first!).
]

def run_test(tname, cols, tgt, pname, k, allowed, budget=150000):
    pats = {}
    for i in range(len(tgt)):
        pats[tuple(int(c[i]) for c in cols)] = (int(tgt[i]),)
    n = len(cols); t0 = time.time()
    keys = list(pats); random.Random(1).shuffle(keys)
    base, coef, rc = encode(pats, n, 1, k, ret_rows=True, allowed=allowed)
    used = set(); prog = None; st = "TIMEOUT"
    with Solver(name="cadical195", bootstrap_with=base) as s:
        for p in keys[:32]: s.append_formula(rc(p, pats[p])); used.add(p)
        rem = budget
        while rem > 0:
            s.conf_budget(rem); r = s.solve_limited()
            if r is None: st = "TIMEOUT"; break
            if not r: st = "UNSAT"; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, n, 1, k)
            bad = [p for p in keys if p not in used and evaluate(cand, n, p) != pats[p]]
            if not bad: st = "SAT"; prog = cand; break
            for p in bad[:10]: s.append_formula(rc(p, pats[p])); used.add(p)
            rem = max(1, budget - s.accum_stats().get("conflicts", 0))
    print(f"{tname:4s} {pname:10s}: {st:7s} ({time.time()-t0:.2f}s, {len(used)} rows)", flush=True)
    if prog:
        print(f"  >>> JACKPOT {tname} {pname}: GATES={prog['gates']} OUT={prog['outputs']}", flush=True)
    return st, prog

for tname, cols, tgt in targets:
    for pname, k, allowed in topos:
        st, _ = run_test(tname, cols, tgt, pname, k, allowed, budget=120000)
        if st == "SAT":
            break
