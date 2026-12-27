# SPDX-License-Identifier: Apache-2.0
"""Fast CEGAR SAT check for:
1. w23 depth-2 star-1 (4.00 T vs 5.00 T -> -1.00 T!)
2. q19 depth-2 star-1 (4.00 T vs 5.00 T -> -1.00 T!)
3. Joint (w23, w24) shared g0 on w (6.00 T vs 7.00 T -> -1.00 T!)
4. q18 6.50 T (c=0: m2 doesn't read m0, m3..5 read (m0^m2) as unit -> -0.50 T!)
"""
import numpy as np, time, random
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate

z = np.load(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research\states_cache.npz"))
v = z["v"]; signs = {t: z[f"signs_{t}"] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def eq_var(base, a, b):
    base.extend([[-a, b], [a, -b]])

def sat_run(name, cols, tgts, k, allowed=None, extra_fn=None, budget=150000, seed=1):
    pats = {}
    for i in range(len(v)):
        pats[tuple(int(c[i]) for c in cols)] = tuple(int(t[i]) for t in tgts)
    n, m = len(cols), len(tgts)
    t0 = time.time()
    base, coef, rc = encode(pats, n, m, k, ret_rows=True, allowed=allowed)
    if extra_fn: extra_fn(base, coef, n)
    keys = list(pats); random.Random(seed).shuffle(keys)
    used = set(); prog = None; st = "TIMEOUT"
    with Solver(name="cadical195", bootstrap_with=base) as s:
        for p in keys[:min(28, len(keys))]: s.append_formula(rc(p, pats[p])); used.add(p)
        rem = budget
        while rem > 0:
            s.conf_budget(rem); r = s.solve_limited()
            if r is None: st = "TIMEOUT"; break
            if not r: st = "UNSAT"; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, n, m, k)
            bad = [p for p in keys if p not in used and evaluate(cand, n, p) != pats[p]]
            if not bad: st = "SAT"; prog = cand; break
            for p in bad[:8]: s.append_formula(rc(p, pats[p])); used.add(p)
            rem = max(1, budget - s.accum_stats().get("conflicts", 0))
    print(f"{name:36s}: {st:7s} ({time.time()-t0:.2f}s, {len(used)} rows)", flush=True)
    if prog:
        print(f"  >>> JACKPOT {name}: GATES={prog['gates']} OUT={prog['outputs']}", flush=True)
    return st, prog

star1_4 = {0: set(), 1: {0}, 2: {0}, 3: {0}}
# 1. w23 star-1 (4.00 T!)
sat_run("w23_star1_4T", [B[6],B[5],B[4],B[3],B[2],w[22]], [w[23]], 4, allowed=star1_4)
# 2. q19 star-1 (4.00 T!)
sat_run("q19_star1_4T", [B[3],w[21],w[22],w[23],w[24],w[25]], [w[23]*0 + B[4]], 4, allowed=star1_4)
# 3. w23 5-gate star-1 + shared g0 in w24 (total 6.00 T for w23+w24!!):
#    w = g0 (1T), z = w23 = lin ^ g1(g0) ^ g2(g0) ^ g3(g0) ^ g4(g0) (4T -> NO! 1+4+1 = 6T!!),
#    HMR(q18), then w24 = lin(no q18!) ^ g0 ^ g5(no q18, no g0, reads z=w23!) (1T!) -> TOTAL = 6.00 T!!
#    Wait: g5 can read z=w23 (coef(g1)==coef(g2)==coef(g3)==coef(g4)) and cannot read q18 (idx 3) or g0 (idx 6)!
def shared_w23_w24_6t(base, coef, n):
    # g0 -> w; g1..g4 -> z (only read g0, not each other!); g5 -> w (doesn't read q18=3 or g0=6; reads g1..g4 equally as z!)
    # Output 0 (w23): uses g1..g4 (no g5)
    base.append([-coef[("o", 0, 1 + n + 5)]])
    # Output 1 (w24): uses g0 and g5 (reads g1..g4 equally as z, NO q18=3!)
    base.append([-coef[("o", 1, 1 + 3)]])
    base.append([coef[("o", 1, 1 + n + 0)]])
    base.append([coef[("o", 1, 1 + n + 5)]])
    # g5 doesn't read q18=3 or g0=6:
    for side in "LR":
        base.append([-coef[(5, side, 3)]])
        base.append([-coef[(5, side, n + 0)]])
        # g5 reads z = w23 (linear combination of inputs + g1..g4): simplify -> g5 doesn't read g1..g4? No, g5 CAN read g1^g2^g3^g4!
        for j in (2, 3, 4):
            eq_var(base, coef[(5, side, n + 1)], coef[(5, side, n + j)])
    for j in (2, 3, 4):
        eq_var(base, coef[("o", 1, 1 + n + 1)], coef[("o", 1, 1 + n + j)])
    # Also force w23 to contain g1,g2,g3,g4 so z carries g1^g2^g3^g4!
    for j in (1, 2, 3, 4):
        base.append([coef[("o", 0, 1 + n + j)]])

allow_6 = {0:set(), 1:{0}, 2:{0}, 3:{0}, 4:{0}, 5:{1,2,3,4}}
sat_run("shared_w23_w24_6T", [B[6],B[5],B[4],B[3],B[2],w[22]], [w[23], w[24]], 6, allowed=allow_6, extra_fn=shared_w23_w24_6t)

# 4. q18 6.50 T (c=0: a=m0, b=m1(m0), a^=m2(b) [m2 does NOT read m0!], m3..m5 read (a=m0^m2, b=m1)!)
def q18_65t_c0(base, coef, n):
    # Gate 2 does NOT read gate 0!
    for side in "LR":
        base.append([-coef[(2, side, n + 0)]])
    # Gates 3,4,5 read (m0^m2) as a unit: coef(n+0) == coef(n+2)!
    for t in (3, 4, 5):
        for side in "LR":
            eq_var(base, coef[(t, side, n + 0)], coef[(t, side, n + 2)])

allow_q18 = {0:set(), 1:{0}, 2:{1}, 3:{0,1,2}, 4:{0,1,2}, 5:{0,1,2}}
for sd in (1, 2, 3):
    st, _ = sat_run(f"q18_6.5T_c0_s{sd}", [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], [B[3]], 6,
                    allowed=allow_q18, extra_fn=q18_65t_c0, budget=180000, seed=sd)
    if st == "SAT": break
