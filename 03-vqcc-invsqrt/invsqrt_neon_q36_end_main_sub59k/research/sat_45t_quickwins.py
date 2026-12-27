"""Fast CEGAR SAT checks for:
1. w23 4.50 T (cand_compute: g0=P0(x), g1=P1(x,g0), g2=P2(x,g1), g3=P3(x,g1), out free in g0..g3!) -> -0.50 T!
2. q19 4.50 T (same!) -> -0.50 T!
3. w22 (restore_top) 6.00 T (g0=P0(x), g1=P1(x), g2=P2(x,g1), g3..g5 read (g0^g2, g1)) -> -0.50 T!
4. q18 6.50 T (restore_top style: g0=P0(x), g1=P1(x,g0), g2=P2(x, g0^g1), g3..g5 read (g0^g2, g0^g1)) -> -0.50 T!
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

allow_45 = {0: set(), 1: {0}, 2: {1}, 3: {1}}
for nm, cols, tgt in [
    ("w23_4.5T", [B[6],B[5],B[4],B[3],B[2],w[22]], [w[23]]),
    ("q19_4.5T", [B[3],w[21],w[22],w[23],w[24],w[25]], [B[4]]),
]:
    for sd in (1, 2):
        st, _ = sat_run(f"{nm}_s{sd}", cols, tgt, 4, allowed=allow_45, budget=120000, seed=sd)
        if st in ("SAT", "UNSAT"): break

# Also test w22 (restore_top) 6.00 T: g0=P0(x), g1=P1(x), g2=P2(x, g1), g3..g5 read (g0^g2, g1)
def w22_60t(base, coef, n):
    for t in (3, 4, 5):
        for side in "LR":
            eq_var(base, coef[(t, side, n + 0)], coef[(t, side, n + 2)])
allow_w22 = {0: set(), 1: set(), 2: {1}, 3: {0, 1, 2}, 4: {0, 1, 2}, 5: {0, 1, 2}}
sat_run("w22_6.0T_s1", [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], [w[22]], 6,
        allowed=allow_w22, extra_fn=w22_60t, budget=120000, seed=1)

# And q18 6.50 T restore_top style: g0=P0(x), g1=P1(x, g0), g2=P2(x, g0^g1), g3..g5 read (g0^g2, g0^g1)
# Wait: in linear basis u = g0^g2, v = g0^g1, note g0^g1 = (g0,g1) equal; (g0^g2, g0^g1) means:
# if a side uses c_u*(g0^g2) ^ c_v*(g0^g1) = (c_u^c_v)*g0 ^ c_v*g1 ^ c_u*g2 -> i.e. coef(g0) == coef(g1) ^ coef(g2)!
def q18_65t_rt(base, coef, n):
    # g2 reads (g0^g1) as a unit: coef(g0) == coef(g1)
    for side in "LR":
        eq_var(base, coef[(2, side, n + 0)], coef[(2, side, n + 1)])
    # g3,g4,g5 read linear combos of u=g0^g2 and v=g0^g1 -> coef(g0) ^ coef(g1) ^ coef(g2) == 0!
    for t in (3, 4, 5):
        for side in "LR":
            a = coef[(t, side, n + 0)]
            b = coef[(t, side, n + 1)]
            c0 = coef[(t, side, n + 2)]
            # even parity: a ^ b ^ c0 == 0
            base.extend([[-a, -b, -c0], [-a, b, c0], [a, -b, c0], [a, b, -c0]])
allow_q18_rt = {0: set(), 1: {0}, 2: {0, 1}, 3: {0, 1, 2}, 4: {0, 1, 2}, 5: {0, 1, 2}}
sat_run("q18_6.5T_rt_s1", [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], [B[3]], 6,
        allowed=allow_q18_rt, extra_fn=q18_65t_rt, budget=150000, seed=1)
