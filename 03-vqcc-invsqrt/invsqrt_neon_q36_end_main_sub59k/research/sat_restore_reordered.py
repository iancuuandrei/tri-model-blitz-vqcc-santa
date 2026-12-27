# SPDX-License-Identifier: Apache-2.0
"""Fast SAT min-AND check for reordered END.undigits: q19 -> q20 -> q21 -> q18 AND q20 -> q21 -> q19 -> q18!"""
import numpy as np, time, random
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate, blocks_allowed
from prefix import compact, anf

z = np.load(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research\states_cache.npz"))
v = z["v"]; signs = {t: z[f"signs_{t}"] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

# Check exact minimal input subsets for q18 (after q21,q20,q19 restored!) and q19 (before/after q20,q21!)
print("=== 1. Input subset check (can we drop w22 before q18?!) ===", flush=True)
cands = [
    ("q18(q21,q20,q19,q17,w20,w21,w23)", [B[6],B[5],B[4],B[2],w[20],w[21],w[23]], B[3]),
    ("q18(q21,q20,q19,q17,w20,w21,w22,w23)", [B[6],B[5],B[4],B[2],w[20],w[21],w[22],w[23]], B[3]),
    ("q18(q21,q20,q19,q17,w20,w22,w23)", [B[6],B[5],B[4],B[2],w[20],w[22],w[23]], B[3]),
    ("q18(q20,q19,q17,w20..w24)", [B[5],B[4],B[2],w[20],w[21],w[22],w[23],w[24]], B[3]),
    ("q18(q19,q17,w20..w25)", [B[4],B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[3]),
    ("q19(q17,w20..w25)", [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[4]),
    ("q19(q17,w21..w25)", [B[2],w[21],w[22],w[23],w[24],w[25]], B[4]),
    ("q19(q21,q20,q17,w21..w24)", [B[6],B[5],B[2],w[21],w[22],w[23],w[24]], B[4]),
    ("q19(q21,q20,q17,w20..w24)", [B[6],B[5],B[2],w[20],w[21],w[22],w[23],w[24]], B[4]),
    ("q20(q19,w22..w25)", [B[4],w[22],w[23],w[24],w[25]], B[5]),
    ("q20(q17,w21..w25)", [B[2],w[21],w[22],w[23],w[24],w[25]], B[5]),
]
valid = []
for nm, cols, tgt in cands:
    ok = compact(cols, tgt)
    if ok is not None:
        p = anf(cols, tgt, 5)
        deg = max(map(len, p), default=0) if p is not None else ">5"
        print(f"  {nm:40s}: YES keys={ok[2].bit_count():3d} deg={deg}", flush=True)
        valid.append((nm, cols, tgt))
    else:
        print(f"  {nm:40s}: NO", flush=True)

def sat_try(nm, cols, tgt, k, allowed=None, budget=120000):
    pats = {}
    for i in range(len(tgt)):
        pats[tuple(int(c[i]) for c in cols)] = (int(tgt[i]),)
    n = len(cols); t0 = time.time()
    keys = list(pats); random.Random(1).shuffle(keys)
    base, coef, rc = encode(pats, n, 1, k, ret_rows=True, allowed=allowed)
    used = set(); prog = None; st = "TIMEOUT"
    with Solver(name="cadical195", bootstrap_with=base) as s:
        for p in keys[:min(28, len(keys))]: s.append_formula(rc(p, pats[p])); used.add(p)
        rem = budget
        while rem > 0:
            s.conf_budget(rem); r = s.solve_limited()
            if r is None: st = "TIMEOUT"; break
            if not r: st = "UNSAT"; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, n, 1, k)
            bad = [p for p in keys if p not in used and evaluate(cand, n, p) != pats[p]]
            if not bad: st = "SAT"; prog = cand; break
            for p in bad[:8]: s.append_formula(rc(p, pats[p])); used.add(p)
            rem = max(1, budget - s.accum_stats().get("conflicts", 0))
    print(f"  SAT {nm:38s} k={k} (allow={'blk' if allowed else 'any'}): {st:7s} ({time.time()-t0:.2f}s)", flush=True)
    if prog:
        print(f"     GATES={prog['gates']} OUT={prog['outputs']}", flush=True)
    return st, prog

print("\n=== 2. SAT min-AND for best valid targets ===", flush=True)
vmap = {nm: (cols, tgt) for nm, cols, tgt in valid}
# Test q20(q19,w22..25) k=2 (1 temp!)
if "q20(q19,w22..w25)" in vmap:
    sat_try("q20(q19,w22..w25)", *vmap["q20(q19,w22..w25)"], 2)
# Test q18(q21,q20,q19,q17,w20,w21,w23) (NO w22, NO w24 -> 2 CLEAN TEMPS!!)
for nm in ["q18(q21,q20,q19,q17,w20,w21,w23)", "q18(q21,q20,q19,q17,w20,w21,w22,w23)"]:
    if nm in vmap:
        for k in (4, 5):
            st, _ = sat_try(nm, *vmap[nm], k, allowed=blocks_allowed(k), budget=100000)
            if st == "SAT": break
# Test q19(q17,w21..w25) or q19(q17,w20..w25) (2 CLEAN TEMPS!!)
for nm in ["q19(q17,w21..w25)", "q19(q17,w20..w25)", "q19(q21,q20,q17,w21..w24)", "q19(q21,q20,q17,w20..w24)"]:
    if nm in vmap:
        for k in (4, 5):
            st, _ = sat_try(nm, *vmap[nm], k, allowed=blocks_allowed(k), budget=100000)
            if st == "SAT": break
# Test q20(q17,w21..w25) k=4 (2 CLEAN TEMPS!)
if "q20(q17,w21..w25)" in vmap:
    sat_try("q20(q17,w21..w25)", *vmap["q20(q17,w21..w25)"], 4, allowed=blocks_allowed(4), budget=100000)
