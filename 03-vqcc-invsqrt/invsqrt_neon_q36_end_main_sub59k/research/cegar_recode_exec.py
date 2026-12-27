# SPDX-License-Identifier: Apache-2.0
"""CEGAR SAT search for 6-T / 7-T executable recode() with 0.00 T extra restore() cost!
Constraints:
- Inputs: 0:q21, 1:q20, 2:q19, 3:q18, 4:q17, 5:w22
- Outputs: 0:w23 (on z), 1:w24 (on w), 2:w25 (in-place on q21)
- Case A (6.00 T, -2.00 T!):
  g0 -> q18 (reads {q21,q20,q19,q17} only, NO q18, NO w22! -> 0 T CZ repay at end of restore!)
  g1 -> q19 (reads {q21,q20,q18',q17} only, NO q19, NO w22! -> Wait: if g1 reads q18' it's degree 3; require NO q18 either -> deg 2, 0 T CZ repay!)
  g2 -> q20 (reads {q21,q17} only? Too weak! Better: g2 -> z (clean), g3 -> w (clean), wait: then z=g2, w=g3!)
  Wait: think! With g0->q18, g1->q19 (both deg-2, no w22!), we STILL have z and w CLEAN!
  Then:
    g2 -> z (reads anything except q18/q19 separately from q18'/q19'!)
    g3 -> w (reads anything incl z=g2!)
    Now what if z IS w23 (so g3 does NOT go into z, OR g4 goes into z without reading g2?)
    Wait: in a 6-gate circuit with 3 outputs (z=w23, w=w24, q21=w25):
    Suppose:
      g0 -> q18 (deg 2 on {q21,q20,q19,q17} - NO q18, NO w22!) -> 0 T repay!
      g1 -> q19 (deg 2 on {q21,q20,q17} - NO q18, NO q19, NO w22? Too few vars; ALLOW q18 (before g0!) -> compute g1 BEFORE g0? No, if g1 reads q18, then g0 on q18 can't read q19 if g1 already modified q19! So if g1 reads {q21,q20,q18,q17} and g0 reads {q21,q20,q17}, OR g0 reads {q21,q20,q19,q17} and g1 reads {q21,q20,q17} -> BOTH deg 2 on original inputs!)
      WAIT: g1 CAN read q18 (original) if g1 runs FIRST onto q19, THEN g0 runs onto q18 reading {q21,q20,q17} (NOT q19)!
      EVEN BETTER: g0 (onto q18) reads {q21,q20,q19,q17}, g1 (onto q19) reads {q21,q20,q18',q17} -> WAIT: in restore(), if we uncompute g0? No, we only need CZ repay!
      Wait: if g0 -> q18 (no q18, no w22), and g2 -> z, g3 -> z (CCX into z, doesn't read g2!), g4 -> w (w=w24), g5 -> q21 (q21=w25, doesn't read q21)!
      Let's test ALL clean 6-gate and 7-gate executable topologies via fast CEGAR!
"""
import numpy as np, time, random
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate

z = np.load(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research\states_cache.npz"))
v = z["v"]; signs = {t: z[f"signs_{t}"] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

cols = [B[6], B[5], B[4], B[3], B[2], w[22]]  # 0:q21, 1:q20, 2:q19, 3:q18, 4:q17, 5:w22
tgts = [w[23], w[24], w[25]]
pats = {}
for i in range(len(v)):
    pats[tuple(int(c[i]) for c in cols)] = tuple(int(t[i]) for t in tgts)

def run_cegar_custom(name, k, add_clauses_fn, budget=180000, seed=1):
    t0 = time.time()
    base, coef, rc = encode(pats, 6, 3, k, ret_rows=True)
    add_clauses_fn(base, coef)
    keys = list(pats); random.Random(seed).shuffle(keys)
    used = set(); prog = None; st = "TIMEOUT"
    with Solver(name="cadical195", bootstrap_with=base) as s:
        for p in keys[:22]:
            s.append_formula(rc(p, pats[p])); used.add(p)
        rem = budget
        while rem > 0:
            s.conf_budget(rem)
            r = s.solve_limited()
            if r is None: st = "TIMEOUT"; break
            if not r: st = "UNSAT"; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, 6, 3, k)
            bad = [p for p in keys if p not in used and evaluate(cand, 6, p) != pats[p]]
            if not bad: st = "SAT"; prog = cand; break
            for p in bad[:6]:
                s.append_formula(rc(p, pats[p])); used.add(p)
            rem = max(1, budget - s.accum_stats().get("conflicts", 0))
    print(f"{name:46s}: {st:7s} ({time.time()-t0:.2f}s, {len(used)} rows)", flush=True)
    if prog:
        names = ["q21", "q20", "q19", "q18", "q17", "w22"] + [f"g{i}" for i in range(k)]
        for i, g in enumerate(prog["gates"]):
            L = "^".join(names[j] for j in g["left"])
            R = "^".join(names[j] for j in g["right"])
            print(f"    g{i} = ({L}) & ({R})", flush=True)
        for o, nm in enumerate(["w23", "w24", "w25"]):
            out = "^".join("1" if j < 0 else names[j] for j in prog["outputs"][o])
            print(f"    {nm} = {out}", flush=True)
    return st, prog

def eq_var(base, a, b):
    base.extend([[-a, b], [a, -b]])

# Topology 1 (6.00 T!!):
#   g0 -> q_a (in-place, deg-2 on {0..4}\{q_a}, NO w22! -> 0 T CZ repay at end of restore!)
#   g1 -> q_b (in-place, deg-2 on {0..4}\{q_a, q_b}, NO w22! Wait: can read g0? If it doesn't read g0 or q_a, BOTH deg-2!)
#   Actually even stronger: if g0 runs BEFORE g1, g0 can read q_b (original!) and g1 cannot read q_a or g0 -> BOTH are deg-2 on original inputs!
#   Wait: after g0 (onto q_a) and g1 (onto q_b), q_a holds q_a^g0 and q_b holds q_b^g1!
#   Then later gates g2..g5 read q_a'=(q_a^g0) and q_b'=(q_b^g1) as units!
#   And outputs:
#     g2 -> z (clean), g3 -> z (CCX into z, so g3 doesn't read g2!) => z holds w23 = lin ^ g2 ^ g3! (g4, g5 can read w23 = z, so coef(g2)==coef(g3) in g4,g5!)
#     WAIT: simplify first: g2 -> z (w23 = lin ^ g2? No, w23 needs >=4 ANDs, wait: it ALREADY has g0, g1 in q_a', q_b'!!)
#     SO w23 = lin(q_a', q_b', ...) ^ g2 ^ g3 (uses 4 ANDs: g0, g1, g2, g3!!)!
#     Then g4 -> w (w24 = lin(q_a', q_b', w23, ...) ^ g4!!)!
#     Then g5 -> q21 (w25 = q21 ^ lin(q_a', q_b', w23, w24, ...) ^ g5, where g5 does NOT read q21!!)!
#   WAIT A SECOND!! CHECK IF w23, w24, w25 CAN EVEN HAVE g2->z (internal), g3->w (internal), g4->z (ccx into z -> w23!), g5->q21 (ccx into q21 -> w25!)
#   Wait: if g3->w is w24 and g4->z is w23:
#   Let's test BOTH:
#     (A) 1 deg-2 wire (q_a in {q18, q19, q20}) + z, w + q21 (6 gates: g0->q_a, g1->z, g2->w, g3->z(w23), g4->w(w24), g5->q21(w25))!
#         Wait: if g1->z and g3->z, g3 can't read g1 (since z holds g1), and after g3 z holds g1^g3!
#         Even cleaner: g1->q_a (deg-2, NO w22), g0->q_b (deg-2, NO w22) -> 2 deg-2 wires!

for qa, qb, nm in [(3, 2, "q18,q19"), (3, 1, "q18,q20"), (2, 1, "q19,q20")]:
    def topo_2deg2(base, coef, qa=qa, qb=qb):
        # g0 -> qa (reads inputs {0..4}\{qa}, NO w22, NO qa)
        for j in (qa, 5):
            base.append([-coef[(0, "L", j)]]); base.append([-coef[(0, "R", j)]])
        # g1 -> qb (reads inputs {0..4}\{qa, qb}, NO w22, NO qa, NO qb, NO g0)
        for j in (qa, qb, 5, 6):
            base.append([-coef[(1, "L", j)]]); base.append([-coef[(1, "R", j)]])
        # Gates t=2..5 and all outputs read qa'=(qa^g0) and qb'=(qb^g1) as units!
        for t in (2, 3, 4, 5):
            for side in "LR":
                eq_var(base, coef[(t, side, qa)], coef[(t, side, 6 + 0)])
                eq_var(base, coef[(t, side, qb)], coef[(t, side, 6 + 1)])
        for o in range(3):
            eq_var(base, coef[("o", o, 1 + qa)], coef[("o", o, 1 + 6 + 0)])
            eq_var(base, coef[("o", o, 1 + qb)], coef[("o", o, 1 + 6 + 1)])
        # g2 -> z (clean), g3 -> z (CCX into z, does NOT read g2) => z = w23 (coef(o0, g2)=1, coef(o0, g3)=1, no g4, g5!)
        # Actually g4, g5 can read z (= w23) or g2^g3; simplest: g3 doesn't read g2; g4,g5 have coef(g2)==coef(g3) and don't read g2/g3 separately!
        for side in "LR":
            base.append([-coef[(3, side, 6 + 2)]])
        for t in (4, 5):
            for side in "LR":
                eq_var(base, coef[(t, side, 6 + 2)], coef[(t, side, 6 + 3)])
        # Output 0 (w23) = lin ^ g2 ^ g3 (no g4, g5)
        base.append([coef[("o", 0, 1 + 6 + 2)]])
        base.append([coef[("o", 0, 1 + 6 + 3)]])
        base.append([-coef[("o", 0, 1 + 6 + 4)]])
        base.append([-coef[("o", 0, 1 + 6 + 5)]])
        # Output 1 (w24) = lin ^ g4 (on w; no g5; reads z as g2^g3)
        eq_var(base, coef[("o", 1, 1 + 6 + 2)], coef[("o", 1, 1 + 6 + 3)])
        base.append([coef[("o", 1, 1 + 6 + 4)]])
        base.append([-coef[("o", 1, 1 + 6 + 5)]])
        # Output 2 (w25) = in-place on q21: coef(o2, q21)==1, g5 does NOT read q21, reads z as g2^g3!
        base.append([-coef[(5, "L", 0)]]); base.append([-coef[(5, "R", 0)]])
        base.append([coef[("o", 2, 1 + 0)]])
        eq_var(base, coef[("o", 2, 1 + 6 + 2)], coef[("o", 2, 1 + 6 + 3)])
        base.append([coef[("o", 2, 1 + 6 + 5)]])

    st, p = run_cegar_custom(f"6-T 2-deg2 ({nm}, no w22)", 6, topo_2deg2, budget=120000)
    if st == "SAT": break

# Also test allowing w22 in g0 (on q18 -> still 0 T CZ repay if g0 only reads {q17, q19, w20..w25}?
# No, during restore(), q18 is restored while q19, q20, q21 are NOT yet restored!
# WAIT A SECOND!! What if we repay m18 RIGHT AFTER q18, q19, q20, q21 are restored...
# NO! What if we just allow 1-deg2 + 7 gates (7.00 T, -1.00 T vs 8.00 T!) -> let's test 6-T allowing w22 in g0/g1 too just to see if SAT!
def topo_2deg2_w22(base, coef):
    qa, qb = 3, 2
    base.append([-coef[(0, "L", qa)]]); base.append([-coef[(0, "R", qa)]])
    for j in (qa, qb, 6):
        base.append([-coef[(1, "L", j)]]); base.append([-coef[(1, "R", j)]])
    for t in (2, 3, 4, 5):
        for side in "LR":
            eq_var(base, coef[(t, side, qa)], coef[(t, side, 6 + 0)])
            eq_var(base, coef[(t, side, qb)], coef[(t, side, 6 + 1)])
    for o in range(3):
        eq_var(base, coef[("o", o, 1 + qa)], coef[("o", o, 1 + 6 + 0)])
        eq_var(base, coef[("o", o, 1 + qb)], coef[("o", o, 1 + 6 + 1)])
    for side in "LR":
        base.append([-coef[(3, side, 6 + 2)]])
    for t in (4, 5):
        for side in "LR":
            eq_var(base, coef[(t, side, 6 + 2)], coef[(t, side, 6 + 3)])
    base.append([coef[("o", 0, 1 + 6 + 2)]]); base.append([coef[("o", 0, 1 + 6 + 3)]])
    base.append([-coef[("o", 0, 1 + 6 + 4)]]); base.append([-coef[("o", 0, 1 + 6 + 5)]])
    eq_var(base, coef[("o", 1, 1 + 6 + 2)], coef[("o", 1, 1 + 6 + 3)])
    base.append([coef[("o", 1, 1 + 6 + 4)]]); base.append([-coef[("o", 1, 1 + 6 + 5)]])
    base.append([-coef[(5, "L", 0)]]); base.append([-coef[(5, "R", 0)]])
    base.append([coef[("o", 2, 1 + 0)]])
    eq_var(base, coef[("o", 2, 1 + 6 + 2)], coef[("o", 2, 1 + 6 + 3)])
    base.append([coef[("o", 2, 1 + 6 + 5)]])

run_cegar_custom("6-T 2-deg2 (q18,q19, WITH w22)", 6, topo_2deg2_w22, budget=150000)

# Topology 2 (7.00 T, -1.00 T!!): g0 -> q18 (no w22, no q18 -> 0 T CZ repay!), g1..g6 standard!
# Wait: with g0 on q18 (0 T repay!), we compute w23 in 4 T (g0 on q18, g1 on w, g2,g3 into z, and_erase g1 on w!)
# THEN w24b (2 T) + w25 (1 T) = 7.00 T!!
# Wait: we ALREADY tested w23 4-T with g0 on q18 (UNSAT), q20 (UNSAT), q19 (TIMEOUT!) — let's test w23 4-T with g0 on q19 via fast CEGAR (AND allow g1 on w to read q19' OR g0 -> wait: g1 CAN read q19', and g2, g3 can read q19' AND g1!!)!
pats_w23 = {k: (val[0],) for k, val in pats.items()}
for skip_idx, nm in [(2, "q19"), (3, "q18"), (1, "q20")]:
    t0 = time.time()
    base, coef, rc = encode(pats_w23, 6, 1, 4, ret_rows=True)
    # Allow g0 on skip_idx (NO skip_idx, NO w22 -> 0 T CZ repay at end of restore!)
    for j in (skip_idx, 5):
        base.append([-coef[(0, "L", j)]]); base.append([-coef[(0, "R", j)]])
    for t in (1, 2, 3):
        for side in "LR":
            eq_var(base, coef[(t, side, skip_idx)], coef[(t, side, 6 + 0)])
    eq_var(base, coef[("o", 0, 1 + skip_idx)], coef[("o", 0, 1 + 6 + 0)])
    # Gate 3 doesn't read gate 2 (both go into z; gate 1 is on clean w and and_erased after!)
    for side in "LR":
        base.append([-coef[(3, side, 6 + 2)]])
    keys = list(pats_w23); random.Random(1).shuffle(keys); used = set(); prog = None; st = "TIMEOUT"
    with Solver(name="cadical195", bootstrap_with=base) as s:
        for p in keys[:24]: s.append_formula(rc(p, pats_w23[p])); used.add(p)
        rem = 150000
        while rem > 0:
            s.conf_budget(rem); r = s.solve_limited()
            if r is None: st = "TIMEOUT"; break
            if not r: st = "UNSAT"; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, 6, 1, 4)
            bad = [p for p in keys if p not in used and evaluate(cand, 6, p) != pats_w23[p]]
            if not bad: st = "SAT"; prog = cand; break
            for p in bad[:6]: s.append_formula(rc(p, pats_w23[p])); used.add(p)
            rem = max(1, 150000 - s.accum_stats().get("conflicts", 0))
    print(f"w23 4-T CEGAR (g0 on {nm}, no w22): {st} ({time.time()-t0:.2f}s)", flush=True)
    if prog:
        print("   PROG:", prog, flush=True)
