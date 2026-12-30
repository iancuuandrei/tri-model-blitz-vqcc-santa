# SPDX-License-Identifier: Apache-2.0
# Local adaptation for this 36-wire generator. See NOTICE.
#!/usr/bin/env python3
"""Adapted V3 circuit-generation utilities. See NOTICE for provenance."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from pysat.solvers import Cadical195

WORK = Path(__file__).resolve().parent
OUT_DIR = WORK / "m7_progs_d2"
OUT_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(WORK))
import imodel


def solve_affine(nin, care_dict):
    rows = sorted(care_dict.items())
    nr = len(rows)
    if nr == 0:
        return {"gates": [], "outputs": [[]], "n0": 0, "n1": 0}
    M = np.zeros((nr, nin + 2), dtype=np.uint8)
    for r, (x, y) in enumerate(rows):
        for b in range(nin): M[r, b] = (x >> b) & 1
        M[r, nin] = 1; M[r, nin + 1] = y
    pivs = []; row = 0
    for col in range(nin + 1):
        p = np.flatnonzero(M[row:, col])
        if not len(p): continue
        pr = row + int(p[0])
        if pr != row: M[[row, pr]] = M[[pr, row]]
        mask = M[:, col].astype(bool); mask[row] = False
        M[mask] ^= M[row]
        pivs.append((row, col)); row += 1
    if M[row:, nin + 1].any():
        return None
    sol = np.zeros(nin + 1, dtype=np.uint8)
    for pr, col in pivs: sol[col] = M[pr, nin + 1]
    out = [b for b in range(nin) if sol[b]] + ([-1] if sol[nin] else [])
    return {"gates": [], "outputs": [out], "n0": 0, "n1": 0}


def synth_d2(nin, care_dict, n0, n1, conf_limit=6000):
    if n0 == 0 and n1 == 0:
        return solve_affine(nin, care_dict)
    rows = sorted(care_dict.items())
    nr = len(rows)
    xs = [x for x, _ in rows]
    ys = [y for _, y in rows]
    nv = 0
    def new_var():
        nonlocal nv
        nv += 1
        return nv

    L0 = [[new_var() for _ in range(nin + 1)] for _ in range(n0)]
    R0 = [[new_var() for _ in range(nin + 1)] for _ in range(n0)]
    L1 = [[new_var() for _ in range(nin + n0 + 1)] for _ in range(n1)]
    R1 = [[new_var() for _ in range(nin + 1)] for _ in range(n1)]
    O = [new_var() for _ in range(nin + n0 + n1 + 1)]

    s = Cadical195()

    def add_xor(lits, rhs):
        if not lits:
            if rhs: s.add_clause([])
            return
        cur = lits[0]
        for nxt in lits[1:]:
            z = new_var()
            s.add_clause([-z, cur, nxt]); s.add_clause([-z, -cur, -nxt])
            s.add_clause([z, -cur, nxt]); s.add_clause([z, cur, -nxt])
            cur = z
        s.add_clause([cur] if rhs else [-cur])

    def add_and(a, b):
        z = new_var()
        s.add_clause([-z, a]); s.add_clause([-z, b]); s.add_clause([z, -a, -b])
        return z

    for r in range(nr):
        x, y = xs[r], ys[r]
        bits = [(x >> b) & 1 for b in range(nin)]
        v0 = []
        for j in range(n0):
            lv, rv, gv = new_var(), new_var(), new_var()
            lt = [L0[j][b] for b in range(nin) if bits[b]] + [L0[j][nin]]
            rt = [R0[j][b] for b in range(nin) if bits[b]] + [R0[j][nin]]
            add_xor(lt + [lv], 0); add_xor(rt + [rv], 0)
            s.add_clause([-gv, lv]); s.add_clause([-gv, rv]); s.add_clause([gv, -lv, -rv])
            v0.append(gv)
        v1 = []
        for m in range(n1):
            lv, rv, hv = new_var(), new_var(), new_var()
            lt = [L1[m][b] for b in range(nin) if bits[b]] + [L1[m][nin + n0]]
            for j in range(n0): lt.append(add_and(L1[m][nin + j], v0[j]))
            rt = [R1[m][b] for b in range(nin) if bits[b]] + [R1[m][nin]]
            add_xor(lt + [lv], 0); add_xor(rt + [rv], 0)
            s.add_clause([-hv, lv]); s.add_clause([-hv, rv]); s.add_clause([hv, -lv, -rv])
            v1.append(hv)
        ot = [O[b] for b in range(nin) if bits[b]] + [O[nin + n0 + n1]]
        for j in range(n0): ot.append(add_and(O[nin + j], v0[j]))
        for m in range(n1): ot.append(add_and(O[nin + n0 + m], v1[m]))
        add_xor(ot, y)

    for j in range(n0):
        s.add_clause(L0[j][:nin]); s.add_clause(R0[j][:nin])
    for m in range(n1):
        s.add_clause(L1[m][nin:nin + n0]); s.add_clause(R1[m][:nin])

    s.conf_budget(conf_limit)
    sat = s.solve_limited()
    if sat is True:
        mod = set(s.get_model())
        gates = []
        for j in range(n0):
            lg = [b for b in range(nin) if L0[j][b] in mod] + ([-1] if L0[j][nin] in mod else [])
            rg = [b for b in range(nin) if R0[j][b] in mod] + ([-1] if R0[j][nin] in mod else [])
            gates.append({"left": lg, "right": rg})
        for m in range(n1):
            lg = [b for b in range(nin + n0) if L1[m][b] in mod] + ([-1] if L1[m][nin + n0] in mod else [])
            rg = [b for b in range(nin) if R1[m][b] in mod] + ([-1] if R1[m][nin] in mod else [])
            gates.append({"left": lg, "right": rg})
        og = [b for b in range(nin + n0 + n1) if O[b] in mod] + ([-1] if O[nin + n0 + n1] in mod else [])
        s.delete()
        return {"gates": gates, "outputs": [og], "n0": n0, "n1": n1}
    s.delete()
    return None


def eval_prog_1(prog, nin, x):
    vs = [(x >> b) & 1 for b in range(nin)]
    for gt in prog["gates"]:
        lv = 0
        for j in gt["left"]: lv ^= (1 if j == -1 else vs[j])
        rv = 0
        for j in gt["right"]: rv ^= (1 if j == -1 else vs[j])
        vs.append(lv & rv)
    ov = 0
    for j in prog["outputs"][0]: ov ^= (1 if j == -1 else vs[j])
    return ov


def ccx_cost_b0(prog, nin):
    gates = prog["gates"]; n0 = prog["n0"]; out = prog["outputs"][0]
    cost = 0
    for x in out:
        if x < nin: continue
        gi = x - nin
        if gi < n0:
            cost += 1
        else:
            s = sum(1 for y in gates[gi]["left"] if y >= nin)
            cost += 2 * s + 2
    return cost


def hmr_cost(prog, nin):
    gates = prog["gates"]; n0 = prog["n0"]; out = prog["outputs"][0]
    cost = 0.0
    for x in out:
        if x < nin: continue
        gi = x - nin
        if gi >= n0:
            s = sum(1 for y in gates[gi]["left"] if y >= nin)
            cost += 0.5 * s
    return cost


def synth_depth0_min(nin, care_dict, max_k=3):
    for k in range(max_k + 1):
        pr = synth_d2(nin, care_dict, k, 0, conf_limit=5000)
        if pr is not None:
            return pr
    return None


def find_best_d2_fast(nm, nin, care_dict):
    best = None
    best_sc = (1e9, 1e9)
    def consider(pr):
        nonlocal best, best_sc
        if pr is None: return
        # Verify on care_dict!
        for x, y in care_dict.items():
            assert eval_prog_1(pr, nin, x) == y
        sc = (ccx_cost_b0(pr, nin), hmr_cost(pr, nin))
        if sc < best_sc:
            best_sc = sc; best = pr

    # 1. Pure depth-0 (k <= 3):
    p0 = synth_depth0_min(nin, care_dict, max_k=3)
    consider(p0)
    if best_sc[0] <= 3:
        return best, best_sc

    # 2. Small monolithic depth-2:
    for n0, n1 in [(1, 1), (2, 1), (3, 1), (2, 2)]:
        if 4 * n1 >= best_sc[0]: continue
        consider(synth_d2(nin, care_dict, n0, n1, conf_limit=6000))
        if best_sc[0] <= 5:
            return best, best_sc

    # 3. 1-variable Shannon split of depth-0: f = f0(x') ^ (x_b & d(x')) (or f1 ^ (~x_b & d))!
    for b in range(nin):
        rem = [i for i in range(nin) if i != b]
        c0, c1 = {}, {}
        for x, y in care_dict.items():
            xr = 0
            for j, i in enumerate(rem):
                if (x >> i) & 1: xr |= (1 << j)
            if (x >> b) & 1: c1[xr] = y
            else: c0[xr] = y
        for flip_b, base_c, other_c in [(False, c0, c1), (True, c1, c0)]:
            pb = synth_depth0_min(nin - 1, base_c, max_k=3)
            if pb is None: continue
            cd = {xr: y ^ eval_prog_1(pb, nin - 1, xr) for xr, y in other_c.items()}
            pd = synth_depth0_min(nin - 1, cd, max_k=3)
            if pd is None: continue
            # Assemble depth<=2 circuit on nin inputs!
            # All depth-0 gates from pb (0..kb-1) AND pd (kb..kb+kd-1)!
            kb = len(pb["gates"]); kd = len(pd["gates"])
            def rm(lst, g_off):
                out = []
                for j in lst:
                    if j == -1: out.append(-1)
                    elif j < nin - 1: out.append(rem[j])
                    else: out.append(nin + g_off + (j - (nin - 1)))
                return out
            gates = []
            for gt in pb["gates"]:
                gates.append({"left": rm(gt["left"], 0), "right": rm(gt["right"], 0)})
            for gt in pd["gates"]:
                gates.append({"left": rm(gt["left"], kb), "right": rm(gt["right"], kb)})
            d_out = rm(pd["outputs"][0], kb)
            b_lit = [b, -1] if flip_b else [b]
            out_l = rm(pb["outputs"][0], 0)
            n0_tot = kb + kd
            n1_tot = 0
            if d_out:
                if kd == 0:
                    # d is pure affine -> (d_out & b_lit) is a depth-0 gate!
                    gates.append({"left": d_out, "right": b_lit})
                    out_l.append(nin + n0_tot)
                    n0_tot += 1
                else:
                    # d has kd depth-0 gates -> 1 depth-1 gate (d_out & b_lit)!
                    gates.append({"left": d_out, "right": b_lit})
                    out_l.append(nin + n0_tot)
                    n1_tot = 1
            pr = {"gates": gates, "outputs": [out_l], "n0": n0_tot, "n1": n1_tot}
            consider(pr)
    return best, best_sc


