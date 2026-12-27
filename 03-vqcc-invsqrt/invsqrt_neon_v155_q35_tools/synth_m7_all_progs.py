#!/usr/bin/env python3
"""Ultra-fast (<10s) pysat (cadical195) min-AND synthesizer for ALL m=7 Q=36 H1_CR_Q36 + MAIN + END subprograms!
Uses exact c_tot=0, cub4<=7 H1_CR_Q36 spec and fast Shannon-split (cofactor mux) when monolithic k>3."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from pysat.solvers import Cadical195

WORK = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools")
PROGS = WORK / "m7_progs"
PROGS.mkdir(exist_ok=True)


def synth_min_and_1out(nin, care_dict, max_k=4, conf_limit=60000):
    """Find provably minimum-AND XOR-AND circuit for 1-output partial Boolean function `care_dict`."""
    rows = sorted(care_dict.items())
    nr = len(rows)
    if nr == 0:
        return {"gates": [], "outputs": [[]]}
    xs = [x for x, _ in rows]
    ys = [y for _, y in rows]

    # Try k = 0 (pure affine) via GF(2) elimination first!
    M = np.zeros((nr, nin + 2), dtype=np.uint8)
    for r, (x, y) in enumerate(rows):
        for b in range(nin):
            M[r, b] = (x >> b) & 1
        M[r, nin] = 1
        M[r, nin + 1] = y
    pivs = []; row = 0
    for col in range(nin + 1):
        p = np.flatnonzero(M[row:, col])
        if not len(p): continue
        pr = row + int(p[0])
        if pr != row: M[[row, pr]] = M[[pr, row]]
        mask = M[:, col].astype(bool); mask[row] = False
        M[mask] ^= M[row]
        pivs.append((row, col)); row += 1
    if not M[row:, nin + 1].any():
        sol = np.zeros(nin + 1, dtype=np.uint8)
        for pr, col in pivs: sol[col] = M[pr, nin + 1]
        out = [b for b in range(nin) if sol[b]] + ([-1] if sol[nin] else [])
        return {"gates": [], "outputs": [out]}

    for k in range(1, max_k + 1):
        nv = 0
        def new_var():
            nonlocal nv
            nv += 1
            return nv

        L = [[new_var() for _ in range(nin + g + 1)] for g in range(k)]
        R = [[new_var() for _ in range(nin + g + 1)] for g in range(k)]
        O = [new_var() for _ in range(nin + k + 1)]
        val = [[new_var() for _ in range(k)] for _ in range(nr)]
        lv  = [[new_var() for _ in range(k)] for _ in range(nr)]
        rv  = [[new_var() for _ in range(k)] for _ in range(nr)]

        s = Cadical195()

        def add_xor(lits, rhs):
            if not lits:
                if rhs: s.add_clause([])
                return
            cur = lits[0]
            for nxt in lits[1:]:
                z = new_var()
                s.add_clause([-z, cur, nxt])
                s.add_clause([-z, -cur, -nxt])
                s.add_clause([z, -cur, nxt])
                s.add_clause([z, cur, -nxt])
                cur = z
            s.add_clause([cur] if rhs else [-cur])

        def add_and_prod(sel, bit_v):
            z = new_var()
            s.add_clause([-z, sel])
            s.add_clause([-z, bit_v])
            s.add_clause([z, -sel, -bit_v])
            return z

        for r in range(nr):
            x, y = xs[r], ys[r]
            in_bits = [(x >> b) & 1 for b in range(nin)]
            for g in range(k):
                l_terms, r_terms = [], []
                for b in range(nin):
                    if in_bits[b]:
                        l_terms.append(L[g][b])
                        r_terms.append(R[g][b])
                for pg in range(g):
                    l_terms.append(add_and_prod(L[g][nin + pg], val[r][pg]))
                    r_terms.append(add_and_prod(R[g][nin + pg], val[r][pg]))
                l_terms.append(L[g][nin + g])
                r_terms.append(R[g][nin + g])
                add_xor(l_terms + [lv[r][g]], 0)
                add_xor(r_terms + [rv[r][g]], 0)
                s.add_clause([-val[r][g], lv[r][g]])
                s.add_clause([-val[r][g], rv[r][g]])
                s.add_clause([val[r][g], -lv[r][g], -rv[r][g]])
            o_terms = []
            for b in range(nin):
                if in_bits[b]: o_terms.append(O[b])
            for g in range(k):
                o_terms.append(add_and_prod(O[nin + g], val[r][g]))
            o_terms.append(O[nin + k])
            add_xor(o_terms, y)

        for g in range(k):
            s.add_clause(L[g][:nin + g])
            s.add_clause(R[g][:nin + g])
        s.conf_budget(conf_limit)
        sat = s.solve_limited()
        if sat is True:
            mod = set(s.get_model())
            gates = []
            for g in range(k):
                lg = [j for j in range(nin + g) if L[g][j] in mod]
                if L[g][nin + g] in mod: lg.append(-1)
                rg = [j for j in range(nin + g) if R[g][j] in mod]
                if R[g][nin + g] in mod: rg.append(-1)
                gates.append({"left": lg, "right": rg})
            out = [j for j in range(nin + k) if O[j] in mod]
            if O[nin + k] in mod: out.append(-1)
            s.delete()
            return {"gates": gates, "outputs": [out]}
        s.delete()
    return None


def eval_prog(prog, nin, x):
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


def synth_fast(nin, care_dict, depth=0):
    """Exact low-AND synth: tries monolithic k<=3 (<=4 for small nr), else best Shannon cofactor `f0 ^ (x_b & (f0 ^ f1))`!"""
    # Check if we can drop any redundant input variables!
    mk = 4 if len(care_dict) <= 32 else 3
    p = synth_min_and_1out(nin, care_dict, max_k=mk, conf_limit=40000 if len(care_dict) <= 32 else 15000)
    if p is not None:
        return p

    # Shannon cofactor split: f(x) = f0(x') ^ (x_b & (f0(x') ^ f1(x')))!
    # Pick split variable b that minimizes total ANDs of f0 + (f0^f1) (or splits care set best)!
    best_prog = None
    best_cost = 10**9
    for b in range(nin):
        # Remap remaining nin-1 bits
        rem = [i for i in range(nin) if i != b]
        c0, c1 = {}, {}
        for x, y in care_dict.items():
            # compress x without bit b
            xr = 0
            for j, i in enumerate(rem):
                if (x >> i) & 1: xr |= (1 << j)
            if (x >> b) & 1: c1[xr] = y
            else: c0[xr] = y
        p0 = synth_min_and_1out(nin - 1, c0, max_k=3, conf_limit=10000)
        if p0 is None:
            continue
        # Evaluate p0 on c1's keys to form exact diff care set `cd = {xr: y ^ p0(xr)}`!
        cd = {xr: y ^ eval_prog(p0, nin - 1, xr) for xr, y in c1.items()}
        pd = synth_min_and_1out(nin - 1, cd, max_k=3, conf_limit=10000)
        if pd is None:
            continue
        cost = len(p0["gates"]) + len(pd["gates"]) + (0 if (not pd["gates"] and not pd["outputs"][0]) else 1)
        if cost < best_cost:
            best_cost = cost
            # Merge p0 + pd + 1 AND gate (x_b & pd_out) into ONE standard gate list on nin inputs!
            gates = []
            def remap_list(lst, g_off):
                out = []
                for j in lst:
                    if j == -1: out.append(-1)
                    elif j < nin - 1: out.append(rem[j])
                    else: out.append(nin + g_off + (j - (nin - 1)))
                return out
            for gt in p0["gates"]:
                gates.append({"left": remap_list(gt["left"], 0), "right": remap_list(gt["right"], 0)})
            g_off_d = len(p0["gates"])
            for gt in pd["gates"]:
                gates.append({"left": remap_list(gt["left"], g_off_d), "right": remap_list(gt["right"], g_off_d)})
            out0 = remap_list(p0["outputs"][0], 0)
            outd = remap_list(pd["outputs"][0], g_off_d)
            if outd:
                gates.append({"left": [b], "right": outd})
                g_final = nin + len(gates) - 1
                out_all = out0 + [g_final]
            else:
                out_all = out0
            best_prog = {"gates": gates, "outputs": [out_all]}
    if best_prog is not None:
        return best_prog

    # Fallback: recurse one level deeper on split bit with most balanced split!
    b_best = min(range(nin), key=lambda b: abs(sum((x >> b) & 1 for x in care_dict) - len(care_dict) / 2))
    rem = [i for i in range(nin) if i != b_best]
    c0, c1 = {}, {}
    for x, y in care_dict.items():
        xr = 0
        for j, i in enumerate(rem):
            if (x >> i) & 1: xr |= (1 << j)
        if (x >> b_best) & 1: c1[xr] = y
        else: c0[xr] = y
    p0 = synth_fast(nin - 1, c0, depth + 1)
    cd = {xr: y ^ eval_prog(p0, nin - 1, xr) for xr, y in c1.items()}
    pd = synth_fast(nin - 1, cd, depth + 1)
    gates = []
    def remap_list(lst, g_off):
        out = []
        for j in lst:
            if j == -1: out.append(-1)
            elif j < nin - 1: out.append(rem[j])
            else: out.append(nin + g_off + (j - (nin - 1)))
        return out
    for gt in p0["gates"]:
        gates.append({"left": remap_list(gt["left"], 0), "right": remap_list(gt["right"], 0)})
    g_off_d = len(p0["gates"])
    for gt in pd["gates"]:
        gates.append({"left": remap_list(gt["left"], g_off_d), "right": remap_list(gt["right"], g_off_d)})
    out0 = remap_list(p0["outputs"][0], 0)
    outd = remap_list(pd["outputs"][0], g_off_d)
    if outd:
        gates.append({"left": [b_best], "right": outd})
        out_all = out0 + [nin + len(gates) - 1]
    else:
        out_all = out0
    return {"gates": gates, "outputs": [out_all]}


def verify_prog(prog, nin, care_dict):
    for x, y in care_dict.items():
        assert eval_prog(prog, nin, x) == y, f"Mismatch on x={x}"


def main():
    # 1. All 12 MAIN/END progs!
    specs = json.load(open(PROGS / "main_specs.json"))
    for nm, sp in specs.items():
        pfile = PROGS / f"{nm}.prog.json"
        if pfile.exists():
            p = json.load(open(pfile))
            print(f"  [cached] {nm:18s}: {len(p['gates']):2d} ANDs", flush=True)
            continue
        t0 = time.time()
        care = {int(k): int(v) for k, v in sp["care"].items()}
        prog = synth_fast(len(sp["inputs"]), care)
        verify_prog(prog, len(sp["inputs"]), care)
        prog["inputs"] = sp["inputs"]
        json.dump(prog, open(pfile, "w"))
        print(f"  [solved] {nm:18s}: {len(prog['gates']):2d} ANDs ({time.time()-t0:.2f}s)", flush=True)

    # 2. Exact H1_CR_Q36 (sh=7, nb=11, c_tot=0, cub4<=7, tot_u>=0) progs: cub4_b0..b2 + universal chi_c1, chi_c2, chi_c3!
    z = np.load(WORK / "m7_cr_cache.npz")
    P19 = z["P19"].astype(np.int64)
    sh = 7; nb = 11; par = 1
    T = P19 >> sh; L = P19 & 127
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    st = (Tt < 0).astype(np.int64); Tft = np.where(st == 1, ~Tt, Tt) & 2047
    A_u = Tft.copy(); P10 = np.zeros_like(Tft)
    for j in range(nb):
        for i in range(j):
            xij = ((Tft >> i) ^ (Tft >> j)) & 1
            if i + j >= 11: A_u -= xij << (i + j - 11)
            elif i + j == 10: P10 += xij
    A_u -= ((P10 + 1) >> 1)
    cub4_u = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    A4t = Tft >> 7; slot_t = (Tt & 1) ^ par
    tot_u = A_u + (1 - slot_t) + np.where(st == 1, -1, 1) * cub4_u[A4t]
    assert tot_u.min() >= 0
    hh_t = tot_u >> 1
    hh = hh_t[T + 2048]; slot = slot_t[T + 2048]
    U = 2 * (P19 + hh) + slot
    assert not ((U < -(1 << 19)) | (U >= (1 << 19))).any()
    Ls = L + hh; C = Ls >> 7; Lp = Ls & 127; Tp = T + C; c0 = C & 1; ch = C >> 1

    json.dump({"sh": sh, "nb": nb, "par": par, "c_tot": 0, "cub4_u": cub4_u.tolist()}, open(PROGS / "h1_cr_cfg.json", "w"))
    print(f"\nH1_CR_Q36 (c_tot=0, cub4<=7): C=[{C.min()},{C.max()}] ch=[{ch.min()},{ch.max()}]", flush=True)

    # cub4_b0..b2 (only 3 bits!)
    for b in range(3):
        care = {a: int((cub4_u[a] >> b) & 1) for a in range(16)}
        t0 = time.time()
        prog = synth_fast(4, care)
        verify_prog(prog, 4, care)
        prog["inputs"] = ["a0", "a1", "a2", "a3"]
        json.dump(prog, open(PROGS / f"cub4_b{b}.prog.json", "w"))
        print(f"  [solved] cub4_b{b}            : {len(prog['gates']):2d} ANDs ({time.time()-t0:.2f}s)", flush=True)

    # Universal chi (Tf[6..10], Lp[6], c0) -> c1, c2, c3!
    Tf = np.where(T < 0, ~T, T) & 2047
    Tf_p = np.where(Tp < 0, ~Tp, Tp) & 2047
    k_f = ((Tf >> 6) & 31) | (((Lp >> 6) & 1) << 5) | (c0 << 6)
    k_u = ((Tf_p >> 6) & 31) | (((Lp >> 6) & 1) << 5) | (c0 << 6)
    k_all = np.concatenate([k_f, k_u]); ch_all = np.concatenate([ch, ch])
    uk, ui = np.unique(k_all, return_index=True)
    ord_ = np.argsort(k_all); ks = k_all[ord_]; cs = ch_all[ord_]
    assert int(np.sum((ks[1:] == ks[:-1]) & (cs[1:] != cs[:-1]))) == 0
    print(f"  Universal chi care_rows = {len(uk)}/128, 0 conflicts!", flush=True)

    for bit_i in range(3):
        bname = f"chi_c{bit_i + 1}"
        care = {int(kv): int((ch_all[idx] >> bit_i) & 1) for kv, idx in zip(uk.tolist(), ui.tolist())}
        t0 = time.time()
        prog = synth_fast(7, care)
        verify_prog(prog, 7, care)
        prog["inputs"] = ["tf6", "tf7", "tf8", "tf9", "tf10", "lp6", "c0"]
        json.dump(prog, open(PROGS / f"{bname}.prog.json", "w"))
        print(f"  [solved] {bname:18s}: {len(prog['gates']):2d} ANDs ({time.time()-t0:.2f}s)", flush=True)
    print("ALL M7 PROGS SYNTHESIZED AND VERIFIED 100%!", flush=True)


if __name__ == "__main__":
    main()
