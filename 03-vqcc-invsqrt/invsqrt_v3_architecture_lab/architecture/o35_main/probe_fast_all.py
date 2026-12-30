# SPDX-License-Identifier: Apache-2.0
"""Fast (<25s) exact quantitative audit of:
  1. Full MAIN + o35_end KMX under clifford.reduce_circuit + HEAD pay2 stats
  2. Design B exact init_B (M(v) = (1+v4+2*v5)*d mod 128) & rot16_B degree/MC
  3. Design D exact 2-hidden-AND linear solve over 2^17 choices of h_cut(u)
  4. Symmetry-broken SAT for fwd w23 (4->3T) and rev rot15 (4->3T)
  5. Check exact m=6 vs m=7 care-set sizes for ALL HEAD + END functions
"""
import json
import sys
import time
import random
from pathlib import Path
import numpy as np
from pysat.solvers import Solver

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "council58"
END_DIR = HERE.parent / "o35_end"
sys.path.insert(0, str(END_DIR))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))
sys.path.insert(0, str(HERE))

import short_end
import o35_end
import clifford
from centre_odd import core
from fast_synth import load_cache, care_bitvecs, min_quad_rank, eval_aff, gf2_solve_all
from mc_sat import CNFBuilder, extract_care_table
from prefix import anf


def sec1_clifford_and_pay2():
    print("=== 1. FULL MAIN + o35_end KMX (500.50 T) Clifford + pay2 audit ===", flush=True)
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    c, doc = o35_end.make(cfg, high_t=False)
    kmx = core.K.kmx_text(c, list(range(21)) + list(range(23, 32)))
    lines = kmx.splitlines()
    _, info = clifford.reduce_circuit(lines)
    print(f"  o35_end(high_t=False): arith={doc['arithmetic']:.2f}, peak={doc['peak']}")
    print(f"  clifford.reduce_circuit: products_saved={info['products_saved']}, signs_cancelled={info['signs_cancelled']}, matches={info['rank_reductions']}")
    # Also check affine_erase? Let's check if council58/engine has affine_erase or similar!
    eng_files = sorted(p.name for p in (ROOT / "engine").glob("*.py"))
    print(f"  engine modules: {[f for f in eng_files if 'aff' in f or 'clif' in f or 'proof' in f or 'opt' in f]}")


def sec2_design_b_exact():
    print("\n=== 2. Design B exact init_B & rot16_B audit ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1
    d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    v64 = np.arange(64, dtype=np.int64)
    v64b = [(v64 >> i) & 1 for i in range(6)]

    # M(v) = (1 + v4 + 2*v5) * (1 + 2*v) mod 128 -> R17_B = (U[17..20] - 8*d) + M(v) mod 128!
    M_arr = ((1 + (v64 >> 4)) * (1 + 2 * v64)) & 127
    print("  M(v) = (1 + v4 + 2*v5)*(1 + 2*v) mod 128 bit-by-bit ANF:")
    for b in range(7):
        y = (M_arr >> b) & 1
        for dm in range(1, 7):
            ts = anf(v64b, y, dmax=dm)
            if ts is not None:
                print(f"    M[{b}]: deg={dm}, terms={len(ts)}, anf={ts if len(ts)<=8 else '...'}")
                break

    # Also check exact ANF of R17_B[17..23] directly as a function of (U[17..20], v[0..5])?
    # Better: check rot16_B degree and care set for h_B = 28 - 4*v4 - 8*v5 and 29 - 4*v4 - 8*v5 and (28,24,20,20)!
    for label, hb in [
        ("28 - 4v4 - 8v5", 28 - 4 * vbits[4] - 8 * vbits[5]),
        ("29 - 4v4 - 8v5", 29 - 4 * vbits[4] - 8 * vbits[5]),
        ("28,24,20,20", 28 - 4 * vbits[4] - 8 * vbits[5] + 4 * (vbits[4] & vbits[5])),
    ]:
        R17b = 8192 + Xs - 2 * hb * d
        s16b = (R17b < 0).astype(np.int64)
        R16b = R17b - (1 - 2 * s16b) * 4 * d
        s15b = (R16b < 0).astype(np.int64)
        for nm, ins, y in [
            ("f16(v2..5,z17)", vbits[2:] + [(R17b >> 9) & 1], s16b),
            ("rot16(v1..5,R17[8])", vbits[1:] + [(R17b >> 8) & 1], s16b),
            ("rot16(v2..5,R17[8])", vbits[2:] + [(R17b >> 8) & 1], s16b),
            ("rot15(v1..5,R16[8])", vbits[1:] + [(R16b >> 8) & 1], s15b ^ s16b),
        ]:
            cv = care_bitvecs(ins, y)
            if cv is None:
                print(f"  [{label:14s}] {nm:20s}: CONFLICTS")
            else:
                deg = next((dm for dm in range(1, 8) if anf(ins, y, dmax=dm) is not None), -1)
                print(f"  [{label:14s}] {nm:20s}: M={cv[0]:2d}, deg={deg}")

    # Check if R17_B = (U[17..20] - 8*d) + M(v) can compute M[1..6] with <= 4 hidden ANDs!
    # Wait: M(v) = (1 + 2*v) + (v4 + 2*v5)*(1 + 2*v) mod 128!
    # Check exact quadratic rank of each M[b] in (v0..5)!
    ones6 = (1 << 64) - 1
    xs6 = [sum(((int(v64[i]) >> b) & 1) << i for i in range(64)) for b in range(6)]
    print("  M[b] min_quad_rank in v[0..5] directly (no hidden ANDs):")
    for b in range(7):
        yt = sum(((int(M_arr[i]) >> b) & 1) << i for i in range(64))
        r = min_quad_rank(ones6, xs6, yt, max_null_enum=0)
        print(f"    M[{b}]: {'NON-QUAD' if r is None else f'QUAD rk={r[0]}'}")


def sec3_design_d_2hidden():
    print("\n=== 3. Design D: 2-hidden-AND linear solve over 2^17 choices of h_cut(u) ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    h_sets = [sorted(set(h[v == vv].tolist())) for vv in range(64)]
    h_lo = np.array([hs[1] if len(hs) == 2 else hs[0] for hs in h_sets], dtype=np.int64)
    h_hi = np.array([hs[1] if len(hs) == 2 else hs[0] + 1 for hs in h_sets], dtype=np.int64)
    u32 = np.arange(32, dtype=np.int64)
    h_u_lo = np.array([max(h_lo[2 * u : 2 * u + 2]) for u in range(32)], dtype=np.int64)
    h_u_hi = np.array([min(h_hi[2 * u : 2 * u + 2]) for u in range(32)], dtype=np.int64)
    free_idx = np.flatnonzero(h_u_lo < h_u_hi)
    n_free = len(free_idx)
    d_even = 129 + 4 * u32
    ce_lo = (4096 - h_u_lo * d_even) & 511
    ce_hi = (4096 - h_u_hi * d_even) & 511
    ones5 = (1 << 32) - 1
    xs5 = [sum(((int(u32[i]) >> b) & 1) << i for i in range(32)) for b in range(5)]

    def quad_ech(ws):
        cols = [ones5] + ws + [ws[i] & ws[j] for i in range(len(ws)) for j in range(i + 1, len(ws))]
        b = {}
        for w in cols:
            while w:
                p = w.bit_length() - 1
                if p not in b: b[p] = w; break
                w ^= b[p]
        return b

    rng = random.Random(77)
    max_dim = 0; solved6 = 0; solved9 = 0; best9 = None
    for trial in range(1000):
        ma0 = rng.randrange(2, 64); mb0 = rng.randrange(2, 64)
        if (ma0 & ~1) == (mb0 & ~1): continue
        g0 = eval_aff(ones5, xs5, ma0) & eval_aff(ones5, xs5, mb0)
        if not g0 or g0 == ones5: continue
        ws1 = xs5 + [g0]
        ma1 = rng.randrange(2, 128); mb1 = rng.randrange(2, 128)
        if (ma1 & ~1) == (mb1 & ~1): continue
        g1 = eval_aff(ones5, ws1, ma1) & eval_aff(ones5, ws1, mb1)
        if not g1 or g1 == ones5: continue
        ws2 = ws1 + [g1]
        ech = quad_ech(ws2)
        dim = len(ech)
        if dim > max_dim: max_dim = dim
        if dim < 27: continue
        pivs = set(ech.keys())
        miss = [p for p in range(32) if p not in pivs]
        c_dim = len(miss)
        ech_sorted = sorted(ech.items(), reverse=True)
        def red(w):
            for p, bv in ech_sorted:
                if (w >> p) & 1: w ^= bv
            return w
        for nbits in (6, 9):
            cols = [0] * n_free; rhs = 0
            for b in range(nbits):
                v_lo = sum(((int(ce_lo[u]) >> b) & 1) << u for u in range(32))
                r_lo = red(v_lo)
                for mi, mp in enumerate(miss):
                    if (r_lo >> mp) & 1: rhs |= 1 << (b * c_dim + mi)
                for fi, ui in enumerate(free_idx):
                    if ((int(ce_lo[ui]) ^ int(ce_hi[ui])) >> b) & 1:
                        r_u = red(1 << int(ui))
                        for mi, mp in enumerate(miss):
                            if (r_u >> mp) & 1: cols[fi] |= 1 << (b * c_dim + mi)
            sol, _ = gf2_solve_all(cols, rhs)
            if sol is not None:
                if nbits == 6: solved6 += 1
                else:
                    solved9 += 1
                    hu = h_u_lo.copy()
                    for fi, ui in enumerate(free_idx):
                        if (sol >> fi) & 1: hu[ui] += 1
                    ce = (4096 - hu * d_even) & 511
                    rks = [min_quad_rank(ones5, ws2, sum(((int(ce[u]) >> b) & 1) << u for u in range(32)), max_null_enum=6)[0] for b in range(9)]
                    if best9 is None or sum(rks) < sum(best9[0]):
                        best9 = (rks, sum(rks), dim)
    print(f"  1000 trials (5b u, 2 hidden): max_dim={max_dim}/32, solved6={solved6}, solved9={solved9}, best9={best9}", flush=True)


def sec4_symbreak_sat():
    print("\n=== 4. Symmetry-broken SAT for fwd w23 (4->3T) and rev rot15 (4->3T) ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1; d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)

    def solve_3and_sym(name, ins, y, conf_limit=150000):
        X, yc = extract_care_table(ins, y)
        M, n = X.shape
        cnf = CNFBuilder()
        L, R, Lc, Rc = [], [], [], []
        for g in range(3):
            dim = n + g
            L.append([cnf.var() for _ in range(dim)])
            R.append([cnf.var() for _ in range(dim)])
            Lc.append(cnf.var()); Rc.append(cnf.var())
        O_lin = [cnf.var() for _ in range(n + 2)]
        O_const = cnf.var()
        for g in range(3):
            cnf.add(*L[g]); cnf.add(*R[g])
        cnf.add(L[2][n + 1]); cnf.add(-R[2][n + 1])
        cnf.add(-R[1][n])
        # Break L[0] < R[0]
        eq_prev = None
        for i in range(n):
            if eq_prev is None:
                cnf.add(-L[0][i], R[0][i])
                eq_prev = cnf.eq_xor2(L[0][i], R[0][i])
            else:
                cnf.add(eq_prev, -L[0][i], R[0][i])
                d_i = cnf.eq_xor2(L[0][i], R[0][i])
                nv = cnf.var()
                cnf.add(-eq_prev, nv); cnf.add(-d_i, nv); cnf.add(eq_prev, d_i, -nv)
                eq_prev = nv
        for p in range(M):
            xp = X[p]; a_vals = []
            for g in range(3):
                lt = [Lc[g]] + [L[g][i] for i in range(n) if xp[i]]
                rt = [Rc[g]] + [R[g][i] for i in range(n) if xp[i]]
                for j in range(g):
                    lt.append(cnf.eq_and(L[g][n + j], a_vals[j]))
                    rt.append(cnf.eq_and(R[g][n + j], a_vals[j]))
                a_vals.append(cnf.eq_and(cnf.eq_xor_list(lt), cnf.eq_xor_list(rt)))
            ot = [O_const, a_vals[2]] + [O_lin[i] for i in range(n) if xp[i]]
            ot.append(cnf.eq_and(O_lin[n], a_vals[0]))
            ot.append(cnf.eq_and(O_lin[n + 1], a_vals[1]))
            ov = cnf.eq_xor_list(ot)
            cnf.add(ov if yc[p] else -ov)
        t0 = time.time()
        with Solver(name="cadical195", bootstrap_with=cnf.clauses) as s:
            s.conf_budget(conf_limit)
            res = s.solve_limited()
            dt = time.time() - t0
            if res is True:
                model = set(v for v in s.get_model() if v > 0)
                dec = lambda vl, cv: ([i for i, v in enumerate(vl) if v in model], 1 if cv in model else 0)
                sol = dict(gates=[(dec(L[g], Lc[g]), dec(R[g], Rc[g])) for g in range(3)], out=dec(O_lin, O_const))
                print(f"  {name:26s}: SAT!! ({dt:.2f}s) -> {sol}", flush=True)
            elif res is False:
                print(f"  {name:26s}: PROVED UNSAT!! ({dt:.2f}s)", flush=True)
            else:
                print(f"  {name:26s}: BUDGET ({dt:.2f}s)", flush=True)

    solve_3and_sym("fwd w23 (old 4T -> 3T)", vbits[1:] + [s14], s15, conf_limit=150000)
    solve_3and_sym("rev rot15 (old 4T -> 3T)", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16, conf_limit=150000)


if __name__ == "__main__":
    sec1_clifford_and_pay2()
    sec2_design_b_exact()
    sec3_design_d_2hidden()
    sec4_symbreak_sat()
