# SPDX-License-Identifier: Apache-2.0
"""1. Compare exact m=6 vs m=7 care sets for ALL HEAD and END functions.
2. Test perturbation + symmetry-broken SAT on non-tight functions:
   - HEAD: fwd w23 (4->3), rev rot15 (4->3), rev rot14 (5->4), rev w22 (6->5 / 5.5)
   - END:  q18 (6.5->5.5/6.0), q19 (4->3)
3. Check FULL MAIN + o35_end KMX under clifford.reduce_circuit and affine_erase.
4. Measure exact Design D 2-hidden-AND / 3-hidden-AND feasibility for C_even(u) & C(v).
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
import formulae
import reduced
from centre_odd import core
from fast_synth import load_cache, care_bitvecs, min_quad_rank, eval_aff, gf2_solve_all
from mc_sat import CNFBuilder, extract_care_table


def check_existing_hidden_perturbation():
    print("=== 1. Check EXISTING formulae.w22 / SPEC[13] (rot14) / SPEC[14] (rot15) / formulae.w23 on m=6 ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1
    d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d
    s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d
    s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d
    s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d
    s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d
    s13 = (R14 < 0).astype(np.int64)

    # 1a. Check SPEC[13] (rot14, 5T) hidden ANDs on m=6: ins = v[1..5] + [R15[8]] (note order in short_end: v[7-6:] = v[1:] + [r22]!)
    # Wait: check exact input order in short_end.py:
    #   rotate(c, v[7-g[1]:] + [r[22]], pivot, g)
    #   SPEC[13] = [13, 6, 13, 22, 26, 78, 55, 73, 2, 467, 316, 8, 208, 196]
    for label, g, ins, y in [
        ("rot14 (SPEC[13], old 5T)", reduced.SPEC[13], vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15),
        ("rot15 (SPEC[14], old 4T)", reduced.SPEC[14], vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16),
        ("rot16 (SPEC[15], old 4T)", reduced.SPEC[15], vbits[1:] + [(R17 >> 8) & 1], s16 ^ s17),
        ("rot17 (SPEC[16], old 4T)", reduced.SPEC[16], vbits[2:] + [(R18 >> 8) & 1], s17),
    ]:
        cv = care_bitvecs(ins, y)
        M, ones, xs, yt = cv
        # Evaluate SPEC's 3 hidden ANDs!
        _, n, *z = g
        ws = list(xs)
        def ev_mask(ws_cur, wmask):
            val = 0
            for j, w in enumerate(ws_cur):
                if (wmask >> j) & 1: val ^= w
            return val
        for i in range(3):
            a = ev_mask(ws, z[2 * i])
            b = ev_mask(ws, z[2 * i + 1])
            ws.append(a & b)
        # Check exact min_quad_rank using ALL 3 hidden ANDs, AND dropping each hidden AND!
        r3 = min_quad_rank(ones, ws, yt, max_null_enum=12)
        print(f"  {label:28s}: with SPEC's 3 hidden ANDs -> rk={r3[0] if r3 else None} (tot={3+r3[0] if r3 else None})", flush=True)
        for drop in range(3):
            wsub = xs + [ws[n + j] for j in range(3) if j != drop]
            r2 = min_quad_rank(ones, wsub, yt, max_null_enum=12)
            if r2 is not None:
                print(f"    DROPPING hidden {drop} WORKS!! rk={r2[0]}, tot={2+r2[0]}!!", flush=True)
        # Also for rot14: try replacing hidden 2 (keeping hidden 0, 1) with ANY g3 to get rk=1 (tot=4T)!
        if "rot14" in label:
            ws2 = ws[: n + 2]
            rng = random.Random(101)
            found_4 = None
            for trial in range(4000):
                ma = rng.randrange(2, 1 << (len(ws2) + 1))
                mb = rng.randrange(2, 1 << (len(ws2) + 1))
                if (ma & ~1) == (mb & ~1): continue
                g3 = eval_aff(ones, ws2, ma) & eval_aff(ones, ws2, mb)
                if not g3 or g3 == ones: continue
                r_try = min_quad_rank(ones, ws2 + [g3], yt, max_null_enum=8)
                if r_try is not None and r_try[0] <= 1:
                    found_4 = (ma, mb, r_try[0], r_try[1])
                    break
            print(f"    rot14 replace g3 (4000 trials) -> 4T hit? {found_4 is not None}", flush=True)

    # 1b. Check formulae.w22 (old 6T) on m=6: ins = v[::-1] + [~s13] (note short_end flips r[22] before via(w22)!)
    ins22 = vbits[::-1] + [1 - s13]
    cv22 = care_bitvecs(ins22, 1 - s14)  # w22 = ~s14
    M, ones, xs, yt = cv22
    prog22 = formulae.w22
    ws = list(xs)
    def ev_gate(ws_cur, lst):
        val = 0
        for idx in lst:
            val ^= ones if idx == -1 else ws_cur[idx]
        return val
    for g in prog22["gates"][:3]:
        ws.append(ev_gate(ws, g["left"]) & ev_gate(ws, g["right"]))
    r22 = min_quad_rank(ones, ws, yt, max_null_enum=12)
    print(f"  w22 (formulae.w22, old 6T)  : with 3 internal ANDs -> rk={r22[0] if r22 else None} (tot={3+r22[0] if r22 else None})", flush=True)
    # Try adding 1 more internal AND (4 internal + rk=1 => 5.5T via HMR+CANDC overwrite shear on 3 clean wires!)
    # Check if overwriting m0 with m0 ^ m3(x, m1, m2) gives rk=1!
    rng = random.Random(202)
    # Wait: first check if ANY 4th AND g3 (even using all of ws) gives rk <= 1!
    hits_rk1 = 0
    for _ in range(3000):
        ma = rng.randrange(2, 1 << (len(ws) + 1))
        mb = rng.randrange(2, 1 << (len(ws) + 1))
        if (ma & ~1) == (mb & ~1): continue
        g3 = eval_aff(ones, ws, ma) & eval_aff(ones, ws, mb)
        if not g3 or g3 == ones: continue
        r_try = min_quad_rank(ones, ws + [g3], yt, max_null_enum=6)
        if r_try is not None and r_try[0] <= 1:
            hits_rk1 += 1
            print(f"    w22 4th-AND rk=1 HIT!! ma={ma}, mb={mb}", flush=True)
            break
    print(f"    w22 4th-AND rk=1 hits in 3000 trials: {hits_rk1}", flush=True)

    # 1c. Check formulae.w23 (old 4T) on m=6: ins = v[::-1][:5] + [~s14]
    ins23 = vbits[1:][::-1] + [1 - s14]
    cv23 = care_bitvecs(ins23, 1 - s15)
    M, ones, xs, yt = cv23
    prog23 = formulae.w23
    ws = list(xs)
    for g in prog23["gates"][:2]:
        ws.append(ev_gate(ws, g["left"]) & ev_gate(ws, g["right"]))
    r23 = min_quad_rank(ones, ws, yt, max_null_enum=12)
    print(f"  w23 (formulae.w23, old 4T)  : with 2 internal ANDs -> rk={r23[0] if r23 else None} (tot={2+r23[0] if r23 else None})", flush=True)


def check_full_kmx_clifford_and_affine():
    print("\n=== 2. Check FULL MAIN + o35_end KMX (500.50 T) under clifford.reduce_circuit ===", flush=True)
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    c, doc = o35_end.make(cfg, high_t=False)
    kmx = core.K.kmx_text(c, list(range(21)) + list(range(23, 32)))
    lines = kmx.splitlines()
    new_lines, info = clifford.reduce_circuit(lines)
    print(f"  o35_end(high_t=False): arithmetic={doc['arithmetic']:.2f}, peak={doc['peak']}")
    print(f"  clifford.reduce_circuit: products_saved={info['products_saved']}, signs_cancelled={info['signs_cancelled']}, matches={info['rank_reductions']}")

    # Check if enabling pay2 on HEAD changes expected T or static/HMR counts!
    # Inspect HEAD reverse block directly!
    head_ops = [op for op in c.ops if op[0] in ("HMR", "CCZ", "CANDC", "CCX", "ANDC", "CSWAP")]
    print(f"  Total ops={len(c.ops)}, HMR={sum(1 for o in c.ops if o[0]=='HMR')}, CCZ={sum(1 for o in c.ops if o[0]=='CCZ')}, CANDC={sum(1 for o in c.ops if o[0]=='CANDC')}")


def check_symbreak_sat():
    print("\n=== 3. Symmetry-broken SAT for w23 (4->3T) and rot15 (4->3T) ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1
    d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d
    s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d
    s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d
    s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d
    s14 = (R15 < 0).astype(np.int64)

    # For 3 ANDs total (g0, g1, g2) with output = L_out(x, g0, g1, g2) (WITHOUT LOSS OF GENERALITY,
    # since any 3-AND circuit has 3 products g0, g1, g2 where g2 uses (x, g0, g1) and output is linear in (x, g0, g1, g2)!
    # Notice: for 3 ANDs total (cost = 3T), g2 MUST appear in the output with coeff 1 (otherwise 2-AND suffices, already proved UNSAT!),
    # AND g2's constant/linear terms can be absorbed so we can break symmetry:
    #   - g0: L0 < R0 lexicographically (first differing bit has L0=0, R0=1), L0 != 0, R0 != 0
    #   - g1: L1 < R1 lexicographically, and if g1 doesn't use g0 then g0 <= g1
    #   - g2: MUST use g1 (since 1-hidden-AND is UNSAT and parallel g0,g1 has g2 using both!), L2 < R2!
    def solve_3and_sym(name, ins, y, conf_limit=200000):
        X, yc = extract_care_table(ins, y)
        M, n = X.shape
        cnf = CNFBuilder()
        # 3 gates: g=0, 1, 2
        L, R, Lc, Rc = [], [], [], []
        for g in range(3):
            dim = n + g
            L.append([cnf.var() for _ in range(dim)])
            R.append([cnf.var() for _ in range(dim)])
            Lc.append(cnf.var())
            Rc.append(cnf.var())
        # Output = O_const ^ sum O_lin[i]*x_i ^ O_g0*g0 ^ O_g1*g1 ^ g2 (coeff of g2 is FORCED 1!)
        O_lin = [cnf.var() for _ in range(n + 2)]
        O_const = cnf.var()

        # Symmetry breaking:
        # 1. For each gate g, L[g] != 0 and R[g] != 0
        for g in range(3):
            cnf.add(*L[g])
            cnf.add(*R[g])
        # 2. For g=2, g2 MUST depend on g1 (L[2][n+1] or R[2][n+1]) -> break L/R sym by setting L[2][n+1] = True, R[2][n+1] = False!
        # WAIT: remember in GF(2), (a ^ g1) & (b ^ g1) = (a ^ g1) & (a ^ b ^ 1) ^ a!
        # Since a is linear in (x, g0) which is ALREADY in O_lin, WLOG R[2][n+1] = False and L[2][n+1] = True!!
        cnf.add(L[2][n + 1])
        cnf.add(-R[2][n + 1])
        # 3. For g=1, either g1 uses g0 (WLOG L[1][n] = True, R[1][n] = False by same GF(2) identity!)
        #    OR g1 doesn't use g0 (parallel: both L[1][n]=False, R[1][n]=False -> then g2 MUST use g0 in R[2][n] or L[2][n]!).
        #    WLOG R[1][n] = False ALWAYS! (Because if both L[1][n] and R[1][n] are True, absorb via (a^g0)&(b^g0) = (a^g0)&(a^b^1) ^ a!)
        cnf.add(-R[1][n])
        # 4. Also for g=0: Lc[0] and Rc[0] are free, break L[0] vs R[0] by fixing top bit of L^R:
        #    Simple: require L[0] != R[0] (already implied by non-degeneracy), and break order on first index!
        eq_prev = None
        for i in range(n):
            # If all previous equal, forbid L[0][i]=1, R[0][i]=0!
            if eq_prev is None:
                cnf.add(-L[0][i], R[0][i])
                eq_prev = cnf.eq_xor(L[0][i], R[0][i])  # diff_0
            else:
                # diff_so_far = eq_prev; if not eq_prev, forbid L=1, R=0
                cnf.add(eq_prev, -L[0][i], R[0][i])
                d_i = cnf.eq_xor(L[0][i], R[0][i])
                # new eq_prev = eq_prev OR d_i
                nv = cnf.var()
                cnf.add(-eq_prev, nv); cnf.add(-d_i, nv); cnf.add(eq_prev, d_i, -nv)
                eq_prev = nv

        for p in range(M):
            xp = X[p]
            a_vals = []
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
                def dec(vl, cv):
                    return ([i for i, v in enumerate(vl) if v in model], 1 if cv in model else 0)
                sol = dict(
                    gates=[(dec(L[g], Lc[g]), dec(R[g], Rc[g])) for g in range(3)],
                    out=dec(O_lin, O_const),
                )
                print(f"  {name:24s} (3-AND symbreak): SAT!! ({dt:.2f}s) -> {sol}", flush=True)
                return sol
            elif res is False:
                print(f"  {name:24s} (3-AND symbreak): PROVED UNSAT!! ({dt:.2f}s)", flush=True)
                return None
            else:
                print(f"  {name:24s} (3-AND symbreak): BUDGET ({dt:.2f}s)", flush=True)
                return None

    solve_3and_sym("fwd w23 (old 4T -> 3T)", vbits[1:] + [s14], s15, conf_limit=200000)
    solve_3and_sym("rev rot15 (old 4T -> 3T)", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16, conf_limit=200000)


def check_design_d_2hidden():
    print("\n=== 4. Design D: Can 2 hidden ANDs (g0, g1) on 5-bit u close C_even(u) for some of the 2^17 h_cut(u)? ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1
    Xhi = Xs >> 1
    d = 129 + 2 * v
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
    # For bit b in 0..8: ce[b](u) = ce_lo[b](u) ^ (x_u & delta_b(u))!
    # Check maximum quadratic span dim of (u[0..4], g0, g1) and test if ANY 2-hidden pair solves all 6 low bits or all 9 bits!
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

    # Sample 200 high-dim (g0, g1) pairs on 5-bit u and solve the LINEAR system for b_u in GF(2)^17!
    rng = random.Random(77)
    max_dim = 0
    solved6 = 0; solved9 = 0
    best_rks = None
    for trial in range(400):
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
        # Build parity-check rows (orthogonal complement of ech in GF(2)^32, codim = 32 - dim!)
        # Actually easier: just reduce each column vector mod ech! A vector z is in ech iff red(ech, z) == 0!
        # Let's extract the codim missing pivot positions!
        pivs = set(ech.keys())
        # RREF ech so we can project onto missing coordinates directly!
        # Actually, simpler: build linear system over 17 vars x_0..x_16:
        # For each bit b in 0..8, red(ce_lo_b) ^ sum_{k} x_k * red(delta_b_k) == 0!
        def red(w):
            for p in sorted(ech.keys(), reverse=True):
                if (w >> p) & 1: w ^= ech[p]
            return w
        # Test 6 low bits first, then 9 bits!
        for nbits in (6, 9):
            # Each bit b gives up to 32-dim equations (wait: pack each red(w) into bits of missing positions!)
            miss = [p for p in range(32) if p not in pivs]
            c_dim = len(miss)
            # Total eqs = nbits * c_dim; 17 variables! Build columns of length nbits * c_dim!
            cols = [0] * n_free
            rhs = 0
            for b in range(nbits):
                v_lo = sum(((int(ce_lo[u]) >> b) & 1) << u for u in range(32))
                r_lo = red(v_lo)
                for mi, mp in enumerate(miss):
                    if (r_lo >> mp) & 1:
                        rhs |= 1 << (b * c_dim + mi)
                for fi, ui in enumerate(free_idx):
                    if ((int(ce_lo[ui]) ^ int(ce_hi[ui])) >> b) & 1:
                        r_u = red(1 << int(ui))
                        for mi, mp in enumerate(miss):
                            if (r_u >> mp) & 1:
                                cols[fi] |= 1 << (b * c_dim + mi)
            sol, _ = gf2_solve_all(cols, rhs)
            if sol is not None:
                if nbits == 6: solved6 += 1
                else:
                    solved9 += 1
                    # Compute exact ranks of all 9 bits + 4 h4 bits!
                    hu = h_u_lo.copy()
                    for fi, ui in enumerate(free_idx):
                        if (sol >> fi) & 1: hu[ui] += 1
                    ce = (4096 - hu * d_even) & 511
                    rks = [min_quad_rank(ones5, ws2, sum(((int(ce[u]) >> b) & 1) << u for u in range(32)), max_null_enum=8)[0] for b in range(9)]
                    if best_rks is None or sum(rks) < sum(best_rks[0]):
                        best_rks = (rks, sol, dim)
    print(f"  400 trials: max_dim={max_dim}/32, solved6={solved6}, solved9={solved9}, best_rks={best_rks}", flush=True)


if __name__ == "__main__":
    check_existing_hidden_perturbation()
    check_full_kmx_clifford_and_affine()
    check_design_d_2hidden()
    check_symbreak_sat()
