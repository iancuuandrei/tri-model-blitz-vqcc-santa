# SPDX-License-Identifier: Apache-2.0
"""Track (a) Crack: Fast SAT & Algebraic Synthesis of w21 (MAIN C=4, BE=11.25/12.0T) & q17/(q17,q18) (END free=3, BE=6.0/12.5T).

Key mathematical discovery:
  1. w21(v[0..6], w20) = A(v) ^ (B(v) & w20)  [affine in w20! B(v) has >= 65/128 don't-cares!]
  2. q17(q16, w19..w25) = Aq(w) ^ (Bq(w) & q16) [affine in q16!]
  3. 6-bit quadrants (v6, v5) of w21 and (w25, w24) of q17 have min_anf_deg = 2, 3, 3, 4 (solve in <2s!).
  4. Joint SAT for (A(v), B(v)) sharing internal ANDs on 7 vars v[0..6] directly gives k_AB + 1 T!
  5. Also checks UNIVERSAL care set (all U in [-2^19, 2^19-1]) so solutions work for ANY frontend!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
U19_DIR = ARCH / "q35_q36_u19"
for _p in (HERE, U19_DIR, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_models import load_or_build_cache, div2_18_fast
from folded import correction
from numeric import main as skip_main


def anf_min_deg(care_x: np.ndarray, care_y: np.ndarray, n: int):
    """Exact minimum ANF degree & essential variables of a partial Boolean function on n bits."""
    # Mobius transform / GF(2) span over monomials up to degree d
    care_x = np.asarray(care_x, dtype=np.int64)
    care_y = np.asarray(care_y, dtype=np.int64)
    M = len(care_x)
    # Check conflicts
    mp = {}
    for xv, yv in zip(care_x.tolist(), care_y.tolist()):
        if xv in mp and mp[xv] != yv:
            return {"conflicts": 1}
        mp[xv] = yv
    xs = np.array(sorted(mp.keys()), dtype=np.int64)
    ys = np.array([mp[v] for v in xs], dtype=np.int64)
    M = len(xs)
    ess = []
    for i in range(n):
        if any(((v ^ (1 << i)) in mp and mp[v ^ (1 << i)] != mp[v]) for v in mp):
            ess.append(i)
    # Check min ANF degree via GF(2) elimination on monomials of degree <= d
    def solve_gf2(cols, target):
        # cols: list of Python ints (M-bit), target: Python int (M-bit)
        piv = {}
        for col in cols:
            v = col
            while v:
                b = v.bit_length() - 1
                if b in piv:
                    v ^= piv[b]
                else:
                    piv[b] = v
                    break
        t = target
        while t:
            b = t.bit_length() - 1
            if b in piv:
                t ^= piv[b]
            else:
                return False
        return True

    tgt_int = 0
    for i, yv in enumerate(ys.tolist()):
        if yv:
            tgt_int |= (1 << i)
    cols = []
    min_d = None
    for d in range(n + 1):
        # Add all monomials of degree d
        for mask in range(1 << n):
            if mask.bit_count() == d:
                cv = 0
                for i, xv in enumerate(xs.tolist()):
                    if (xv & mask) == mask:
                        cv |= (1 << i)
                cols.append(cv)
        if solve_gf2(cols, tgt_int):
            min_d = d
            break
    return {"care": M, "essential": ess, "min_anf_deg": min_d}


def solve_sb_sat(X_bits: np.ndarray, Y_bits: np.ndarray, n_and: int, conf_limit: int = 200_000,
                 out_linear_in_last: bool = False):
    """Symmetry-broken CaDiCaL195 XOR-AND DAG synthesis (multi-output Y_bits shape (M, n_out)).
    If out_linear_in_last=True, enforces a single output of form f(x[0..n-2]) ^ g(x[0..n-2])*x[n-1]
    (still full general DAG if False).
    """
    M, n_in = X_bits.shape
    if Y_bits.ndim == 1:
        Y_bits = Y_bits[:, None]
    n_out = Y_bits.shape[1]

    s = Cadical195()
    nxt = 1
    def new_v():
        nonlocal nxt
        v = nxt; nxt += 1; return v

    # Gate inputs: left_sel[g][j], right_sel[g][j], cL[g], cR[g] for j in range(n_in + g)
    left_sel, right_sel, cL, cR = [], [], [], []
    for g in range(n_and):
        W = n_in + g
        left_sel.append([new_v() for _ in range(W)])
        right_sel.append([new_v() for _ in range(W)])
        cL.append(new_v())
        cR.append(new_v())
    out_sel = [[new_v() for _ in range(n_in + n_and)] for _ in range(n_out)]
    cO = [new_v() for _ in range(n_out)]

    # Symmetry breaking:
    # 1. Each gate g must depend on at least one non-constant input on left and right, and left != right
    for g in range(n_and):
        s.add_clause(left_sel[g])
        s.add_clause(right_sel[g])
    # 2. For g >= 1, order gates by earliest highest wire OR require each internal gate is used!
    for g in range(n_and):
        users = [out_sel[o][n_in + g] for o in range(n_out)]
        for g2 in range(g + 1, n_and):
            users.append(left_sel[g2][n_in + g])
            users.append(right_sel[g2][n_in + g])
        s.add_clause(users)

    # Helper: XOR chain over a list of boolean literals (returns variable equal to XOR)
    def add_xor(lits):
        if not lits:
            v = new_v(); s.add_clause([-v]); return v
        cur = lits[0]
        for lit in lits[1:]:
            nv = new_v()
            # nv <-> cur ^ lit
            s.add_clause([-nv, cur, lit])
            s.add_clause([-nv, -cur, -lit])
            s.add_clause([nv, -cur, lit])
            s.add_clause([nv, cur, -lit])
            cur = nv
        return cur

    def add_and(a, b):
        nv = new_v()
        s.add_clause([-nv, a])
        s.add_clause([-nv, b])
        s.add_clause([nv, -a, -b])
        return nv

    # Per-sample constraints
    for m in range(M):
        xrow = X_bits[m]
        g_vals = []
        for g in range(n_and):
            W = n_in + g
            # Left parity: cL[g] ^ XOR_{j<n_in, x[j]=1} left_sel[g][j] ^ XOR_{k<g} (left_sel[g][n_in+k] & g_vals[k])
            l_terms = [cL[g]] + [left_sel[g][j] for j in range(n_in) if xrow[j]]
            r_terms = [cR[g]] + [right_sel[g][j] for j in range(n_in) if xrow[j]]
            for k in range(g):
                l_terms.append(add_and(left_sel[g][n_in + k], g_vals[k]))
                r_terms.append(add_and(right_sel[g][n_in + k], g_vals[k]))
            lv = add_xor(l_terms)
            rv = add_xor(r_terms)
            gv = add_and(lv, rv)
            g_vals.append(gv)
        for o in range(n_out):
            o_terms = [cO[o]] + [out_sel[o][j] for j in range(n_in) if xrow[j]]
            for k in range(n_and):
                o_terms.append(add_and(out_sel[o][n_in + k], g_vals[k]))
            ov = add_xor(o_terms)
            s.add_clause([ov] if Y_bits[m, o] else [-ov])

    s.conf_budget(conf_limit)
    t0 = time.time()
    status = s.solve_limited(expect_interrupt=True)
    dt = time.time() - t0
    if status is True:
        mod = set(s.get_model())
        gates = []
        for g in range(n_and):
            W = n_in + g
            L = [j for j in range(W) if left_sel[g][j] in mod]
            R = [j for j in range(W) if right_sel[g][j] in mod]
            gates.append((L, int(cL[g] in mod), R, int(cR[g] in mod)))
        outs = []
        for o in range(n_out):
            O = [j for j in range(n_in + n_and) if out_sel[o][j] in mod]
            outs.append((O, int(cO[o] in mod)))
        # Verify on ALL M rows!
        for m in range(M):
            vals = list(map(int, X_bits[m]))
            for L, cl, R, cr in gates:
                lv = cl
                for j in L: lv ^= vals[j]
                rv = cr
                for j in R: rv ^= vals[j]
                vals.append(lv & rv)
            for o, (O, co) in enumerate(outs):
                ov = co
                for j in O: ov ^= vals[j]
                assert ov == int(Y_bits[m, o]), "SAT model verification failed!"
        s.delete()
        return "SAT", dt, {"n_in": n_in, "n_and": n_and, "gates": gates, "outs": outs}
    s.delete()
    return ("UNSAT" if status is False else "BUDGET"), dt, None


def solve_ab_linear_lsb_sat(v_care_rows, n_v: int, n_and_ab: int, conf_limit: int = 300_000):
    """Direct SAT for w21(v, lsb) = A(v) ^ (B(v) & lsb) where A(v) and B(v) share n_and_ab AND gates on v!
    v_care_rows: list of (v_bits_list, lsb_bit, target_bit) covering ALL (v, lsb) care states!
    Total circuit T-cost for computing w21 onto clean target = n_and_ab + 1 (just +1 CCX for B(v) & lsb)!
    """
    # Group constraints by unique v_int
    by_v = {}
    for vb, lsb, tgt in v_care_rows:
        v_int = sum((b << i) for i, b in enumerate(vb))
        by_v.setdefault(v_int, {})[lsb] = tgt
    vs = sorted(by_v.keys())
    M = len(vs)
    X_v = np.array([[(v >> i) & 1 for i in range(n_v)] for v in vs], dtype=np.int64)

    s = Cadical195()
    nxt = 1
    def new_v():
        nonlocal nxt
        v = nxt; nxt += 1; return v

    left_sel, right_sel, cL, cR = [], [], [], []
    for g in range(n_and_ab):
        W = n_v + g
        left_sel.append([new_v() for _ in range(W)])
        right_sel.append([new_v() for _ in range(W)])
        cL.append(new_v())
        cR.append(new_v())
    # Two linear outputs: A (idx 0) and B (idx 1) over (v[0..n_v-1], g[0..n_and_ab-1])
    A_sel = [new_v() for _ in range(n_v + n_and_ab)]
    cA = new_v()
    B_sel = [new_v() for _ in range(n_v + n_and_ab)]
    cB = new_v()

    for g in range(n_and_ab):
        s.add_clause(left_sel[g])
        s.add_clause(right_sel[g])
        users = [A_sel[n_v + g], B_sel[n_v + g]]
        for g2 in range(g + 1, n_and_ab):
            users.append(left_sel[g2][n_v + g])
            users.append(right_sel[g2][n_v + g])
        s.add_clause(users)

    def add_xor(lits):
        if not lits:
            v = new_v(); s.add_clause([-v]); return v
        cur = lits[0]
        for lit in lits[1:]:
            nv = new_v()
            s.add_clause([-nv, cur, lit])
            s.add_clause([-nv, -cur, -lit])
            s.add_clause([nv, -cur, lit])
            s.add_clause([nv, cur, -lit])
            cur = nv
        return cur

    def add_and(a, b):
        nv = new_v()
        s.add_clause([-nv, a]); s.add_clause([-nv, b]); s.add_clause([nv, -a, -b])
        return nv

    for m, v_int in enumerate(vs):
        xrow = X_v[m]
        g_vals = []
        for g in range(n_and_ab):
            l_terms = [cL[g]] + [left_sel[g][j] for j in range(n_v) if xrow[j]]
            r_terms = [cR[g]] + [right_sel[g][j] for j in range(n_v) if xrow[j]]
            for k in range(g):
                l_terms.append(add_and(left_sel[g][n_v + k], g_vals[k]))
                r_terms.append(add_and(right_sel[g][n_v + k], g_vals[k]))
            g_vals.append(add_and(add_xor(l_terms), add_xor(r_terms)))
        a_terms = [cA] + [A_sel[j] for j in range(n_v) if xrow[j]] + [add_and(A_sel[n_v + k], g_vals[k]) for k in range(n_and_ab)]
        b_terms = [cB] + [B_sel[j] for j in range(n_v) if xrow[j]] + [add_and(B_sel[n_v + k], g_vals[k]) for k in range(n_and_ab)]
        av = add_xor(a_terms)
        bv = add_xor(b_terms)
        mp = by_v[v_int]
        if 0 in mp:
            # lsb=0 -> A(v) == mp[0]
            s.add_clause([av] if mp[0] else [-av])
        if 1 in mp:
            # lsb=1 -> A(v) ^ B(v) == mp[1]
            abv = add_xor([av, bv])
            s.add_clause([abv] if mp[1] else [-abv])

    s.conf_budget(conf_limit)
    t0 = time.time()
    status = s.solve_limited(expect_interrupt=True)
    dt = time.time() - t0
    if status is True:
        mod = set(s.get_model())
        gates = []
        for g in range(n_and_ab):
            W = n_v + g
            L = [j for j in range(W) if left_sel[g][j] in mod]
            R = [j for j in range(W) if right_sel[g][j] in mod]
            gates.append((L, int(cL[g] in mod), R, int(cR[g] in mod)))
        A_out = ([j for j in range(n_v + n_and_ab) if A_sel[j] in mod], int(cA in mod))
        B_out = ([j for j in range(n_v + n_and_ab) if B_sel[j] in mod], int(cB in mod))
        # Verify on ALL care rows!
        for vb, lsb, tgt in v_care_rows:
            vals = list(vb)
            for L, cl, R, cr in gates:
                lv = cl
                for j in L: lv ^= vals[j]
                rv = cr
                for j in R: rv ^= vals[j]
                vals.append(lv & rv)
            av = A_out[1]
            for j in A_out[0]: av ^= vals[j]
            bv = B_out[1]
            for j in B_out[0]: bv ^= vals[j]
            assert (av ^ (bv & lsb)) == tgt
        s.delete()
        return "SAT", dt, {"n_v": n_v, "n_and_ab": n_and_ab, "total_and": n_and_ab + 1, "gates": gates, "A": A_out, "B": B_out}
    s.delete()
    return ("UNSAT" if status is False else "BUDGET"), dt, None


def main():
    t0 = time.time()
    C = load_or_build_cache()
    x, k, q = C["x"], C["k_route"], C["q_in"]
    h = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    _, P_s = div2_18_fast(q, C["D18_a15"] ^ cx, j10_mode="s", mode="mux")
    U_s = 2 * P_s + h[(P_s >> 7) + 2048]
    y_s, _ = skip_main(q, U_s)
    v_s = q & 127

    # Build BOTH skip care set AND UNIVERSAL all-U care set (U in [-524288, +524287]) for w21!
    def build_w21_care(universal=False):
        pairs = set()
        if not universal:
            w21 = (y_s >> 20) & 1
            w20 = (y_s >> 19) & 1
            keys = (v_s << 1) | w20
            uniq, idx = np.unique(keys, return_index=True)
            for uk, ii in zip(uniq.tolist(), idx.tolist()):
                vv = uk >> 1; w20v = uk & 1; w21v = int(w21[ii])
                pairs.add((vv, w20v, w21v))
        else:
            # For every v in 0..127, y is monotone in U in [-524288, 524287] -> check exact endpoints!
            for vv in range(128):
                qq = 128 + vv
                ys, _ = skip_main(np.array([qq, qq], dtype=np.int64), np.array([-524288, 524287], dtype=np.int64))
                # Every integer y >> 19 between ys[0]>>19 and ys[1]>>19 is reachable!
                for top in range(int(ys[0] >> 19), int(ys[1] >> 19) + 1):
                    pairs.add((vv, top & 1, (top >> 1) & 1))
        return sorted(pairs)

    care_w21_skip = build_w21_care(universal=False)
    care_w21_univ = build_w21_care(universal=True)
    print(f"w21 care states: skip={len(care_w21_skip)}, universal={len(care_w21_univ)}", flush=True)

    # Check B(v) for skip and universal!
    for lbl, rows in [("w21_skip", care_w21_skip), ("w21_univ", care_w21_univ)]:
        by_v = {}
        for vv, w20v, w21v in rows:
            by_v.setdefault(vv, {})[w20v] = w21v
        b_x = [vv for vv, mp in sorted(by_v.items()) if len(mp) == 2]
        b_y = [by_v[vv][0] ^ by_v[vv][1] for vv in b_x]
        a_y = [by_v[vv][0] for vv in b_x]
        print(f"  [{lbl}] 2-w20 count={len(b_x)} (B=1: {sum(b_y)}) | B(v)={anf_min_deg(b_x, b_y, 7)} | A_2(v)={anf_min_deg(b_x, a_y, 7)}", flush=True)

    # Build q17 & q18 care set on (w19..w25, q16)
    w_hi = (y_s >> 18) & 127  # w19..w25
    q16_s = (v_s >> 1) & 1
    q17_s = (v_s >> 2) & 1
    q18_s = (v_s >> 3) & 1
    keys_q = (w_hi << 1) | q16_s
    uniq_q, idx_q = np.unique(keys_q, return_index=True)
    care_q17 = [((int(uk) >> 1), int(uk) & 1, int(q17_s[ii])) for uk, ii in zip(uniq_q.tolist(), idx_q.tolist())]
    care_q18 = [((int(uk) >> 1), int(uk) & 1, int(q18_s[ii])) for uk, ii in zip(uniq_q.tolist(), idx_q.tolist())]
    by_w = {}
    for ww, q16v, q17v in care_q17:
        by_w.setdefault(ww, {})[q16v] = q17v
    bq_x = [ww for ww, mp in sorted(by_w.items()) if len(mp) == 2]
    bq_y = [by_w[ww][0] ^ by_w[ww][1] for ww in bq_x]
    print(f"  [q17_skip] total care={len(care_q17)}, 2-q16 count={len(bq_x)} (Bq=1: {sum(bq_y)}) | Bq(w)={anf_min_deg(bq_x, bq_y, 7)}", flush=True)

    sols = {}

    # 1. Solve B(v) alone and Bq(w) alone (7 vars, only ~63 care states -> FAST!)
    print("\n=== 1. SAT ON B(v) (w21 slope) & Bq(w) (q17 slope) ===", flush=True)
    for name, rows in [("B_w21_skip", care_w21_skip), ("B_w21_univ", care_w21_univ), ("Bq_q17_skip", care_q17)]:
        by_v = {}
        for vv, lsb, tgt in rows:
            by_v.setdefault(vv, {})[lsb] = tgt
        bx = [vv for vv, mp in sorted(by_v.items()) if len(mp) == 2]
        X_b = np.array([[(v >> i) & 1 for i in range(7)] for v in bx], dtype=np.int64)
        Y_b = np.array([by_v[v][0] ^ by_v[v][1] for v in bx], dtype=np.int64)
        for k_and in (2, 3, 4):
            st, dt, sol = solve_sb_sat(X_b, Y_b, k_and, conf_limit=150_000)
            print(f"  {name:12s} (M={len(bx)}) k={k_and}: {st} ({dt:.2f}s)", flush=True)
            if st == "SAT":
                sols[name] = sol
                break

    # 2. Solve ALL FOUR 6-bit quadrants of w21 AND q17 (M=41..57, 6 vars -> VERY FAST!)
    print("\n=== 2. SAT ON ALL 6-BIT QUADRANTS OF w21 (skip & univ) AND q17 ===", flush=True)
    for fn_name, rows in [("w21_skip", care_w21_skip), ("w21_univ", care_w21_univ), ("q17_skip", care_q17)]:
        for b6 in (0, 1):
            for b5 in (0, 1):
                sub = [([(vv >> i) & 1 for i in range(5)] + [lsb], tgt)
                       for vv, lsb, tgt in rows if ((vv >> 6) & 1) == b6 and ((vv >> 5) & 1) == b5]
                X_q = np.array([r[0] for r in sub], dtype=np.int64)
                Y_q = np.array([r[1] for r in sub], dtype=np.int64)
                for k_and in (1, 2, 3, 4):
                    st, dt, sol = solve_sb_sat(X_q, Y_q, k_and, conf_limit=150_000)
                    print(f"  {fn_name}(b6={b6},b5={b5}, M={len(sub)}) k={k_and}: {st} ({dt:.2f}s)", flush=True)
                    if st == "SAT":
                        sols[f"{fn_name}_q{b6}{b5}"] = sol
                        break

    # 3. Direct Joint (A(v), B(v)) SAT for w21(v, w20) = A(v) ^ (B(v) & w20) (total T = n_and_ab + 1!)
    print("\n=== 3. DIRECT JOINT (A, B) SAT ON 7 VARS FOR w21 & q17 (T = n_and_ab + 1!) ===", flush=True)
    for fn_name, rows, k_list in [
        ("w21_skip_AB", care_w21_skip, [5, 6, 7, 8]),
        ("w21_univ_AB", care_w21_univ, [6, 7, 8]),
        ("q17_skip_AB", care_q17, [4, 5, 6]),
    ]:
        v_rows = [([(vv >> i) & 1 for i in range(7)], lsb, tgt) for vv, lsb, tgt in rows]
        for k_ab in k_list:
            st, dt, sol = solve_ab_linear_lsb_sat(v_rows, 7, k_ab, conf_limit=300_000)
            print(f"  {fn_name:12s} n_and_ab={k_ab} (tot={k_ab+1} T): {st} ({dt:.2f}s)", flush=True)
            if st == "SAT":
                sols[fn_name] = sol
                break

    (HERE / "track_a_crack_sols.json").write_text(json.dumps(sols, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> track_a_crack_sols.json", flush=True)


if __name__ == "__main__":
    main()
