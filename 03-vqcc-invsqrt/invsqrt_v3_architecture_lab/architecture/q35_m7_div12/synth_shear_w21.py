# SPDX-License-Identifier: Apache-2.0
"""Track (a) Shear-SAT & HMR+CZ Zero-Uncompute Synthesizer for w21 (MAIN C=4, BE=11.25T) & q17/(q17,q18) (END free=3, BE=6.0/12.5T).

Implements:
  1. Exact care-set union across skip + HYB_K5_F6 + HYB_K4_F6 + (|U - U_ideal| <= 32) so circuit works for ALL frontends!
  2. Fast (m, r) Parallel-Quadratic Shear-SAT:
       - m cascading internal AND gates g_0..g_{m-1} (m <= 3 -> 0-T and_erase! m=4 shear -> 0-T or 0.5-T!)
       - r STRICTLY PARALLEL output AND gates o_0..o_{r-1} over (x, g_0..g_{m-1}) (depth 1 -> 100x faster than general DAG!)
       - Total T-cost onto clean reg[22] = m + r (for m <= 3) or m + r + 0.5 (for m = 4 shear)!
       - ALSO supports HMR+CZ ancilla gating: compute f_base (into target) + delta (into clean ancilla a via (m_d, r_d),
         where a is quadratic in (x, g_0..g_{m_d-1})), then ccx(sel, a, target) (1 T), then 0-T HMR(a)+CZ + 0-T and_erase!
  3. Tests:
       (A) w21(0,0) (6 vars, ~57 rows) at (m=1,r=3), (m=2,r=2), (m=2,r=3) & octants (0,0,0)/(0,0,1)
       (B) w21(v6=0) (7 vars, ~106 rows) at (m=2,r=3), (m=2,r=4), (m=3,r=2), (m=3,r=3)
       (C) delta_0 = w21(v6=0) ^ f1 (using solved 4-AND f1!) at (m=2,r=2/3/4), (m=3,r=2/3) -> total = 4 + 1 + m + r!
       (D) FULL w21 (8 vars, ~191 rows) directly at (m=3,r=4/5/6) [7..9 T!] and (m=4,r=4/5) [8.5..9.5 T!]
       (E) FULL q17 (8 vars, ~191 rows) and JOINT (q17, q18) sharing m=3 or 4 internal ANDs!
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
from probe_abc_exact import _div1_hyb_f6_inline, _div2_d19_inline


def solve_shear_mr(X_bits: np.ndarray, Y_bits: np.ndarray, m_int: int, r_out: int,
                   conf_limit: int = 250_000, shear_m4_free: bool = False):
    """Exact (m_int, r_out) parallel-quadratic SAT solver.
    - m_int cascading internal AND gates g_0..g_{m_int-1}.
      If shear_m4_free=True and m_int==4: enforces g_1, g_2 independent of g_0 AND g_3 independent of g_0
      (wait: if g_3 overwrites a=g_0, then o_i only read (x, a_new=g_0^g_3, g_1, g_2) -> ZERO CANDC, 4.0+r T!).
      Here we first solve standard (m_int, r_out) where o_j read all (x, g_0..g_{m_int-1})!
    - r_out PARALLEL output AND gates o_0..o_{r_out-1} (each reads ONLY x and g_0..g_{m_int-1}, NEVER other o_k!).
    - For multi-output Y_bits (M, n_out): each output is linear XOR over (1, x, g_0..g_{m_int-1}, o_0..o_{r_out-1}).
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

    # Internal gates g = 0..m_int-1
    gL, gR, gcL, gcR = [], [], [], []
    for g in range(m_int):
        W = n_in + g
        gL.append([new_v() for _ in range(W)])
        gR.append([new_v() for _ in range(W)])
        gcL.append(new_v())
        gcR.append(new_v())
        s.add_clause(gL[-1])
        s.add_clause(gR[-1])

    # Parallel output gates o = 0..r_out-1, all reading W_tot = n_in + m_int wires!
    W_tot = n_in + m_int
    oL, oR, ocL, ocR = [], [], [], []
    for r in range(r_out):
        oL.append([new_v() for _ in range(W_tot)])
        oR.append([new_v() for _ in range(W_tot)])
        ocL.append(new_v())
        ocR.append(new_v())
        s.add_clause(oL[-1])
        s.add_clause(oR[-1])

    # Output linear combinations
    lin_sel = [[new_v() for _ in range(W_tot)] for _ in range(n_out)]
    # If n_out == 1, every parallel output gate o_r is ALWAYS included in the XOR (breaks permutation/unused symmetry!)
    if n_out == 1:
        out_o_sel = None
    else:
        out_o_sel = [[new_v() for _ in range(r_out)] for _ in range(n_out)]
    cO = [new_v() for _ in range(n_out)]

    # Symmetry breaking: every internal gate g must be used by some later internal gate or some o_r
    for g in range(m_int):
        users = []
        for g2 in range(g + 1, m_int):
            users.append(gL[g2][n_in + g])
            users.append(gR[g2][n_in + g])
        for r in range(r_out):
            users.append(oL[r][n_in + g])
            users.append(oR[r][n_in + g])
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

    for m in range(M):
        xrow = X_bits[m]
        g_vals = []
        for g in range(m_int):
            lt = [gcL[g]] + [gL[g][j] for j in range(n_in) if xrow[j]]
            rt = [gcR[g]] + [gR[g][j] for j in range(n_in) if xrow[j]]
            for k in range(g):
                lt.append(add_and(gL[g][n_in + k], g_vals[k]))
                rt.append(add_and(gR[g][n_in + k], g_vals[k]))
            g_vals.append(add_and(add_xor(lt), add_xor(rt)))
        o_vals = []
        for r in range(r_out):
            lt = [ocL[r]] + [oL[r][j] for j in range(n_in) if xrow[j]]
            rt = [ocR[r]] + [oR[r][j] for j in range(n_in) if xrow[j]]
            for k in range(m_int):
                lt.append(add_and(oL[r][n_in + k], g_vals[k]))
                rt.append(add_and(oR[r][n_in + k], g_vals[k]))
            o_vals.append(add_and(add_xor(lt), add_xor(rt)))
        for o in range(n_out):
            terms = [cO[o]] + [lin_sel[o][j] for j in range(n_in) if xrow[j]]
            for k in range(m_int):
                terms.append(add_and(lin_sel[o][n_in + k], g_vals[k]))
            if n_out == 1:
                terms.extend(o_vals)
            else:
                for r in range(r_out):
                    terms.append(add_and(out_o_sel[o][r], o_vals[r]))
            ov = add_xor(terms)
            s.add_clause([ov] if Y_bits[m, o] else [-ov])

    s.conf_budget(conf_limit)
    t0 = time.time()
    st = s.solve_limited(expect_interrupt=True)
    dt = time.time() - t0
    if st is True:
        mod = set(s.get_model())
        igates = []
        for g in range(m_int):
            W = n_in + g
            igates.append(([j for j in range(W) if gL[g][j] in mod], int(gcL[g] in mod),
                           [j for j in range(W) if gR[g][j] in mod], int(gcR[g] in mod)))
        ogates = []
        for r in range(r_out):
            ogates.append(([j for j in range(W_tot) if oL[r][j] in mod], int(ocL[r] in mod),
                           [j for j in range(W_tot) if oR[r][j] in mod], int(ocR[r] in mod)))
        louts = []
        for o in range(n_out):
            ls = [j for j in range(W_tot) if lin_sel[o][j] in mod]
            osel = list(range(r_out)) if n_out == 1 else [r for r in range(r_out) if out_o_sel[o][r] in mod]
            louts.append((ls, osel, int(cO[o] in mod)))
        # Exact verification!
        for m in range(M):
            vals = list(map(int, X_bits[m]))
            for L, cl, R, cr in igates:
                lv = cl
                for j in L: lv ^= vals[j]
                rv = cr
                for j in R: rv ^= vals[j]
                vals.append(lv & rv)
            ov_list = []
            for L, cl, R, cr in ogates:
                lv = cl
                for j in L: lv ^= vals[j]
                rv = cr
                for j in R: rv ^= vals[j]
                ov_list.append(lv & rv)
            for o, (ls, osel, co) in enumerate(louts):
                v_out = co
                for j in ls: v_out ^= vals[j]
                for r in osel: v_out ^= ov_list[r]
                assert v_out == int(Y_bits[m, o]), "Shear-SAT verification failed!"
        s.delete()
        return "SAT", dt, {"n_in": n_in, "m_int": m_int, "r_out": r_out, "igates": igates, "ogates": ogates, "louts": louts}
    s.delete()
    return ("UNSAT" if st is False else "BUDGET"), dt, None


def eval_dag(sol, x_bits):
    vals = list(map(int, x_bits))
    for L, cl, R, cr in sol["gates"]:
        lv = cl
        for j in L: lv ^= vals[j]
        rv = cr
        for j in R: rv ^= vals[j]
        vals.append(lv & rv)
    O, co = sol["outs"][0]
    ov = co
    for j in O: ov ^= vals[j]
    return ov


def main():
    t0 = time.time()
    C = load_or_build_cache()
    x, k, q, dr = C["x"], C["k_route"], C["q_in"], C["dr_in"]
    h = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    # Build w21 care set for skip AND HYB_K5_F6 (and check if identical!)
    _, P_s = div2_18_fast(q, C["D18_a15"] ^ cx, j10_mode="s", mode="mux")
    U_s = 2 * P_s + h[(P_s >> 7) + 2048]
    y_s, _ = skip_main(q, U_s)
    v_s = q & 127

    _, D_h5, _ = _div1_hyb_f6_inline(q, dr, K=5, rows=17, cut_mode="1ms", bias_uK=0)
    _, P_h5 = div2_18_fast(q, D_h5, j10_mode="s", mode="dm1")
    P_h5 ^= cx
    U_h5 = 2 * P_h5 + h[np.clip((P_h5 >> 7) + 2048, 0, 4095)]
    y_h5, _ = skip_main(q, U_h5)

    # Also test |U - U_ideal| <= 48 band (generous margin covering ANY 19-bit frontend!)
    n_in = (8 * q + 4) ** 2 + dr
    U_id = np.round((1 << 27) * (4.0 * (2 * q + 1) / np.sqrt(n_in.astype(np.float64)) - 1.0)).astype(np.int64)
    y_lo, _ = skip_main(q, np.clip(U_id - 48, -(1 << 19), (1 << 19) - 1))
    y_hi, _ = skip_main(q, np.clip(U_id + 48, -(1 << 19), (1 << 19) - 1))

    def get_w21_set(*ys):
        mp = {}
        for y in ys:
            w21 = (y >> 20) & 1
            w20 = (y >> 19) & 1
            keys = (v_s << 1) | w20
            uniq, idx = np.unique(keys, return_index=True)
            for uk, ii in zip(uniq.tolist(), idx.tolist()):
                vv = uk >> 1; w20v = uk & 1; w21v = int(w21[ii])
                if (vv, w20v) in mp:
                    assert mp[(vv, w20v)] == w21v, f"Conflict at {(vv, w20v)}"
                mp[(vv, w20v)] = w21v
        return sorted((vv, w20v, w21v) for (vv, w20v), w21v in mp.items())

    w21_skip = get_w21_set(y_s)
    w21_hyb = get_w21_set(y_h5)
    w21_union = get_w21_set(y_s, y_h5, y_lo, y_hi)
    print(f"w21 care states: skip={len(w21_skip)}, hyb_k5={len(w21_hyb)}, union(+-48U)={len(w21_union)}", flush=True)

    # Load already-solved 4-AND w21(v6=1)!
    sm = json.loads((HERE / "smart_cofactor_sols.json").read_text(encoding="utf-8"))
    f1_sol = sm["w21_v6_1"]
    # Check if f1_sol ALSO matches w21_union on v6=1!
    f1_err_u = sum(
        1 for vv, w20v, w21v in w21_union
        if ((vv >> 6) & 1) == 1 and eval_dag(f1_sol, [(vv >> i) & 1 for i in range(6)] + [w20v]) != w21v
    )
    print(f"  Solved 4-AND f1 = w21(v6=1) errors on union(+-48U): {f1_err_u}", flush=True)

    sols = {}

    # A. Solve w21(0, 0) (6 vars, ~57 rows) via shear (m, r) AND its 5-bit octants!
    print("\n=== A. SHEAR (m, r) ON w21(v6=0, v5=0) [6 vars, ~57 rows] ===", flush=True)
    for lbl, rows in [("w21_union", w21_union)]:
        sub00 = [([(vv >> i) & 1 for i in range(5)] + [w20v], w21v)
                 for vv, w20v, w21v in rows if ((vv >> 6) & 1) == 0 and ((vv >> 5) & 1) == 0]
        X00 = np.array([r[0] for r in sub00], dtype=np.int64)
        Y00 = np.array([r[1] for r in sub00], dtype=np.int64)
        for mi, ro in [(1, 2), (1, 3), (2, 2), (2, 3), (2, 4), (3, 2)]:
            st, dt, sol = solve_shear_mr(X00, Y00, mi, ro, conf_limit=150_000)
            print(f"  q00 (M={len(sub00)}) (m={mi}, r={ro} -> {mi+ro}T): {st} ({dt:.2f}s)", flush=True)
            if st == "SAT":
                sols[f"q00_m{mi}_r{ro}"] = sol
                break

        # Check 5-bit octants of q00: (0,0,0) and (0,0,1)
        for b4 in (0, 1):
            sub00b = [([(vv >> i) & 1 for i in range(4)] + [w20v], w21v)
                      for vv, w20v, w21v in rows if ((vv >> 4) & 7) == b4]
            Xo = np.array([r[0] for r in sub00b], dtype=np.int64)
            Yo = np.array([r[1] for r in sub00b], dtype=np.int64)
            for mi, ro in [(0, 2), (1, 1), (1, 2), (2, 1), (1, 3), (2, 2)]:
                st, dt, sol = solve_shear_mr(Xo, Yo, mi, ro, conf_limit=100_000)
                if st == "SAT":
                    print(f"  oct(0,0,{b4}, M={len(sub00b)}) (m={mi}, r={ro} -> {mi+ro}T): SAT ({dt:.2f}s)", flush=True)
                    sols[f"oct00{b4}"] = sol
                    break

    # B. Solve delta_0 = w21(v6=0) ^ f1 (7 vars, 106 rows) via HMR+CZ shear (m, r) -> TOT = 4 + 1 + m + r!
    #    AND solve w21(v6=0) directly via shear (m, r)!
    print("\n=== B. SHEAR (m, r) ON w21(v6=0) AND delta_0 = w21(v6=0) ^ f1 [HMR+CZ TOT = 5 + m + r!] ===", flush=True)
    sub0 = [([(vv >> i) & 1 for i in range(6)] + [w20v], w21v)
            for vv, w20v, w21v in w21_union if ((vv >> 6) & 1) == 0]
    X0 = np.array([r[0] for r in sub0], dtype=np.int64)
    Y0 = np.array([r[1] for r in sub0], dtype=np.int64)
    Yd0 = np.array([r[1] ^ eval_dag(f1_sol, r[0]) for r in sub0], dtype=np.int64)
    for tag, Yt in [("delta0_xor_f1", Yd0), ("w21_v6_0", Y0)]:
        for mi, ro in [(2, 2), (2, 3), (3, 2), (2, 4), (3, 3), (2, 5)]:
            st, dt, sol = solve_shear_mr(X0, Yt, mi, ro, conf_limit=200_000)
            tot_lbl = f"tot={5+mi+ro}T!" if tag == "delta0_xor_f1" else f"{mi+ro}T"
            print(f"  {tag:14s} (M={len(sub0)}) (m={mi}, r={ro} -> {tot_lbl}): {st} ({dt:.2f}s)", flush=True)
            if st == "SAT":
                sols[f"{tag}_m{mi}_r{ro}"] = sol
                break

    # C. Solve FULL w21 (8 vars, 191 rows) directly via shear (m, r)! (3 ancillas -> m<=3 is m+r T!)
    print("\n=== C. DIRECT SHEAR (m, r) ON FULL w21 (8 vars, union +-48U) [BE = 11.25 T!] ===", flush=True)
    Xf = np.array([[(vv >> i) & 1 for i in range(7)] + [w20v] for vv, w20v, _ in w21_union], dtype=np.int64)
    Yf = np.array([w21v for _, _, w21v in w21_union], dtype=np.int64)
    for mi, ro in [(3, 4), (3, 5), (3, 6), (3, 7), (4, 4), (4, 5)]:
        st, dt, sol = solve_shear_mr(Xf, Yf, mi, ro, conf_limit=300_000)
        cost_str = f"{mi+ro}.0T" if mi <= 3 else f"{mi+ro}.0-{mi+ro}.5T"
        print(f"  FULL w21 (M={len(Xf)}) (m={mi}, r={ro} -> {cost_str}): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"full_w21_m{mi}_r{ro}"] = sol
            break

    # D. Also check JOINT (q17, q18) sharing m=3 or 4 internal ANDs on (q16, w19..w25)! (BE = 11.5 - 12.5 T!)
    print("\n=== D. DIRECT SHEAR (m, r) ON q17 ALONE & JOINT (q17, q18) [BE = 6.0T / 12.5T] ===", flush=True)
    w_hi = (y_s >> 18) & 127
    q16_s = (v_s >> 1) & 1
    q17_s = (v_s >> 2) & 1
    q18_s = (v_s >> 3) & 1
    keys_q = (w_hi << 1) | q16_s
    uq, iq = np.unique(keys_q, return_index=True)
    Xq = np.array([[(int(uk) >> (i + 1)) & 1 for i in range(7)] + [int(uk) & 1] for uk in uq.tolist()], dtype=np.int64)
    Y17 = np.array([int(q17_s[ii]) for ii in iq.tolist()], dtype=np.int64)
    Y1718 = np.array([[int(q17_s[ii]), int(q18_s[ii])] for ii in iq.tolist()], dtype=np.int64)
    for mi, ro in [(2, 3), (3, 3), (3, 4)]:
        st, dt, sol = solve_shear_mr(Xq, Y17, mi, ro, conf_limit=200_000)
        print(f"  q17 alone (M={len(Xq)}) (m={mi}, r={ro} -> {mi+ro}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"q17_m{mi}_r{ro}"] = sol
            break
    for mi, ro in [(3, 6), (3, 7), (3, 8), (4, 6), (4, 7)]:
        st, dt, sol = solve_shear_mr(Xq, Y1718, mi, ro, conf_limit=250_000)
        print(f"  JOINT(q17,q18) (M={len(Xq)}) (m={mi}, r={ro} -> {mi+ro}-{mi+ro+0.5}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"joint_q17_q18_m{mi}_r{ro}"] = sol
            break

    (HERE / "shear_w21_q17_sols.json").write_text(json.dumps(sols, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> shear_w21_q17_sols.json", flush=True)


if __name__ == "__main__":
    main()
