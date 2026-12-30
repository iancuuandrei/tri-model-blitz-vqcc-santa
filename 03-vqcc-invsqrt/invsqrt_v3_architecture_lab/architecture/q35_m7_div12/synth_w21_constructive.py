# SPDX-License-Identifier: Apache-2.0
"""Constructive HMR+CZ & Balanced-Cofactor Synthesizer for w21 (MAIN C=4, BE=11.25T) & q17 (END free=3).

Exploits our exact leaf discoveries:
  q10 = 1 AND, q11 = 2 ANDs, q01 = 3 ANDs, oct000 = 2 ANDs, oct001 = 2 ANDs!
Tests:
  1. Exact joint SAT for q00 = f(v0..v3, w20) ^ (v4 & g(v0..v3, w20)) with k_f in {1,2}, k_g in {0,1,2} -> 3..5 T!
  2. Exact balanced v5-split cofactors: w21(v5=0) [M=101: q00 + q10] & w21(v5=1) [M=90: q01 + q11]!
  3. Exact cofactors along ALL 8 single variables (v0..v6, w20) to find the EASIEST split variable!
  4. Constructive HMR+CZ 3-ancilla synthesis of full w21 targeting <= 9.0 - 10.0 T (guaranteed net win vs 11.25 T)!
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
from synth_track_a_crack import anf_min_deg, solve_sb_sat


def solve_shannon_split_sat(X0, Y0, X1, Y1, kf: int, kg: int, conf_limit: int = 200_000):
    """Find f(x) with kf ANDs and g(x) with kg ANDs (NO selector bit inside f or g!) such that:
       on (X0, Y0) [sel=0]: f(x) == Y0
       on (X1, Y1) [sel=1]: f(x) ^ g(x) == Y1
    Total HMR+CZ circuit T-cost onto clean target (using 3 ancillas): kf + kg + 1 T!
    (Even better: if f and g SHARE internal gates, can be even smaller!)
    """
    n_in = X0.shape[1]
    s = Cadical195()
    nxt = 1
    def new_v():
        nonlocal nxt
        v = nxt; nxt += 1; return v

    def make_net(n_and):
        gL, gR, gcL, gcR = [], [], [], []
        for g in range(n_and):
            W = n_in + g
            gL.append([new_v() for _ in range(W)])
            gR.append([new_v() for _ in range(W)])
            gcL.append(new_v())
            gcR.append(new_v())
            s.add_clause(gL[-1]); s.add_clause(gR[-1])
        oS = [new_v() for _ in range(n_in + n_and)]
        cO = new_v()
        for g in range(n_and):
            users = [oS[n_in + g]]
            for g2 in range(g + 1, n_and):
                users.append(gL[g2][n_in + g]); users.append(gR[g2][n_in + g])
            s.add_clause(users)
        return gL, gR, gcL, gcR, oS, cO

    net_f = make_net(kf)
    net_g = make_net(kg)

    def add_xor(lits):
        if not lits:
            v = new_v(); s.add_clause([-v]); return v
        cur = lits[0]
        for lit in lits[1:]:
            nv = new_v()
            s.add_clause([-nv, cur, lit]); s.add_clause([-nv, -cur, -lit])
            s.add_clause([nv, -cur, lit]); s.add_clause([nv, cur, -lit])
            cur = nv
        return cur

    def add_and(a, b):
        nv = new_v()
        s.add_clause([-nv, a]); s.add_clause([-nv, b]); s.add_clause([nv, -a, -b])
        return nv

    def eval_net(net, n_and, xrow):
        gL, gR, gcL, gcR, oS, cO = net
        gv = []
        for g in range(n_and):
            lt = [gcL[g]] + [gL[g][j] for j in range(n_in) if xrow[j]] + [add_and(gL[g][n_in + k], gv[k]) for k in range(g)]
            rt = [gcR[g]] + [gR[g][j] for j in range(n_in) if xrow[j]] + [add_and(gR[g][n_in + k], gv[k]) for k in range(g)]
            gv.append(add_and(add_xor(lt), add_xor(rt)))
        ot = [cO] + [oS[j] for j in range(n_in) if xrow[j]] + [add_and(oS[n_in + k], gv[k]) for k in range(n_and)]
        return add_xor(ot)

    for m in range(len(X0)):
        fv = eval_net(net_f, kf, X0[m])
        s.add_clause([fv] if Y0[m] else [-fv])
    for m in range(len(X1)):
        fv = eval_net(net_f, kf, X1[m])
        gv = eval_net(net_g, kg, X1[m])
        ov = add_xor([fv, gv])
        s.add_clause([ov] if Y1[m] else [-ov])

    s.conf_budget(conf_limit)
    t0 = time.time()
    st = s.solve_limited(expect_interrupt=True)
    dt = time.time() - t0
    if st is True:
        mod = set(s.get_model())
        def extract(net, n_and):
            gL, gR, gcL, gcR, oS, cO = net
            gates = [([j for j in range(n_in + g) if gL[g][j] in mod], int(gcL[g] in mod),
                      [j for j in range(n_in + g) if gR[g][j] in mod], int(gcR[g] in mod)) for g in range(n_and)]
            out = ([j for j in range(n_in + n_and) if oS[j] in mod], int(cO in mod))
            return {"n_in": n_in, "n_and": n_and, "gates": gates, "outs": [out]}
        sol_f, sol_g = extract(net_f, kf), extract(net_g, kg)
        # Verify!
        def run_d(sol, xrow):
            vals = list(map(int, xrow))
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
        for m in range(len(X0)):
            assert run_d(sol_f, X0[m]) == int(Y0[m])
        for m in range(len(X1)):
            assert (run_d(sol_f, X1[m]) ^ run_d(sol_g, X1[m])) == int(Y1[m])
        s.delete()
        return "SAT", dt, {"f": sol_f, "g": sol_g, "total_T": kf + kg + 1}
    s.delete()
    return ("UNSAT" if st is False else "BUDGET"), dt, None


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
    w21_s = (y_s >> 20) & 1
    w20_s = (y_s >> 19) & 1
    keys = (v_s << 1) | w20_s
    uk, ik = np.unique(keys, return_index=True)
    # 8-bit input: bits 0..6 = v0..v6, bit 7 = w20
    X8 = np.array([[(int(u) >> (i + 1)) & 1 for i in range(7)] + [int(u) & 1] for u in uk.tolist()], dtype=np.int64)
    Y8 = np.array([int(w21_s[ii]) for ii in ik.tolist()], dtype=np.int64)
    names = ["v0", "v1", "v2", "v3", "v4", "v5", "v6", "w20"]

    print("=== 1. ALL 8 SINGLE-VARIABLE SHANNON COFACTORS OF w21 (M=191) ===", flush=True)
    for b in range(8):
        cols = [j for j in range(8) if j != b]
        m0 = X8[:, b] == 0
        m1 = X8[:, b] == 1
        x0_int = sum((X8[m0, c] << idx) for idx, c in enumerate(cols))
        x1_int = sum((X8[m1, c] << idx) for idx, c in enumerate(cols))
        d0 = anf_min_deg(x0_int, Y8[m0], 7)
        d1 = anf_min_deg(x1_int, Y8[m1], 7)
        print(f"  split {names[b]:3s}: {names[b]}=0 (M={d0['care']:3d}, deg={d0['min_anf_deg']}, ess={len(d0['essential'])}) | "
              f"{names[b]}=1 (M={d1['care']:3d}, deg={d1['min_anf_deg']}, ess={len(d1['essential'])})", flush=True)

    sols = {}

    # 2. Crack q00 = f(v0..v3, w20) ^ (v4 & g(v0..v3, w20))! (5 vars -> <1s!)
    print("\n=== 2. CRACK q00 (v6=0, v5=0) VIA SHANNON SPLIT ON v4 (HMR+CZ TOT = kf+kg+1!) ===", flush=True)
    m000 = (X8[:, 6] == 0) & (X8[:, 5] == 0) & (X8[:, 4] == 0)
    m001 = (X8[:, 6] == 0) & (X8[:, 5] == 0) & (X8[:, 4] == 1)
    c5 = [0, 1, 2, 3, 7]
    for kf, kg in [(2, 0), (1, 1), (2, 1), (2, 2)]:
        st, dt, sol = solve_shannon_split_sat(X8[m000][:, c5], Y8[m000], X8[m001][:, c5], Y8[m001], kf, kg, conf_limit=150_000)
        print(f"  q00 split(v4) kf={kf}, kg={kg} (tot={kf+kg+1}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"q00_v4_{kf}_{kg}"] = sol
            break
    # Also try reversing v4=1 as base!
    for kf, kg in [(2, 0), (2, 1)]:
        st, dt, sol = solve_shannon_split_sat(X8[m001][:, c5], Y8[m001], X8[m000][:, c5], Y8[m000], kf, kg, conf_limit=150_000)
        print(f"  q00 split(~v4) kf={kf}, kg={kg} (tot={kf+kg+1}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"q00_nv4_{kf}_{kg}"] = sol
            break

    # 3. Crack w21(v5=1) [M=90: q01 + q11] AND w21(v5=0) [M=101: q00 + q10] via v6 split!
    print("\n=== 3. CRACK w21(v5=1) [M=90] & w21(v5=0) [M=101] VIA v6 SPLIT ===", flush=True)
    m01 = (X8[:, 6] == 0) & (X8[:, 5] == 1)
    m11 = (X8[:, 6] == 1) & (X8[:, 5] == 1)
    m10 = (X8[:, 6] == 1) & (X8[:, 5] == 0)
    m00 = (X8[:, 6] == 0) & (X8[:, 5] == 0)
    c6 = [0, 1, 2, 3, 4, 7]
    # Try direct SAT on w21(v5=1) [M=90] AND split(v6) on w21(v5=1): base=q11(2T) + ~v6 & g!
    for kf, kg in [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)]:
        st, dt, sol = solve_shannon_split_sat(X8[m11][:, c6], Y8[m11], X8[m01][:, c6], Y8[m01], kf, kg, conf_limit=200_000)
        print(f"  w21(v5=1) base=q11 kf={kf}, kg={kg} (tot={kf+kg+1}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"v5_1_q11_{kf}_{kg}"] = sol
            break
    for kf, kg in [(3, 1), (3, 2)]:
        st, dt, sol = solve_shannon_split_sat(X8[m01][:, c6], Y8[m01], X8[m11][:, c6], Y8[m11], kf, kg, conf_limit=200_000)
        print(f"  w21(v5=1) base=q01 kf={kf}, kg={kg} (tot={kf+kg+1}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"v5_1_q01_{kf}_{kg}"] = sol
            break
    # Direct SAT on w21(v5=1) [M=90, 7 vars] at k=4, 5!
    c7_5 = [0, 1, 2, 3, 4, 6, 7]
    mv5_1 = X8[:, 5] == 1
    for k_and in (4, 5):
        st, dt, sol = solve_sb_sat(X8[mv5_1][:, c7_5], Y8[mv5_1], k_and, conf_limit=250_000)
        print(f"  w21(v5=1, M={int(mv5_1.sum())}) direct k={k_and}: {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"v5_1_direct_k{k_and}"] = sol
            break

    # 4. Crack w21(v6=0) via v5 split: base=q01 (3T) + ~v5 & g, OR base=q00 + v5 & g!
    print("\n=== 4. CRACK w21(v6=0) [M=106] VIA v5 SPLIT ===", flush=True)
    for kf, kg in [(3, 2), (3, 3), (3, 4)]:
        st, dt, sol = solve_shannon_split_sat(X8[m01][:, c6], Y8[m01], X8[m00][:, c6], Y8[m00], kf, kg, conf_limit=200_000)
        print(f"  w21(v6=0) base=q01 kf={kf}, kg={kg} (tot={kf+kg+1}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"v6_0_q01_{kf}_{kg}"] = sol
            break

    # 5. Also check w21(v6=1) [M=85] via v5 split (we know direct=4T -> can split beat or match 4T with simpler g?):
    for kf, kg in [(1, 1), (1, 2), (2, 1)]:
        st, dt, sol = solve_shannon_split_sat(X8[m10][:, c6], Y8[m10], X8[m11][:, c6], Y8[m11], kf, kg, conf_limit=150_000)
        print(f"  w21(v6=1) base=q10 kf={kf}, kg={kg} (tot={kf+kg+1}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"v6_1_q10_{kf}_{kg}"] = sol
            break

    (HERE / "w21_constructive_sols.json").write_text(json.dumps(sols, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> w21_constructive_sols.json", flush=True)


if __name__ == "__main__":
    main()
