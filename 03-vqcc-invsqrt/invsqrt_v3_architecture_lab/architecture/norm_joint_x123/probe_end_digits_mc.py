# SPDX-License-Identifier: Apache-2.0
"""Exact minimum algebraic degree AND exact CaDiCaL SAT Multiplicative Complexity (MC) /
ZERO-CANDC depth-2 circuit synthesis for END digit functions:
  - w23 (currently 4.00 T on 6 inputs, <= 64 care states -> target: 3.00 T, -1.00 T!!)
  - q19 (currently 4.00 T on 6 inputs, <= 64 care states -> target: 3.00 T, -1.00 T!!)
  - q18 (currently 6.50 T on 7 inputs, 95 care states -> target: <= 5.50 / 6.00 T, -0.50 to -1.50 T!!)
  - w22 (currently 6.00 T on 7 inputs -> target: 5.00 T, -1.00 T!!)
"""
import os, sys, time, itertools, json
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np
from pysat.solvers import Solver

ARCH = Path(__file__).resolve().parent.parent
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
for _p in (str(BACKEND), str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import formulae, bm_opt, build_q36_back_end as bq
from exception import adjust_pre_div2
from folded import correction

def pack(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")

def min_deg(X, y_vec):
    K, d = X.shape
    tpk = pack(y_vec)
    ONE = (1 << K) - 1
    xpk = [pack(X[:, j]) for j in range(d)]
    cols = [ONE]
    for deg in range(1, d + 1):
        for comb in itertools.combinations(range(d), deg):
            w = ONE
            for j in comb: w &= xpk[j]
            cols.append(w)
        bas = {}
        for w in cols:
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = w; break
                w ^= bas[p]
        z = tpk
        while z:
            p = z.bit_length() - 1
            if p not in bas: break
            z ^= bas[p]
        if z == 0:
            return deg, len(bas), len(cols)
    return 99, 0, 0

def sat_mc_dag(X, y_vec, G, allowed_deps=None, max_conf=200000):
    """Exact CaDiCaL SAT encoder for a G-gate XOR-AND DAG computing y_vec on ALL K rows of X!
    Each gate g in 0..G-1 computes:
      a_g = L_g(1, x_0..x_{d-1}, m_0..m_{g-1}) & R_g(1, x_0..x_{d-1}, m_0..m_{g-1})
    where `allowed_deps[g]` optionally restricts which previous gates m_j (j < g) gate g may read!
    Output: y = Out(1, x_0..x_{d-1}, m_0..m_{G-1}).
    """
    K, d = X.shape
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    clauses = []

    def add_xor(lits, out_v):
        """Encode out_v == XOR(lits) using Tseitin chain."""
        if not lits:
            clauses.append([-out_v]); return
        if len(lits) == 1:
            clauses.append([-lits[0], out_v]); clauses.append([lits[0], -out_v]); return
        cur = lits[0]
        for x in lits[1:-1]:
            nx = new_v()
            clauses.extend([[-cur, -x, -nx], [-cur, x, nx], [cur, -x, nx], [cur, x, -nx]])
            cur = nx
        last = lits[-1]
        clauses.extend([[-cur, -last, -out_v], [-cur, last, out_v], [cur, -last, out_v], [cur, last, -out_v]])

    # Selector variables for L_g, R_g, and Out:
    # Input indices: 0 = const 1, 1..d = x_0..x_{d-1}, d+1..d+G = m_0..m_{G-1}
    sel_L = []
    sel_R = []
    for g in range(G):
        deps = range(g) if allowed_deps is None else allowed_deps[g]
        idxs = [0] + list(range(1, d + 1)) + [d + 1 + j for j in deps]
        sel_L.append({i: new_v() for i in idxs})
        sel_R.append({i: new_v() for i in idxs})
    sel_O = {i: new_v() for i in range(1 + d + G)}

    # For every care state k in 0..K-1, evaluate m[k][g] and enforce out[k] == y_vec[k]!
    for k in range(K):
        vals = {0: True}
        for j in range(d): vals[1 + j] = bool(X[k, j])
        for g in range(G):
            l_terms = []
            for i, sv in sel_L[g].items():
                v = vals[i]
                if v is True: l_terms.append(sv)
                elif v is False: continue
                else:
                    pv = new_v()
                    clauses.extend([[-pv, sv], [-pv, v], [-sv, -v, pv]])
                    l_terms.append(pv)
            lv = new_v()
            add_xor(l_terms, lv)
            r_terms = []
            for i, sv in sel_R[g].items():
                v = vals[i]
                if v is True: r_terms.append(sv)
                elif v is False: continue
                else:
                    pv = new_v()
                    clauses.extend([[-pv, sv], [-pv, v], [-sv, -v, pv]])
                    r_terms.append(pv)
            rv = new_v()
            add_xor(r_terms, rv)
            mv = new_v()
            clauses.extend([[-mv, lv], [-mv, rv], [-lv, -rv, mv]])
            vals[d + 1 + g] = mv
        # Output == y_vec[k]
        o_terms = []
        for i, sv in sel_O.items():
            v = vals[i]
            if v is True: o_terms.append(sv)
            elif v is False: continue
            else:
                pv = new_v()
                clauses.extend([[-pv, sv], [-pv, v], [-sv, -v, pv]])
                o_terms.append(pv)
        ov = new_v()
        add_xor(o_terms, ov)
        clauses.append([ov] if y_vec[k] else [-ov])

    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        if res is True:
            mod = set(slv.get_model())
            gates = []
            for g in range(G):
                L = [i for i, sv in sel_L[g].items() if sv in mod]
                R = [i for i, sv in sel_R[g].items() if sv in mod]
                gates.append((L, R))
            out = [i for i, sv in sel_O.items() if sv in mod]
            return "SAT", (gates, out)
        elif res is False:
            return "UNSAT", None
        else:
            return "TIMEOUT", None

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    x = np.arange(1, 3133453, dtype=np.int64)
    k_r, q, P, D_in, k_orig = adjust_pre_div2(x)
    corr = correction()
    u = 2 * P + corr[(P >> 7) + 2048]
    y, r = bm_opt.adjusted(q, u, k_r, taps=taps)
    v = q - 128

    X_d = {f"w{j+1}": ((y >> j) & 1).astype(np.uint8) for j in range(25)}
    for j in range(7): X_d[f"q{15+j}"] = ((v >> j) & 1).astype(np.uint8)
    X_d["r0"] = (r & 1).astype(np.uint8); X_d["r1"] = ((r >> 1) & 1).astype(np.uint8)

    tables = {}
    print("=== 1. Exact care-state counts & minimum algebraic degrees ===", flush=True)
    for nm, tgt in [("w23", "w23"), ("w24b", "w24"), ("q18", "q18"), ("q19", "q19"), ("q20", "q20"), ("w22", "w22")]:
        prog = getattr(formulae, nm)
        ins = list(prog["inputs"])
        code = np.zeros(len(x), dtype=np.int64)
        for idx, cnm in enumerate(ins): code |= X_d[cnm].astype(np.int64) << idx
        u_c, inv = np.unique(code, return_index=True)
        Xm = np.column_stack([X_d[cnm][inv] for cnm in ins])
        ym = X_d[tgt][inv]
        md, rk, nc = min_deg(Xm, ym)
        ng = len(prog["gates"])
        tables[nm] = (ins, Xm, ym)
        print(f"  {nm:5s} (d={len(ins)}, states={len(u_c):3d}, cur_gates={ng}): min_alg_deg = {md} (rk={rk}/{nc})", flush=True)

    print(f"\n=== 2. Exact SAT MC tests (CaDiCaL, budget=150k conf each) ({time.time()-t0:.1f}s) ===", flush=True)
    # Test w23 (cur 4 -> try 3!), q19 (cur 4 -> try 3!), w24b (cur 2 -> try 1!), q20 (cur 2 -> try 1!):
    for nm, G_try in [("w24b", 1), ("q20", 1), ("w23", 3), ("q19", 3)]:
        ins, Xm, ym = tables[nm]
        ts = time.time()
        st, sol = sat_mc_dag(Xm, ym, G_try, max_conf=150000)
        print(f"  {nm:5s} G={G_try}: {st} ({time.time()-ts:.2f}s)", flush=True)
        if st == "SAT":
            print(f"    *** JACKPOT {nm} G={G_try}!! sol={sol} ***", flush=True)
            Path(f"architecture/norm_joint_x123/sat_{nm}_g{G_try}.json").write_text(json.dumps(dict(inputs=ins, gates=sol[0], out=sol[1]), indent=2) + "\n")

    # Test q18 (cur 6.50 T with 3 internal + 3 output + 0.50 CANDC):
    #   (A) ZERO-CANDC 6.00 T (-0.50 T!!): 2 depth-1 internal (m0(x), m1(x)) + 1 depth-2 internal (m2(x, m1)) + 3 output (x, m1, m0^m2)!!
    #       Notice allowed_deps for ZERO-CANDC 6.00 T:
    #         g0 (m0): deps=[]
    #         g1 (m1): deps=[]
    #         g2 (m2): deps=[1]        (reads x and m1 ONLY -> overwrites a = m0 ^ m2 -> HMR(a) = 0 T, HMR(b=m1) = 0 T!!)
    #         g3, g4, g5 (outputs): deps=[0, 1, 2] (Wait: if outputs read m0 ^ m2 as a single wire, g3..g5 only read [1, 2] or [0,1,2] if m0+m2 combined!)
    #       Even cleaner first: test general depth-2 (g0,g1: [], g2: [0,1], g3..g5: [0,1,2]) AND strict 2-ancilla ZERO-CANDC!
    #   (B) 5-gate general MC(q18) <= 5 (if SAT -> 5.00 or 5.50 T, -1.00 to -1.50 T!!)!
    ins18, X18, y18 = tables["q18"]
    for label, G_try, deps in [
        ("q18_5gates_general", 5, None),
        ("q18_5gates_zeroCANDC_2int", 5, [[], [0], [0, 1], [0, 1], [0, 1]]),
        ("q18_6gates_zeroCANDC_m0m1_indep", 6, [[], [], [1], [1, 2], [1, 2], [1, 2]]),
        ("q18_6gates_zeroCANDC_2int_4out", 6, [[], [0], [0, 1], [0, 1], [0, 1], [0, 1]]),
    ]:
        ts = time.time()
        st, sol = sat_mc_dag(X18, y18, G_try, allowed_deps=deps, max_conf=250000)
        print(f"  {label:35s} (G={G_try}): {st} ({time.time()-ts:.2f}s)", flush=True)
        if st == "SAT":
            print(f"    *** JACKPOT {label}!! sol={sol} ***", flush=True)
            Path(f"architecture/norm_joint_x123/sat_{label}.json").write_text(json.dumps(dict(inputs=ins18, gates=sol[0], out=sol[1]), indent=2) + "\n")

    print(f"\nDone in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
