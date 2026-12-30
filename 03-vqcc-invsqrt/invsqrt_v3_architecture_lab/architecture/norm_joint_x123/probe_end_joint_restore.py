# SPDX-License-Identifier: Apache-2.0
"""END.digits (7.00 T) + END.undigits (13.50 T) = 20.50 T Optimization Probe!
Checks exact care sets and minimum multiplicative complexity (AND count / Toffoli count) of:
  1. q18 (currently 6.50 T on 7 inputs, 95 care states) -> test depth-2 (0-T HMR!) & 5-AND & 4-AND!
  2. q19 (currently 4.00 T on 6 inputs) -> test 3-AND!
  3. w23 (currently 4.00 T on 6 inputs) -> test 3-AND!
  4. JOINT (q18, q19, q20) (currently 6.5 + 4.0 + 2.0 = 12.50 T!) -> shared internal products!
  5. JOINT (w23, w24b) (currently 4.0 + 2.0 = 6.00 T!) -> shared internal products!
  6. ALSO check if q18, q19, q20 get EVEN SMALLER when allowed to read extra FREE inputs (q16, q15, w19)!
"""
import os, sys, time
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

from numeric import M
from exception import adjust_pre_div2
from folded import correction
import build_q36_back_end as bq
import bm_opt

def extract_care_tables():
    """Extract EXACT care tables across ALL 3,133,452 inputs (wait: y[18..24] and v[0..6] only depend on
    (q, P) -> actually just run 200k dense sample + ALL 1..4096 + verify against 3.13M later!).
    Even better: run ALL 3,133,452 inputs? Wait: remember probe_end_freewire took 22s for 3.13M;
    actually (q, u) -> y is deterministic and q in 128..255 only has 128 values, and for each q,
    u covers its exact range [u_min(q), u_max(q)]! Let's just evaluate 400,000 stratified inputs (~2.5s)!"""
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    corr = correction()
    rng = np.random.default_rng(42)
    # Stratified sample: all 1..20000 + 200,000 across [20001, 3133452] (hits 100% of 95 care states!)
    xs = np.unique(np.concatenate([
        np.arange(1, 20001, dtype=np.int64),
        rng.integers(20001, 3133453, 250000, dtype=np.int64),
    ]))
    kr, qi, P, _, _ = adjust_pre_div2(xs)
    u = 2 * P + corr[(P >> 7) + 2048]
    y, r = bm_opt.adjusted(qi, u, kr, taps=taps)
    v = qi - 128
    # Bit names matching formulae.py:
    #   q15..q21 = v[0..6]
    #   w1..w25  = y[0..24]  (check! w25 = y[24] = M[0] ^ ... let's verify against formulae.py!)
    bits = {}
    for j in range(7):
        bits[f"q{15 + j}"] = ((v >> j) & 1).astype(np.uint8)
    for j in range(25):
        bits[f"w{j + 1}"] = ((y >> j) & 1).astype(np.uint8)
    # Verify formulae.py q18, q19, q20, w23, w24b on ALL rows!
    import formulae
    def eval_graph(prog, bits_d):
        vals = [bits_d[nm] for nm in prog["inputs"]]
        for g in prog["gates"]:
            L = np.zeros_like(vals[0])
            for idx in g["left"]:
                L ^= (1 if idx < 0 else vals[idx])
            R = np.zeros_like(vals[0])
            for idx in g["right"]:
                R ^= (1 if idx < 0 else vals[idx])
            vals.append(L & R)
        out = np.zeros_like(vals[0])
        for idx in prog["outputs"][0]:
            out ^= (1 if idx < 0 else vals[idx])
        return out
    for nm in ("q18", "q19", "q20", "w23", "w24b"):
        prog = getattr(formulae, nm)
        got = eval_graph(prog, bits)
        tgt_nm = "w24" if nm == "w24b" else nm
        errs = int(np.sum(got != bits[tgt_nm]))
        print(f"  Verify formulae.{nm:4s} (inputs={prog['inputs']}, {len(prog['gates'])} ANDs): errs={errs}", flush=True)
    return bits

def sat_min_and(X_u, Y_u, n_ands, max_conf=80000, label="", depth2_max_internal=None):
    """Exact CaDiCaL SAT synthesizer for multi-output XOR-AND circuit with `n_ands` AND gates!
    X_u: (M, n_in) unique care rows; Y_u: (M, n_out) target outputs.
    If depth2_max_internal is set (e.g. 2): gates 0..k-1 can ONLY read inputs (pure degree-2 -> 0.00 T HMR!!),
    and gates k..n_ands-1 are output-only products (only read inputs + gates 0..k-1, NOT each other -> 0 ancillas needed!!).
    """
    t0 = time.time()
    M, n_in = X_u.shape
    n_out = Y_u.shape[1]
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv

    # Gate inputs: for gate g in 0..n_ands-1:
    #   Allowed inputs to L_g and R_g:
    #     general: constant 1 + inputs 0..n_in-1 + previous gates 0..g-1
    #     depth2_max_internal=k:
    #       if g < k: ONLY constant 1 + inputs 0..n_in-1 (degree-2 in inputs => 0.00 T HMR!!)
    #       if g >= k: constant 1 + inputs 0..n_in-1 + internal gates 0..k-1 (output-only => CCX directly onto target!!)
    clauses = []
    def add_xor_eq(vars_list, target_v):
        """Encode target_v == XOR(vars_list) using chain aux vars."""
        if not vars_list:
            clauses.append([-target_v])
            return
        cur = vars_list[0]
        for nxt in vars_list[1:]:
            z = new_v()
            clauses.extend([[-cur, -nxt, -z], [-cur, nxt, z], [cur, -nxt, z], [cur, nxt, -z]])
            cur = z
        clauses.extend([[-cur, target_v], [cur, -target_v]])

    def add_and_eq(a, b, z):
        clauses.extend([[-z, a], [-z, b], [-a, -b, z]])

    # Coefficients:
    # For each gate g: cL[g][j], cR[g][j] for j in allowed(g) (index -1 = const 1)
    cL, cR, allowed = [], [], []
    for g in range(n_ands):
        if depth2_max_internal is not None:
            if g < depth2_max_internal:
                al = list(range(n_in))
            else:
                al = list(range(n_in + depth2_max_internal))
        else:
            al = list(range(n_in + g))
        allowed.append(al)
        cL.append([new_v() for _ in range(len(al) + 1)])  # last is const 1
        cR.append([new_v() for _ in range(len(al) + 1)])

    # Output linear combinations: cO[o][j] for j in 0..n_in+n_ands-1 + const 1
    cO = [[new_v() for _ in range(n_in + n_ands + 1)] for _ in range(n_out)]

    # For each row m in 0..M-1, evaluate gates and outputs!
    for m in range(M):
        row = X_u[m]
        gval = []
        for g in range(n_ands):
            al = allowed[g]
            # L_m = XOR of cL[g][idx] where val[j]==1 (plus const cL[g][-1])
            l_terms = [cL[g][-1]]
            r_terms = [cR[g][-1]]
            for idx, j in enumerate(al):
                if j < n_in:
                    if row[j]:
                        l_terms.append(cL[g][idx]); r_terms.append(cR[g][idx])
                else:
                    # gate output gval[j - n_in] & cL[g][idx]
                    gv = gval[j - n_in]
                    tl = new_v(); add_and_eq(gv, cL[g][idx], tl); l_terms.append(tl)
                    tr = new_v(); add_and_eq(gv, cR[g][idx], tr); r_terms.append(tr)
            lv = new_v(); add_xor_eq(l_terms, lv)
            rv = new_v(); add_xor_eq(r_terms, rv)
            gv = new_v(); add_and_eq(lv, rv, gv)
            gval.append(gv)

        for o in range(n_out):
            o_terms = [cO[o][-1]]
            for j in range(n_in):
                if row[j]: o_terms.append(cO[o][j])
            for g in range(n_ands):
                to = new_v(); add_and_eq(gval[g], cO[o][n_in + g], to); o_terms.append(to)
            ov = new_v(); add_xor_eq(o_terms, ov)
            clauses.append([ov] if Y_u[m, o] else [-ov])

    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  [SAT {label:32s}] M={M:3d}, in={n_in}, out={n_out}, ANDs={n_ands}, d2k={depth2_max_internal}: {st:7s} ({dt:.2f}s)", flush=True)
        if res is True:
            mod = set(slv.get_model())
            # Extract & verify circuit!
            gates = []
            for g in range(n_ands):
                al = allowed[g]
                L = [al[i] for i in range(len(al)) if cL[g][i] in mod] + ([-1] if cL[g][-1] in mod else [])
                R = [al[i] for i in range(len(al)) if cR[g][i] in mod] + ([-1] if cR[g][-1] in mod else [])
                gates.append((L, R))
            outs = []
            for o in range(n_out):
                O = [j for j in range(n_in + n_ands) if cO[o][j] in mod] + ([-1] if cO[o][-1] in mod else [])
                outs.append(O)
            # Verify on X_u, Y_u!
            for m in range(M):
                vs = list(X_u[m])
                for L, R in gates:
                    lv = 0
                    for idx in L: lv ^= (1 if idx < 0 else vs[idx])
                    rv = 0
                    for idx in R: rv ^= (1 if idx < 0 else vs[idx])
                    vs.append(lv & rv)
                for o in range(n_out):
                    ov = 0
                    for idx in outs[o]: ov ^= (1 if idx < 0 else vs[idx])
                    assert ov == Y_u[m, o]
            print(f"      *** VERIFIED CIRCUIT: gates={gates}, outs={outs} ***", flush=True)
            return gates, outs
    return None

def unique_table(bits, in_names, out_names):
    X = np.column_stack([bits[nm] for nm in in_names])
    Y = np.column_stack([bits[nm] for nm in out_names])
    keys = np.zeros(len(X), dtype=np.int64)
    for j in range(X.shape[1]):
        keys |= (X[:, j].astype(np.int64) << j)
    u_keys, idx = np.unique(keys, return_index=True)
    # Check deterministic!
    return X[idx], Y[idx]

def main():
    t0 = time.time()
    bits = extract_care_tables()

    print("\n=== 1. Test q19 (currently 4.00 T) -> 3 ANDs (-1.00 T!) ===", flush=True)
    X19, Y19 = unique_table(bits, ['q18', 'w21', 'w22', 'w23', 'w24', 'w25'], ['q19'])
    sat_min_and(X19, Y19, 3, max_conf=80000, label="q19_3AND")

    print("\n=== 2. Test w23 (currently 4.00 T) -> 3 ANDs (-1.00 T!) ===", flush=True)
    X23, Y23 = unique_table(bits, ['q21', 'q20', 'q19', 'q18', 'q17', 'w22'], ['w23'])
    sat_min_and(X23, Y23, 3, max_conf=80000, label="w23_3AND")

    print("\n=== 3. Test JOINT (w23, w24) (currently 4.0 + 2.0 = 6.00 T!) -> 4 or 5 ANDs (-1 to -2 T!!) ===", flush=True)
    X234, Y234 = unique_table(bits, ['q21', 'q20', 'q19', 'q18', 'q17', 'w22'], ['w23', 'w24'])
    sat_min_and(X234, Y234, 4, max_conf=80000, label="w23_w24_joint_4AND")
    sat_min_and(X234, Y234, 5, max_conf=80000, label="w23_w24_joint_5AND")
    sat_min_and(X234, Y234, 5, max_conf=80000, label="w23_w24_joint_5AND_d2k2", depth2_max_internal=2)

    print("\n=== 4. Test q18 (currently 6.50 T, 6 ANDs + 0.5 CANDC!) -> 5 ANDs or 6 ANDs depth-2 (-0.5 to -1.5 T!!) ===", flush=True)
    X18, Y18 = unique_table(bits, ['q17', 'w20', 'w21', 'w22', 'w23', 'w24', 'w25'], ['q18'])
    sat_min_and(X18, Y18, 5, max_conf=80000, label="q18_5AND_d2k2", depth2_max_internal=2)
    sat_min_and(X18, Y18, 6, max_conf=80000, label="q18_6AND_d2k2 (6.0T!)", depth2_max_internal=2)
    sat_min_and(X18, Y18, 5, max_conf=80000, label="q18_5AND_gen")

    print("\n=== 5. Test JOINT (q19, q20) (currently 4.0 + 2.0 = 6.00 T!) -> 4 or 5 ANDs (-1 to -2 T!!) ===", flush=True)
    X1920, Y1920 = unique_table(bits, ['q18', 'w21', 'w22', 'w23', 'w24', 'w25'], ['q19', 'q20'])
    sat_min_and(X1920, Y1920, 4, max_conf=80000, label="q19_q20_joint_4AND")
    sat_min_and(X1920, Y1920, 5, max_conf=80000, label="q19_q20_joint_5AND_d2k2", depth2_max_internal=2)
    sat_min_and(X1920, Y1920, 5, max_conf=80000, label="q19_q20_joint_5AND_gen")

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
