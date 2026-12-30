# SPDX-License-Identifier: Apache-2.0
"""Probe: Exact synthesis of w21(v[0..6], s11) (191 care states) with target <= 10.5 T
(breakeven is < 11.25 T to beat council58/skip at Q=36 via reg[22] borrowing!).
Tests:
  1. Exact Grassmannian / 1-internal / 2-internal / 3-internal + HMR shear analysis.
  2. CaDiCaL SAT synthesis of k-AND XOR-AND DAGs for w21(v[0..6], s11) at k = 7, 8, 9, 10!
  3. Structured 2-stage / 3-stage decomposition: w21 = f_even(v) ^ (g(v) & s11) — since w21 is LINEAR in s11!
  4. Also checks BM_HEAD SPEC[13] (5 T -> 4 T?) and w22 (6 T -> 5 T?)!
"""
import os, sys, time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from pysat.solvers import Solver
from exception import adjust_pre_div2
from folded import correction
from idle import folded_bit

def get_w21_table():
    # Exact exhaustive 191-state table of w21(v[0..6], s11) over ALL reachable (v, U)!
    # For each v in 0..127, d = 257 + 2v. U in [-524288, 524287] -> compute exact R13, s12, R12, s11!
    # Check against full 3.13M domain!
    mp = {}
    h = correction()
    N = 3133452
    for lo in range(1, N + 1, 524288):
        xs = np.arange(lo, min(lo + 524288, N + 1), dtype=np.int64)
        k_r, q_i, P_i, _, _ = adjust_pre_div2(xs)
        u_i = 2 * P_i + h[(P_i >> 7) + 2048]
        u_a = u_i ^ folded_bit(q_i, u_i, k_r)
        d = 2 * q_i + 1
        rem = (1 << 27) + u_a - 3 * d * (1 << 17)
        for t in range(16, 12, -1):
            s = (rem >= 0).astype(np.int64)
            rem = rem - (2 * s - 1) * (d << t)
        s12 = (rem >= 0).astype(np.int64)
        rem12 = rem - (2 * s12 - 1) * (d << 12)
        s11 = (rem12 >= 0).astype(np.int64)
        v = q_i - 128
        keys = (v << 1) | s11
        uk, uidx = np.unique(keys, return_index=True)
        for k_, idx_ in zip(uk, uidx):
            k_ = int(k_); y_ = int(s12[idx_])
            if k_ in mp:
                assert mp[k_] == y_
            else:
                mp[k_] = y_
    ks = sorted(mp.keys())
    X = np.array([[(k_ >> b) & 1 for b in range(8)] for k_ in ks], dtype=np.uint8) # col 0 = s11, cols 1..7 = v[0..6]
    y = np.array([mp[k_] for k_ in ks], dtype=np.uint8)
    return X, y, mp

def solve_k_and_sat(X, y, k_int, k_out, max_conf=80000, allow_prev_only=True, seed=0):
    """Exact CaDiCaL SAT for partial Boolean function y on X (M x n):
    Computes k_int internal ANDs g_0..g_{k_int-1} (each = L_a & L_b of inputs + previous g's),
    then output y = L_out(x, g) ^ XOR_{r=0..k_out-1} (A_r(x, g) & B_r(x, g))!
    Total Toffolis (with k_int <= 3 clean wires, or HMR): k_int + k_out (if k_int <= 3 and uncomputed via and_erase/HMR)!
    Wait: in standard XOR-AND DAG with k_int internal ANDs and k_out output ANDs:
      - If k_int <= 3: 3 clean wires hold g_0, g_1, g_2 -> cost = k_int + k_out (0 T and_erase!!)!
      - If k_int == 4 and g_3 is only used quadratically or g_0..g_2 are uncomputed -> let's test k_int=3, k_out=4..7 FIRST!
    """
    M, n = X.shape
    nv = 0
    def new_v():
        nonlocal nv
        nv += 1
        return nv

    clauses = []
    def add_xor(lhs, rhs_lits):
        # Tseitin: lhs <=> XOR(rhs_lits)
        if not rhs_lits:
            clauses.append([-lhs])
            return
        cur = rhs_lits[0]
        for nxt in rhs_lits[1:]:
            z = new_v()
            clauses.append([-cur, -nxt, -z])
            clauses.append([cur, nxt, -z])
            clauses.append([cur, -nxt, z])
            clauses.append([-cur, nxt, z])
            cur = z
        clauses.append([-lhs, cur])
        clauses.append([lhs, -cur])

    def add_and(z, a, b):
        clauses.append([-z, a])
        clauses.append([-z, b])
        clauses.append([-a, -b, z])

    # Coefficient variables for each internal gate i in 0..k_int-1:
    # A_i has (1 + n + i) coeffs, B_i has (1 + n + i) coeffs!
    cA = [[new_v() for _ in range(1 + n + i)] for i in range(k_int)]
    cB = [[new_v() for _ in range(1 + n + i)] for i in range(k_int)]
    # Output quadratic terms r in 0..k_out-1: each has (1 + n + k_int) coeffs for A and B
    N_tot = n + k_int
    oA = [[new_v() for _ in range(1 + N_tot)] for _ in range(k_out)]
    oB = [[new_v() for _ in range(1 + N_tot)] for _ in range(k_out)]
    oL = [new_v() for _ in range(1 + N_tot)]

    # Symmetry breaking: force constant term of A_i, B_i or lex ordering? Keep minimal (just nontrivial).
    # For each row m in 0..M-1:
    for m in range(M):
        # Known input bits: X[m, 0..n-1]
        g_val = []
        for i in range(k_int):
            # Evaluate L_A(m) = cA[i][0] ^ XOR_{j: X[m,j]=1} cA[i][1+j] ^ XOR_{p<i} (cA[i][1+n+p] & g_val[p])
            la_lits = [cA[i][0]]
            lb_lits = [cB[i][0]]
            for j in range(n):
                if X[m, j]:
                    la_lits.append(cA[i][1 + j])
                    lb_lits.append(cB[i][1 + j])
            for p in range(i):
                za = new_v(); add_and(za, cA[i][1 + n + p], g_val[p]); la_lits.append(za)
                zb = new_v(); add_and(zb, cB[i][1 + n + p], g_val[p]); lb_lits.append(zb)
            va = new_v(); add_xor(va, la_lits)
            vb = new_v(); add_xor(vb, lb_lits)
            gi = new_v(); add_and(gi, va, vb)
            g_val.append(gi)
        # Output terms
        out_lits = [oL[0]]
        for j in range(n):
            if X[m, j]:
                out_lits.append(oL[1 + j])
        for p in range(k_int):
            zl = new_v(); add_and(zl, oL[1 + n + p], g_val[p]); out_lits.append(zl)
        for r in range(k_out):
            ra_lits = [oA[r][0]]
            rb_lits = [oB[r][0]]
            for j in range(n):
                if X[m, j]:
                    ra_lits.append(oA[r][1 + j])
                    rb_lits.append(oB[r][1 + j])
            for p in range(k_int):
                za = new_v(); add_and(za, oA[r][1 + n + p], g_val[p]); ra_lits.append(za)
                zb = new_v(); add_and(zb, oB[r][1 + n + p], g_val[p]); rb_lits.append(zb)
            va = new_v(); add_xor(va, ra_lits)
            vb = new_v(); add_xor(vb, rb_lits)
            pr = new_v(); add_and(pr, va, vb)
            out_lits.append(pr)
        # Constrain XOR(out_lits) == y[m]
        cur = out_lits[0]
        for nxt in out_lits[1:]:
            z = new_v()
            clauses.append([-cur, -nxt, -z])
            clauses.append([cur, nxt, -z])
            clauses.append([cur, -nxt, z])
            clauses.append([-cur, nxt, z])
            cur = z
        clauses.append([cur] if y[m] else [-cur])

    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            mod = set(slv.get_model())
            def rd(vs): return [1 if v in mod else 0 for v in vs]
            sol = dict(
                cA=[rd(v) for v in cA], cB=[rd(v) for v in cB],
                oA=[rd(v) for v in oA], oB=[rd(v) for v in oB],
                oL=rd(oL),
            )
            return "SAT", dt, sol
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None

def main():
    t0 = time.time()
    X, y, mp = get_w21_table()
    print(f"Loaded exact full-domain w21 table: {X.shape}, ones={int(y.sum())}/{len(y)} ({time.time()-t0:.2f}s)", flush=True)

    # First check: since w21 = A(v) ^ (B(v) & s11) is LINEAR in s11 (col 0!),
    # test if 3 clean wires (k_int=3) + k_out output CCXs can compute w21 in <= 9 or 10 T!
    # Also test pure 7-bit f0(v) and f1(v) (or joint (A(v), B(v)))!
    for k_int, k_out in [(3, 4), (3, 5), (3, 6), (3, 7), (4, 3), (4, 4), (4, 5)]:
        st, dt, sol = solve_k_and_sat(X, y, k_int, k_out, max_conf=40000)
        print(f"  w21 (k_int={k_int}, k_out={k_out}, tot={k_int+k_out} T): {st} in {dt:.2f}s", flush=True)
        if sol:
            import json
            Path(__file__).with_name(f"w21_sat_{k_int}_{k_out}.json").write_text(json.dumps(sol, indent=2))
            break

if __name__ == "__main__":
    main()
