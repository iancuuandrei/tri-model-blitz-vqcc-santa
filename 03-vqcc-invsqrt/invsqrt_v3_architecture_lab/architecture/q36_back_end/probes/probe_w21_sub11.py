# SPDX-License-Identifier: Apache-2.0
"""Targeted synthesis probe for REAL Toffoli wins (< 11.25 T w21, 4-T SPEC[13], 4-T ROOT j=6+5):
  1. Test w21 = H1(x) ^ (~v6 & delta0(x)) AND w21 = H0(x) ^ (v6 & delta1(x)) AND global w21(3,4..6) / (4,3..5)
     with higher conflict budgets (150k-300k) + symmetry breaking!
  2. Test BM_HEAD SPEC[13] (m=7, currently 5.0 T: 3 hidden + 2 output) at 4.0 T (3+1 or 2+2)!
  3. Test ROOT j=6+j=5 (6-bit reversible map, 48 inputs, currently 5 T/dir = 10 T total) at 4 T/dir (-2.0 T)!
"""
import os, sys, time, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from pysat.solvers import Solver
from probe_w21_synth import get_w21_table, solve_k_and_sat
from probe_w21_smart import eval_sol

def check_spec13_m7():
    """Extract exact care set of SPEC[13] (rotate at t=13 in skip/reduced.py) and test 4-AND synthesis!"""
    print("=== 1. BM_HEAD SPEC[13] (currently 5.0 T) -> test 4.0 T (3+1, 2+2) ===", flush=True)
    # In skip/reduced.py: SPEC[13] = [13, 6, 13, 22, 26, 78, 55, 73, 2, 467, 316, 8, 208, 196]
    # Inputs to SPEC[13]: ins = v[2:7] + [reg[22]] = (v2, v3, v4, v5, v6, w21_comp) — 6 bits!
    # Let's evaluate exact SPEC[13] AND extract its EXACT care set over all 3.13M (or dense (q, U))!
    from reduced import SPEC
    from exception import adjust_pre_div2
    from folded import correction
    from idle import folded_bit
    g = SPEC[13]
    _, n, *z = g
    assert n == 6
    def eval_spec13(bits6):
        x = list(bits6)
        def par(mask):
            val = 0
            for j in range(len(x)):
                if (mask >> j) & 1: val ^= x[j]
            return val
        for i in range(3):
            x.append(par(z[2*i]) & par(z[2*i+1]))
        out = 0
        for i in range(z[6]):
            out ^= par(z[7+2*i]) & par(z[8+2*i])
        lin = z[-1]
        if lin >> len(x): out ^= 1
        for j in range(len(x)):
            if (lin >> j) & 1: out ^= x[j]
        return out

    # Extract reachable 6-bit inputs (v2, v3, v4, v5, v6, reg[22]) across all (q, U)!
    # Note: reg[22] at t=13 reverse is ~s12 (complemented? Let's verify directly by running K.Sim or exact formula!).
    # Wait: even simpler, check all (v in 0..127, U in [-524288, 524287]) -> which (v[2..6], s12) occur!
    # For fixed v, s12 takes {0}, {1}, or {0, 1}. From probe_w21 we already have all 191 (v, s11) -> s12!
    X8, y8, mp = get_w21_table()
    # At t=13 reverse, reg[22] = s12 (wait: in reduced.py line 60, reg[22] is flipped before w22 and flipped back;
    # actually in reduced.py, reg[22] holds ~s12 or s12! Let's check exact care set via actual Tape simulation on 10k x!).
    import invsqrt_fc_kit as K
    from core import Tape
    from reduced import prefix
    # Just enumerate all 64 inputs first, and ALSO check which of the 64 inputs actually occur!
    # Wait: v[2..6] has 32 values, s12 has 2 values -> at most 64 states! Check how many (v[2..6], s12) occur!
    seen6 = set()
    for row, s12 in zip(X8, y8):
        # row = [s11, v0, v1, v2, v3, v4, v5, v6]
        key = tuple(int(row[j]) for j in (3, 4, 5, 6, 7)) + (int(s12),)
        seen6.add(key)
    # Also check both polarities of s12 (since reg[22] might be ~s12):
    # Actually let's check directly from actual circuit!
    from oracle import config
    from build import make
    # Quick exact check: in reduced.py, reg[22] at rotate(t=13) is the old sign wire 22 (unchanged since post13).
    # In bm.py forward: after t=13, reg[22] = R13[22] = (R13 < 0) = 1 ^ s12!
    seen_inv = sorted({(k[0], k[1], k[2], k[3], k[4], 1 ^ k[5]) for k in seen6})
    X6 = np.array(seen_inv, dtype=np.uint8)
    y6 = np.array([eval_spec13(r) for r in seen_inv], dtype=np.uint8)
    print(f"  SPEC[13] care_states={len(X6)}/64, ones={int(y6.sum())}", flush=True)
    for ki, ko in [(3, 1), (2, 2)]:
        st, dt, sol = solve_k_and_sat(X6, y6, ki, ko, max_conf=150000)
        print(f"  SPEC[13] ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
        if sol:
            assert np.array_equal(eval_sol(X6, sol), y6)
            Path(__file__).with_name(f"spec13_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
            break

def check_w21_sub11():
    print("\n=== 2. Synthesize w21 < 11.25 T (H0, H0^H1, Q00, and direct w21) ===", flush=True)
    X, y, mp = get_w21_table()
    v6 = X[:, 7]; v5 = X[:, 6]
    m_h1 = (v6 == 1); m_h0 = (v6 == 0)
    m_q00 = (v6 == 0) & (v5 == 0); m_q01 = (v6 == 0) & (v5 == 1)

    # Load our already-found 5-T H1 (3+2) if present, else re-solve!
    p_h1 = Path(__file__).with_name("h1_sat_3_2.json")
    if p_h1.exists():
        sol_h1 = json.loads(p_h1.read_text())
        h1_all = eval_sol(X[:, :7], sol_h1)
        assert np.array_equal(h1_all[m_h1], y[m_h1])
        y_diff0 = y[m_h0] ^ h1_all[m_h0]
        print(f"  Loaded 5-T H1! Now testing H0^H1 (106 cares, 7 vars) for <= 5 T:", flush=True)
        for ki, ko in [(2, 2), (2, 3), (3, 2), (3, 3)]:
            st, dt, sol = solve_k_and_sat(X[m_h0, :7], y_diff0, ki, ko, max_conf=120000)
            print(f"    (H0^H1) ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
            if sol:
                assert np.array_equal(eval_sol(X[m_h0, :7], sol), y_diff0)
                Path(__file__).with_name(f"h0_xor_h1_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
                break

    # Test Q00 (57 cares, 6 vars) at (2,3)=5T and (3,2)=5T!
    print("  Testing Q00 (57 cares, 6 vars) at 5 T:", flush=True)
    for ki, ko in [(3, 2), (2, 3)]:
        st, dt, sol = solve_k_and_sat(X[m_q00, :6], y[m_q00], ki, ko, max_conf=80000)
        print(f"    Q00 ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
        if sol:
            assert np.array_equal(eval_sol(X[m_q00, :6], sol), y[m_q00])
            Path(__file__).with_name(f"q00_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
            break

    # Test H1 (85 cares, 7 vars) at 4 T with 250k conflicts (if H1=4 T, huge bonus!)
    print("  Testing H1 (85 cares, 7 vars) at 4 T (3+1, 2+2, 250k conf):", flush=True)
    for ki, ko in [(3, 1), (2, 2)]:
        st, dt, sol = solve_k_and_sat(X[m_h1, :7], y[m_h1], ki, ko, max_conf=250000)
        print(f"    H1 ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
        if sol:
            assert np.array_equal(eval_sol(X[m_h1, :7], sol), y[m_h1])
            Path(__file__).with_name(f"h1_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
            break

    # Test FULL w21 (191 cares, 8 vars) at (3, 5)=8 T, (3, 6)=9 T, (3, 7)=10 T with 200k conflicts!
    print("  Testing FULL w21 (191 cares, 8 vars) at 8, 9, 10 T (200k conf):", flush=True)
    for ki, ko in [(3, 5), (3, 6), (3, 7)]:
        st, dt, sol = solve_k_and_sat(X, y, ki, ko, max_conf=200000)
        print(f"    FULL w21 ({ki}+{ko}={ki+ko} T): {st} in {dt:.2f}s", flush=True)
        if sol:
            assert np.array_equal(eval_sol(X, sol), y)
            Path(__file__).with_name(f"w21_full_sat_{ki}_{ko}.json").write_text(json.dumps(sol, indent=2))
            break

def check_root_j6_j5_4and():
    """Test if ROOT j=6+j=5 (6-bit reversible map on 48 inputs 16..63) has a 4-AND XOR-AND circuit!
    Note: X16..X21 -> Y0..Y5; Y0,Y1 are linear, Y2 is deg-2, Y3,Y5 are deg-3, Y4 is deg-5!
    With 4 ANDs g0,g1,g2,g3: check if Y2,Y3,Y4,Y5 are ALL linear in (x0..x5, g0,g1,g2,g3)!!
    If SAT: compute g0..g3 (4 ANDs) into 4 clean wires (we have 9 free wires at ROOT!!),
    write Y0..Y5, and uncompute g0..g3? Wait: if Y is invertible, we can compute Y in-place or via 4-AND reversible gates!
    Even just checking whether 4 ANDs suffice for ALL 4 nonlinear outputs (Y2,Y3,Y4,Y5) simultaneously!
    """
    print("\n=== 3. ROOT j=6+j=5: Can 4 ANDs compute ALL 4 nonlinear outputs (Y2,Y3,Y4,Y5) simultaneously?! ===", flush=True)
    ns = np.arange(16, 64, dtype=np.int64)
    X6 = np.array([[(v >> b) & 1 for b in range(6)] for v in ns], dtype=np.uint8)
    import invsqrt_fc_kit as K, invsqrt_fc_arith as A
    c = K.Circ(22); c.cap = 36; c.free = list(range(35, 21, -1)); c.next = 36; c.tags = [(0, "ROOT", 22)]
    X = list(range(22)); W = lambda p: X[p + 6]
    c.cx(W(14), W(15)); c.x(W(15)); c.x(W(14))
    for j in (6, 5):
        tgt = [W(p) for p in range(2 * j, j + 10)]
        if j == 6:
            for t in tgt: c.x(t)
            A.add(c, [A.ONE, None, A.ONE], tgt)
            for t in tgt: c.x(t)
        else:
            sig = W(j + 10); cp = c.alloc(1)[0]; c.cx(sig, cp)
            qsrc = [W(j + 10 + k) for k in range(0, 6 - j)]
            A.frame(c, sig, tgt)
            for w in qsrc: c.x(w)
            A.add(c, [A.ONE, cp] + qsrc + [A.ONE], tgt)
            for w in qsrc: c.x(w)
            A.frame(c, sig, tgt); c.cx(sig, cp); c.free_([cp])
    sim = K.Sim(len(ns), 36); sim.set_word(range(16, 22), ns); sim.run(c.ops)
    Y = np.array([sim.q[16 + b] for b in range(6)], dtype=np.uint8).T

    # Check single-output MC of Y4 (deg 5 -> MC >= 4) and multi-output MC of (Y2,Y3,Y4,Y5) with 4 ANDs!
    M, n = X6.shape
    k_and = 4
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    clauses = []
    def add_xor(lhs, lits):
        cur = lits[0]
        for nxt in lits[1:]:
            z = new_v()
            clauses.append([-cur, -nxt, -z]); clauses.append([cur, nxt, -z])
            clauses.append([cur, -nxt, z]); clauses.append([-cur, nxt, z])
            cur = z
        clauses.append([-lhs, cur]); clauses.append([lhs, -cur])
    def add_and(z, a, b):
        clauses.append([-z, a]); clauses.append([-z, b]); clauses.append([-a, -b, z])

    cA = [[new_v() for _ in range(1 + n + i)] for i in range(k_and)]
    cB = [[new_v() for _ in range(1 + n + i)] for i in range(k_and)]
    out_ids = [2, 3, 4, 5]
    oL = [[new_v() for _ in range(1 + n + k_and)] for _ in out_ids]
    for m in range(M):
        gv = []
        for i in range(k_and):
            la = [cA[i][0]]; lb = [cB[i][0]]
            for j in range(n):
                if X6[m, j]: la.append(cA[i][1+j]); lb.append(cB[i][1+j])
            for p in range(i):
                za = new_v(); add_and(za, cA[i][1+n+p], gv[p]); la.append(za)
                zb = new_v(); add_and(zb, cB[i][1+n+p], gv[p]); lb.append(zb)
            va = new_v(); add_xor(va, la); vb = new_v(); add_xor(vb, lb)
            gi = new_v(); add_and(gi, va, vb); gv.append(gi)
        for oi, ycol in enumerate(out_ids):
            ol = [oL[oi][0]]
            for j in range(n):
                if X6[m, j]: ol.append(oL[oi][1+j])
            for p in range(k_and):
                zl = new_v(); add_and(zl, oL[oi][1+n+p], gv[p]); ol.append(zl)
            cur = ol[0]
            for nxt in ol[1:]:
                z = new_v()
                clauses.append([-cur, -nxt, -z]); clauses.append([cur, nxt, -z])
                clauses.append([cur, -nxt, z]); clauses.append([-cur, nxt, z])
                cur = z
            clauses.append([cur] if Y[m, ycol] else [-cur])

    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(200000)
        res = slv.solve_limited()
        st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  ROOT j=6+j=5 multi-output 4-AND: {st} in {time.time()-t0:.2f}s", flush=True)
        if res is True:
            mod = set(slv.get_model())
            def rd(vs): return [1 if v in mod else 0 for v in vs]
            sol = dict(cA=[rd(v) for v in cA], cB=[rd(v) for v in cB], oL=[rd(v) for v in oL])
            Path(__file__).with_name("root_j65_4and.json").write_text(json.dumps(sol, indent=2))

if __name__ == "__main__":
    check_spec13_m7()
    check_root_j6_j5_4and()
    check_w21_sub11()
