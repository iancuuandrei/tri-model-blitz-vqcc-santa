# SPDX-License-Identifier: Apache-2.0
"""Shannon decomposition & algebraic solver for:
  1. HEAD rev rot14 (5.0 T -> 4.0 T, -1.0 T!): decompose rot14(v[1..5], r22) = A(v) ^ r22 * B(v)
     and also test rot14 with exact SAT using symmetry breaking + known-degree constraints!
  2. HEAD rev w22 (6.0 T -> 5.0 T, -1.0 T!): decompose w22(v[0..5], w21) = A(v) ^ w21 * B(v)
     (ONLY 31 care rows for B(v)!!).
  3. END restore q18 (6.5 T -> 5.5 / 6.0 T): decompose q18 on every input variable to find
     minimum-complexity Shannon split!
"""
import sys, time
from pathlib import Path
from itertools import combinations
import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, min_quad_rank
from solve_rot14_gr5 import CNF, build_general_mc_sat, extract_solution, verify_solution


def min_deg(M, ones, xs, yt):
    n = len(xs)
    b = {}
    for d in range(n + 1):
        for comb in combinations(range(n), d):
            w = ones
            for i in comb: w &= xs[i]
            while w:
                p = w.bit_length() - 1
                if p not in b: b[p] = w; break
                w ^= b[p]
        z = yt
        for p in sorted(b.keys(), reverse=True):
            if (z >> p) & 1: z ^= b[p]
        if z == 0:
            return d
    return n + 1


def shannon_split(name, ins, y, split_idx):
    """Split f(x) = A(x') ^ x_s * B(x') on care set of ins -> y."""
    cv = care_bitvecs(ins, y)
    M, ones, xs, yt = cv
    n = len(xs)
    other = [i for i in range(n) if i != split_idx]
    # Build table mapping other-bit-tuple -> {0: y0, 1: y1}
    tab = {}
    for r in range(M):
        key = tuple((xs[i] >> r) & 1 for i in other)
        sb = (xs[split_idx] >> r) & 1
        yv = (yt >> r) & 1
        tab.setdefault(key, {})[sb] = yv
    # B(x') is defined wherever BOTH 0 and 1 are present!
    b_keys = [k for k, d in tab.items() if 0 in d and 1 in d]
    b_vals = [tab[k][0] ^ tab[k][1] for k in b_keys]
    a0_keys = [k for k, d in tab.items() if 0 in d]
    a0_vals = [tab[k][0] for k in a0_keys]
    a1_keys = [k for k, d in tab.items() if 1 in d]
    a1_vals = [tab[k][1] for k in a1_keys]

    def to_bv(keys, vals):
        m = len(keys)
        on = (1 << m) - 1
        x_bv = [0] * (n - 1)
        y_bv = 0
        for r, (k, v) in enumerate(zip(keys, vals)):
            for j in range(n - 1):
                if k[j]: x_bv[j] |= 1 << r
            if v: y_bv |= 1 << r
        return m, on, x_bv, y_bv

    mb, ob, xb, yb = to_bv(b_keys, b_vals)
    m0, o0, x0, y0 = to_bv(a0_keys, a0_vals)
    m1, o1, x1, y1 = to_bv(a1_keys, a1_vals)
    db = min_deg(mb, ob, xb, yb) if mb else 0
    d0 = min_deg(m0, o0, x0, y0) if m0 else 0
    d1 = min_deg(m1, o1, x1, y1) if m1 else 0
    print(f"  {name:18s} split var {split_idx}: A0(M={m0:2d},deg={d0}), A1(M={m1:2d},deg={d1}), B=A0^A1(M={mb:2d},deg={db},wt={sum(b_vals)}/{mb})", flush=True)
    return (m0, o0, x0, y0), (m1, o1, x1, y1), (mb, ob, xb, yb)


def solve_rot14_shannon(ins, y):
    """Test if rot14(v[1..5], r22) has a 4-AND circuit of the form:
      g0, g1, g2 on (v[1..5], r22) with output rank 1 -> i.e.,
      Case A: g0, g1, g2 on v[1..5] ONLY, then rot14 in quad_span(v[1..5], r22, g0, g1, g2) with rk=1!
      Notice in Case A: B(v) = rot14(v,0)^rot14(v,1) MUST be in lin_span(1, v, g0, g1, g2)!
      WAIT: What is MC(B) on 5-bit v[1..5] (M=24)?!
      Let's solve MC(B) for k=1,2,3 AND test SAT for rot14 with g0, g1, g2 on v[1..5] only!
      AND ALSO test SAT for rot14 with g0, g1 on v[1..5] only, g2 using r22!
    """
    cv = care_bitvecs(ins, y)
    M, ones, xs, yt = cv
    n = len(xs)
    xs_bits = [[(xs[i] >> r) & 1 for i in range(n)] for r in range(M)]
    y_bits = [(yt >> r) & 1 for r in range(M)]

    # Check Case A: g0, g1, g2 depend ONLY on v[1..5] (NOT r22, i.e., lx[t][5]=rx[t][5]=0 for t=0,1,2)
    # and g3 is arbitrary -> 4 ANDs total!
    for label, no_r22_gates in [
        ("rot14_4T_g012_pure_v", [0, 1, 2]),
        ("rot14_4T_g01_pure_v", [0, 1]),
        ("rot14_4T_g0_pure_v", [0]),
        ("rot14_4T_general", []),
    ]:
        def constr(cnf, vd, gates_v=no_r22_gates):
            for t in gates_v:
                cnf.add(-vd['lx'][t][5])
                cnf.add(-vd['rx'][t][5])
        t0 = time.time()
        cnf, vd = build_general_mc_sat(M, xs_bits, y_bits, n, 4, extra_constraints=constr)
        with Cadical195(bootstrap_with=cnf.cl) as s:
            s.conf_budget(200000)
            res = s.solve_limited()
            dt = time.time() - t0
            if res is True:
                mset = set(l for l in s.get_model() if l > 0)
                gates, out = extract_solution(mset, vd, n, 4)
                ok = verify_solution(gates, out, M, ones, xs, yt)
                print(f"  *** SAT!! {label} verified={ok} in {dt:.2f}s ***", flush=True)
                print(f"      gates={gates}\n      out={out}", flush=True)
                return gates, out
            elif res is False:
                print(f"  UNSAT: {label} in {dt:.2f}s", flush=True)
            else:
                print(f"  BUDGET(200k): {label} in {dt:.2f}s", flush=True)
    return None


def solve_5and_w22_shannon(name, ins, y, split_idx=6):
    """Test if w22 (or q18) has a 5-AND circuit where the first 2 or 3 gates do NOT use the split var!"""
    cv = care_bitvecs(ins, y)
    M, ones, xs, yt = cv
    n = len(xs)
    xs_bits = [[(xs[i] >> r) & 1 for i in range(n)] for r in range(M)]
    y_bits = [(yt >> r) & 1 for r in range(M)]

    for label, pure_gates in [
        (f"{name}_5T_g0123_pure", [0, 1, 2, 3]),
        (f"{name}_5T_g012_pure", [0, 1, 2]),
        (f"{name}_5T_g01_pure", [0, 1]),
        (f"{name}_5T_general", []),
    ]:
        def constr(cnf, vd, pg=pure_gates):
            for t in pg:
                cnf.add(-vd['lx'][t][split_idx])
                cnf.add(-vd['rx'][t][split_idx])
        t0 = time.time()
        cnf, vd = build_general_mc_sat(M, xs_bits, y_bits, n, 5, extra_constraints=constr)
        with Cadical195(bootstrap_with=cnf.cl) as s:
            s.conf_budget(200000)
            res = s.solve_limited()
            dt = time.time() - t0
            if res is True:
                mset = set(l for l in s.get_model() if l > 0)
                gates, out = extract_solution(mset, vd, n, 5)
                ok = verify_solution(gates, out, M, ones, xs, yt)
                print(f"  *** SAT!! {label} verified={ok} in {dt:.2f}s ***", flush=True)
                print(f"      gates={gates}\n      out={out}", flush=True)
                return gates, out
            elif res is False:
                print(f"  UNSAT: {label} in {dt:.2f}s", flush=True)
            else:
                print(f"  BUDGET(200k): {label} in {dt:.2f}s", flush=True)
    return None


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d; s13 = (R14 < 0).astype(np.int64)
    w25 = (h >> 3) & 1; w24 = (h >> 2) & 1; w23 = (h >> 1) & 1; w22 = h & 1
    w21 = 1 - s13
    R13_13 = (16384 + u13s) - (2 * h + 1) * d * 2 - (1 - 2 * s13) * d
    w20 = 1 - (R13_13 < 0).astype(np.int64)

    ins_rot14 = vbits[1:] + [(R15 >> 8) & 1]
    y_rot14 = s14 ^ s15
    ins_w22 = [vbits[5], vbits[4], vbits[3], vbits[2], vbits[1], vbits[0], w21]
    ins_q18 = [vbits[1], w20, w21, w22, w23, w24, w25]

    print("=== 1. Shannon decompositions ===", flush=True)
    for i in range(6):
        shannon_split("rot14", ins_rot14, y_rot14, i)
    print("", flush=True)
    for i in range(7):
        shannon_split("w22", ins_w22, w22, i)
    print("", flush=True)
    for i in range(7):
        shannon_split("q18", ins_q18, vbits[2], i)

    print("\n=== 2. Targeted Shannon-guided SAT for rot14 (4.0 T!) ===", flush=True)
    solve_rot14_shannon(ins_rot14, y_rot14)

    print("\n=== 3. Targeted Shannon-guided SAT for w22 (5.0 T!) ===", flush=True)
    solve_5and_w22_shannon("w22", ins_w22, w22, split_idx=6)

    print("\n=== 4. Targeted Shannon-guided SAT for q18 (5.0 / 5.5 T!) ===", flush=True)
    solve_5and_w22_shannon("q18", ins_q18, vbits[2], split_idx=1)


if __name__ == "__main__":
    main()
