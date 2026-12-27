# SPDX-License-Identifier: Apache-2.0
"""Q3: the Chien/Forney scan (44,031 T in #47): what is free, what is forced, what a parity lane is worth.

1. Phase convention: popcount(e & M) mod 2 = Tr(e * D(M)) for a fixed GF(2)-linear bijection D (dual basis).
2. Mask gauge: a syndrome-linear phase Tr(sum_r c_r S_r) changes the mask by a word of the 70-dimensional
   evaluation code; it can zero the mask on ANY 70 positions and on no more.  4095 -> 4026 scanned points
   (the last gauge coefficient is spent on a pivot in #47).
3. Zero tests cannot share first-layer products: the value maps of any <= 36 positions are jointly surjective.
4. Parity relations on Tr(D(x)^3) (the #47 trick, re-implemented from trace_plan.py, Apache-2.0):
   number of checks as a function of the number of accumulator lanes, and the price of a lane.
5. Classical folding / mean T: only all-zero masks are skippable.

Run:  python -I -B s5_scan.py [seed]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc
from fable_common import EXP, LOG, ORDER, inv, mul, trace

import random

N_SYN, T_ERR = 70, 35
PER_QUBIT_T = 734.3


def parity(x):
    return bin(x).count("1") & 1


def dual_map():
    sig = {}
    for d in range(4096):
        s = 0
        for i in range(12):
            s |= trace(mul(1 << i, d)) << i
        sig[s] = d
    dual = [sig[1 << j] for j in range(12)]

    def D(m):
        v = 0
        for j in range(12):
            if m >> j & 1:
                v ^= dual[j]
        return v
    return D


def solve(A, rhs):
    """Gauss-Jordan over GF(2^12); A square, returns x with A x = rhs."""
    n = len(A)
    M = [row[:] + [rhs[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col])
        M[col], M[piv] = M[piv], M[col]
        pv = inv(M[col][col])
        M[col] = [mul(v, pv) for v in M[col]]
        for r in range(n):
            if r != col and M[r][col]:
                f = M[r][col]
                rowc = M[col]
                M[r] = [a ^ mul(f, b) for a, b in zip(M[r], rowc)]
    return [M[i][n] for i in range(n)]


# ---- port of trace_plan.py (public parity checks on Tr(D(x)^3)) --------------------------------
def affine_basis():
    span = {0}
    basis = []

    def extend(x):
        nonlocal span
        if x not in span:
            basis.append(x)
            span |= {z ^ x for z in span}
    for size in (4, 64):
        t = 1
        for i in range(4095):
            if i % (4095 // (size - 1)) == 0:
                extend(t)
            t = mul(t, 2)
        assert len(span) == size
    for i in range(12):
        extend(1 << i)
    assert len(basis) == 12 and len(span) == 4096
    return tuple(basis)


def points(basis):
    seq = [0]
    for v in basis:
        seq.extend([v ^ x for x in seq])
    return tuple(seq)


def column(x, top=105):
    v, y = 1, 1
    for i in range(1, top + 1):
        y = mul(y, x)
        v |= y << (12 * i)
    return v


def minimal_relations(pts, top=105):
    piv = {}
    out = []
    for x, point in enumerate(pts):
        r, c = column(point, top), 1 << x
        while r:
            j = r.bit_length() - 1
            if j not in piv:
                piv[j] = (r, c)
                break
            u, v = piv[j]
            if (v & -v) < (c & -c):
                piv[j] = (r, c)
                r, c, u, v = u, v, r, c
            r ^= u
            c ^= v
        else:
            out.append(c)
    return out, len(piv)


def plan(relations, stop, lanes):
    end = [-1] * lanes
    checks = 0
    for c in relations:
        low = (c & -c).bit_length() - 1
        high = c.bit_length() - 1
        slot = max((i for i in range(lanes) if end[i] < low), key=end.__getitem__, default=-1)
        if slot < 0:
            continue
        end[slot] = high
        checks += 1
    return checks


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    rng = random.Random(seed)
    res = {}

    # ---- 1. phase convention
    D = dual_map()
    for _ in range(20000):
        e, m = rng.randrange(4096), rng.randrange(4096)
        assert parity(e & m) == trace(mul(e, D(m)))
    print("== 1. popcount(e & M) mod 2 = Tr(e * D(M)) with D a fixed linear bijection: 20,000 random pairs OK")

    # ---- 2. mask gauge
    print("\n== 2. syndrome-linear mask gauge")
    for label, J in (("positions 0..69", list(range(70))), ("random 70 positions", rng.sample(range(ORDER), 70))):
        masks = [D(rng.randrange(4096)) for _ in range(ORDER)]          # trace-form masks M~_j
        A = [[EXP[(j * r) % ORDER] for r in range(1, N_SYN + 1)] for j in J]   # X_j^r, X_j = alpha^j
        c = solve(A, [masks[j] for j in J])
        gauged = lambda j: masks[j] ^ fc_eval(c, j)
        assert all(gauged(j) == 0 for j in J)
        ok = 0
        for _ in range(200):
            pos = rng.sample(range(ORDER), T_ERR)
            vals = [rng.randrange(1, 4096) for _ in pos]
            want = 0
            got = 0
            S = [0] * (N_SYN + 1)
            for p, e in zip(pos, vals):
                want ^= trace(mul(e, masks[p]))
                got ^= trace(mul(e, gauged(p)))
                for r in range(1, N_SYN + 1):
                    S[r] ^= mul(e, EXP[(p * r) % ORDER])
            lin = 0
            for r in range(1, N_SYN + 1):
                lin ^= trace(mul(c[r - 1], S[r]))
            ok += want == (got ^ lin)
        assert ok == 200
        print(f"   {label}: gauge solves (70x70 invertible), mask is zero on all 70 chosen positions,"
              f" phase preserved on 200 random weight-35 errors")
    print("   the gauge space is the F-span of 70 parity-check rows = 840 bits: exactly 70 positions, never more.")
    res["gauge_positions"] = 70

    # ---- 3. independence of zero tests
    indep = 0
    for _ in range(40):
        pts = rng.sample(range(1, 4096), 36)
        V = [[EXP[(LOG[x] * i) % ORDER] for i in range(36)] for x in pts]
        solve(V, [rng.randrange(4096) for _ in range(36)])    # raises StopIteration if singular
        indep += 1
    print(f"\n== 3. {indep}/40 random 36-point Vandermonde systems invertible: the 12-bit values D(x_j) at any <= 36")
    print("      positions are jointly unconstrained, so no linear form (hence no first-layer AND) of one zero test")
    print("      is available from fewer than 37 other positions.  Isolated cost of [D(x) = 0]: 11 ANDs.")

    # ---- 4. parity relations and lanes
    basis = affine_basis()
    full = points(basis)
    scan = full[70:]
    assert len(scan) == 4026 and len(set(full)) == 4096
    relations, rank = minimal_relations(scan)
    print(f"\n== 4. Tr(D(x)^3) parity relations over the 4,026 scanned points (degree <= 105 polynomial values)")
    assert rank == 1 + 52 * 12 + 6      # cyclotomic classes of the exponents 0..105: {0}, 52 full, {65,...} of size 6
    print(f"   GF(2) rank of the evaluation matrix of x^0..x^105: {rank} = 1 + 52*12 + 6 (Frobenius classes);"
          f" relations: {len(relations)}")
    lane_tab = []
    prev = 0
    print("    lanes   checks   scan T    marginal checks/lane   lane price (T)   net vs no lanes")
    for lanes in (0, 1, 2, 4, 8, 10, 14, 20, 32, 64, 128, 256):
        checks = plan(relations, len(scan), lanes) if lanes else 0
        lane_tab.append(dict(lanes=lanes, checks=checks))
        marg = (checks - prev[1]) / (lanes - prev[0]) if prev else 0.0
        net = lanes * PER_QUBIT_T - checks
        print(f"    {lanes:4d}   {checks:6d}   {11 * 4026 - checks:6d}   {marg:12.1f}           {PER_QUBIT_T:7.1f}"
              f"        {net:+10.0f} T if the lane had to be paid for")
        prev = (lanes, checks)
    assert dict((r["lanes"], r["checks"]) for r in lane_tab)[14] == 255, "must reproduce #47's 255 checks"
    print("   14 lanes reproduce the 255 checks of #47.  A lane is worth ~18 T but costs 734 T as a qubit:")
    print("   parity lanes pay only while they ride on scratch that other stages already force.")
    res["relations"] = len(relations)
    res["rank"] = rank
    res["lanes"] = lane_tab

    # ---- 5. classical folding and mean T
    p0 = 2.0 ** -12
    print("\n== 5. classical folding of the masks")
    print(f"   expected all-zero masks among 4,026 gauged points: {4026 * p0:.3f} -> {11 * 4026 * p0:.1f} T/shot;")
    print("   #47 measures static - mean = 44,031 - 43,993.8 = 37.2 T (one-parameter label gauge picks the best shift).")
    print("   A non-zero mask needs the full flag whatever its popcount: there is no partial skip.")
    print("   Additive-FFT or subspace evaluation changes only CX counts: polynomial evaluation at fixed points is")
    print("   GF(2)-linear in the coefficient bits and costs 0 Toffoli in any ordering.")
    print(f"   scan floor in this architecture: 11 x 4,026 - checks = {11 * 4026 - 255:,} T (#47: 44,031).")
    fc.finish(res, "s5_scan.json")


def fc_eval(c, j):
    """sum_r c_r X_j^r for r = 1..70 with X_j = alpha^j."""
    v = 0
    for r, cr in enumerate(c, start=1):
        if cr:
            v ^= EXP[(LOG[cr] + j * r) % ORDER]
    return v


if __name__ == "__main__":
    main()
