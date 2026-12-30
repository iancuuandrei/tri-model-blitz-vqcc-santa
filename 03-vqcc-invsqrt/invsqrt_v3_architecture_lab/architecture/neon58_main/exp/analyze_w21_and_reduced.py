# SPDX-License-Identifier: Apache-2.0
"""Analyze Boolean multiplicative complexity of w21 (reg[22]) and reduced.py functions."""
import sys, itertools, time
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from prefix import solve

def get_expanded_prefix():
    v = np.repeat(np.arange(128, dtype=np.int64), 256)
    u = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
    d = 257 + 2 * v
    use = (u <= (1 << 27) // (d - 1) + 16) & (u + 4095 >= -(1 << 27) // (d + 1) - 16)
    v, d, u = v[use], d[use], u[use]
    acc = (1 << 27) + u - 3 * d * (1 << 17)
    R = {}; S = {}
    for t in range(16, 9, -1):
        R[t] = acc.copy()
        S[t] = (acc >= 0).astype(np.int64)
        acc = acc - np.where(acc >= 0, d << t, -(d << t))
    R[9] = acc.copy()
    return v, u, R, S

def truth_table(bit_arrays, target):
    n = len(bit_arrays)
    key = np.zeros(len(target), dtype=np.int64)
    for j, b in enumerate(bit_arrays):
        key |= (b.astype(np.int64) << j)
    packed = (key << 1) | target.astype(np.int64)
    uv = np.unique(packed)
    conf = int(np.sum((uv[1:] >> 1) == (uv[:-1] >> 1)))
    assert conf == 0, f"conflicts={conf}"
    pts = uv >> 1
    y = uv & 1
    return pts, y

def check_symplectic_rank(pts, y, n):
    """Find minimum symplectic rank (over all quadratic forms agreeing on care points)
    using exact linear algebra over GF(2), plus degree check."""
    m = len(pts)
    # Build columns for 1, x_i, x_i*x_j
    pairs = list(itertools.combinations(range(n), 2))
    cols = [(1 << m) - 1]
    for i in range(n):
        c = 0
        for r, z in enumerate(pts):
            if (int(z) >> i) & 1:
                c |= 1 << r
        cols.append(c)
    for i, j in pairs:
        cols.append(cols[1 + i] & cols[1 + j])
    yt = 0
    for r, b in enumerate(y):
        if b:
            yt |= 1 << r
    sol = solve(cols, yt)
    if sol is None:
        return None
    # Compute symplectic rank of this solution (not minimized over nullspace yet)
    qmask = sol >> (1 + n)
    rows = [0] * n
    for idx, (i, j) in enumerate(pairs):
        if (qmask >> idx) & 1:
            rows[i] |= 1 << j
            rows[j] |= 1 << i
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw; break
            rw ^= pivs[p]
    return len(pivs) // 2

def check_z3_mc(pts, y, n, k_and, timeout_ms=5000):
    """Test whether partial Boolean function (pts, y) on n vars has a k_and-AND XOR-AND circuit using Z3."""
    import z3
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    m = len(pts)
    # Variables: for each gate g in 0..k_and-1:
    #   L[g][j], R[g][j] for j in 0..n+g-1, plus constant cL[g], cR[g]
    # Output: O[j] for j in 0..n+k_and-1, plus cO
    L = [[z3.Bool(f"L_{g}_{j}") for j in range(n + g)] for g in range(k_and)]
    R = [[z3.Bool(f"R_{g}_{j}") for j in range(n + g)] for g in range(k_and)]
    cL = [z3.Bool(f"cL_{g}") for g in range(k_and)]
    cR = [z3.Bool(f"cR_{g}") for g in range(k_and)]
    O = [z3.Bool(f"O_{j}") for j in range(n + k_and)]
    cO = z3.Bool("cO")

    def xor_list(lst):
        if not lst:
            return z3.BoolVal(False)
        res = lst[0]
        for x in lst[1:]:
            res = z3.Xor(res, x)
        return res

    for r in range(m):
        z = int(pts[r])
        vals = [z3.BoolVal(bool((z >> j) & 1)) for j in range(n)]
        for g in range(k_and):
            lterms = [cL[g]]
            rterms = [cR[g]]
            for j in range(n):
                if (z >> j) & 1:
                    lterms.append(L[g][j])
                    rterms.append(R[g][j])
            for j in range(n, n + g):
                lterms.append(z3.And(L[g][j], vals[j]))
                rterms.append(z3.And(R[g][j], vals[j]))
            gv = z3.And(xor_list(lterms), xor_list(rterms))
            vals.append(gv)
        oterms = [cO]
        for j in range(n):
            if (z >> j) & 1:
                oterms.append(O[j])
        for j in range(n, n + k_and):
            oterms.append(z3.And(O[j], vals[j]))
        s.add(xor_list(oterms) == z3.BoolVal(bool(y[r])))

    t0 = time.time()
    res = s.check()
    dt = time.time() - t0
    if res == z3.sat:
        mod = s.model()
        gates = []
        for g in range(k_and):
            lv = [j for j in range(n + g) if z3.is_true(mod.evaluate(L[g][j], True))]
            if z3.is_true(mod.evaluate(cL[g], True)): lv = [-1] + lv
            rv = [j for j in range(n + g) if z3.is_true(mod.evaluate(R[g][j], True))]
            if z3.is_true(mod.evaluate(cR[g], True)): rv = [-1] + rv
            gates.append((lv, rv))
        ov = [j for j in range(n + k_and) if z3.is_true(mod.evaluate(O[j], True))]
        if z3.is_true(mod.evaluate(cO, True)): ov = [-1] + ov
        return "SAT", dt, (gates, ov)
    return str(res), dt, None

if __name__ == "__main__":
    v, u, R, S = get_expanded_prefix()
    vbits = [(v >> i) & 1 for i in range(7)]

    # 1. Check exact care set of w21 from (v, w20) vs actual domain 1..3133452
    pts_w21, y_w21 = truth_table(vbits + [S[11]], S[12])
    print(f"w21 (S12) from (v0..6, S11): n=8, care={len(pts_w21)}/256, ones={int(y_w21.sum())}")

    # Check if w21 has a 4-AND or 5-AND circuit! (Wait: also check w22 in 4/5 ANDs!)
    pts_w22, y_w22 = truth_table(vbits[1:] + [S[12]], S[13])
    print(f"w22 (S13) from (v1..6, S12): n=7, care={len(pts_w22)}/128, ones={int(y_w22.sum())}")

    pts_s13, y_s13 = truth_table(vbits[2:] + [(R[13]>>22)&1], S[13]^S[14])
    print(f"23b SPEC[13] (S13^S14) from (v2..6, R13>>22): n=6, care={len(pts_s13)}/64, ones={int(y_s13.sum())}")

    # Quick Z3 test on SPEC[13] for k=4, w22 for k=4,5, and w21 for k=4,5,6!
    for name, pts, y, n, ks in [
        ("23b_SPEC13", pts_s13, y_s13, 6, [3, 4]),
        ("w22", pts_w22, y_w22, 7, [4, 5]),
        ("w21", pts_w21, y_w21, 8, [4, 5]),
    ]:
        for k in ks:
            st, dt, prog = check_z3_mc(pts, y, n, k, timeout_ms=8000)
            print(f"  Z3 {name} k={k}: {st} ({dt:.2f}s)" + (f" prog={prog}" if prog else ""))
            if st == "SAT":
                break
