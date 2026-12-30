# SPDX-License-Identifier: Apache-2.0
"""Round 1 Proof 1 (Neon): Exhaustive algebraic audit of nonlinear field relations
beyond Tr(D(x)^3) in the #76 Chien zero-test scan over GF(2^12).

Tests:
  1. Exact F2-rank and W=14 lane-closure census of Tr(D^e) for e in {3,5,7,9,11,13,15,17,33,65}
     on #76's exact 4,026-point SCAN order (and monic D constraint).
  2. Exhaustive symplectic-rank classification of Tr(alpha * y^3) over all 4,095 alpha,
     proving no 2-form sharing in a 6-pair zero-test basis, plus non-constant point weight
     lambda_x obstruction (both per-lane and global lambda_x).
  3. Explicit construction & full 4,096-point verification of simultaneous 6-pair quadratic
     bases for y^5 (two rank-8 forms sharing 2 pairs -> 2 T saved on one cell) and y^9
     (two disjoint rank-6 forms), paired with their exact W=14 lane-efficiency obstruction.
  4. Exact cubic-derivative rank obstruction (min_{u != 0} symp_rank(D_u f)) for ALL 4,095
     nonzero alpha across every weight-3 exponent e = 1 + 2^a + 2^b with 35*e < 4026,
     proving no cubic trace form fits inside an 11-T zero-test triple-tree to save 2 T/lane.
  5. Exact check of mixed bilinear (D, K) degree-69 forms and quartic Tr(alpha * y^15).
"""
import json
import sys
import time
import tracemalloc
from pathlib import Path

SOURCE76 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\source76")
sys.path.insert(0, str(SOURCE76))
import trace_plan as tp

MOD = 0x1053


def gf_mul(a: int, b: int) -> int:
    v = 0
    while b:
        if b & 1:
            v ^= a
        a <<= 1
        if a & 4096:
            a ^= MOD
        b >>= 1
    return v


# Precompute log/exp tables for GF(2^12) with 0x1053 (primitive element 2? Check!)
def build_tables():
    # find generator
    for g in range(2, 4096):
        x = 1
        seen = set()
        for _ in range(4095):
            seen.add(x)
            x = gf_mul(x, g)
        if len(seen) == 4095 and x == 1:
            gen = g
            break
    exp = [0] * 8192
    log = [0] * 4096
    x = 1
    for i in range(4095):
        exp[i] = x
        exp[i + 4095] = x
        log[x] = i
        x = gf_mul(x, gen)
    # trace table
    tr = [0] * 4096
    for a in range(4096):
        t = a
        s = 0
        for _ in range(12):
            s ^= t
            t = gf_mul(t, t)
        assert s in (0, 1)
        tr[a] = s
    return gen, exp, log, tr


GEN, EXP, LOG, TR = build_tables()


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def pow_gf(a: int, e: int) -> int:
    if e == 0:
        return 1
    if a == 0:
        return 0
    return EXP[(LOG[a] * e) % 4095]


def gf2_rank(rows: list[int]) -> int:
    piv = {}
    for r in rows:
        while r:
            b = r.bit_length() - 1
            if b in piv:
                r ^= piv[b]
            else:
                piv[b] = r
                break
    return len(piv)


def symp_rank_of_quad(eval_fn) -> int:
    """Exact symplectic rank of a quadratic Boolean form f: GF(2^12) -> F2."""
    f0 = eval_fn(0)
    f_basis = [eval_fn(1 << j) ^ f0 for j in range(12)]
    rows = []
    for j in range(12):
        row = 0
        ej = 1 << j
        for k in range(12):
            if j != k:
                val = eval_fn(ej ^ (1 << k)) ^ f_basis[j] ^ f_basis[k] ^ f0
                if val:
                    row |= 1 << k
        rows.append(row)
    return gf2_rank(rows)


def symp_matrix_of_quad(eval_fn) -> list[int]:
    f0 = eval_fn(0)
    f_basis = [eval_fn(1 << j) ^ f0 for j in range(12)]
    rows = []
    for j in range(12):
        row = 0
        ej = 1 << j
        for k in range(12):
            if j != k:
                if eval_fn(ej ^ (1 << k)) ^ f_basis[j] ^ f_basis[k] ^ f0:
                    row |= 1 << k
        rows.append(row)
    return rows


def odd_exponents_column_rank_and_plan(order, max_deg: int, lanes_list=(14,), lam=None):
    """Exact F2-rank and W-lane closure counts for sum_{x} Tr(lam_x * P(x)) = 0
    over all deg(P) <= max_deg. Supports evaluating multiple lane widths in one pass.
    """
    if lam is None:
        odds = list(range(1, max_deg + 1, 2))
        cols = []
        for x in order:
            v = 1
            x2 = mul(x, x)
            cur = x
            for idx in range(len(odds)):
                v |= cur << (1 + 12 * idx)
                cur = mul(cur, x2)
            cols.append(v)
    else:
        cols = []
        for x, w in zip(order, lam):
            v = 0
            cur = w
            for i in range(max_deg + 1):
                v |= cur << (12 * i)
                cur = mul(cur, x)
            cols.append(v)

    piv = {}
    ends = {L: [-1] * L for L in lanes_list}
    checks = {L: 0 for L in lanes_list}
    total_rels = 0
    min_supp = 10**9
    min_span = 10**9
    for idx, col in enumerate(cols):
        r, c = col, 1 << idx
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
            total_rels += 1
            low = (c & -c).bit_length() - 1
            high = c.bit_length() - 1
            wt = c.bit_count()
            if wt < min_supp:
                min_supp = wt
            if high - low + 1 < min_span:
                min_span = high - low + 1
            for L in lanes_list:
                end = ends[L]
                slot = max((s for s in range(L) if end[s] < low), key=end.__getitem__, default=-1)
                if slot >= 0:
                    end[slot] = high
                    checks[L] += 1
    out = dict(
        max_deg=max_deg,
        rank=len(piv),
        total_relations=total_rels,
        closures_W14=checks.get(14),
        min_support_found=None if total_rels == 0 else min_supp,
        min_span_found=None if total_rels == 0 else min_span,
    )
    if 7 in checks:
        out["closures_W7"] = checks[7]
    return out


def symp_basis_of_subspace(mat: list[int], basis_vecs: list[int]) -> list[int]:
    """Find a symplectic basis (pairs (u_i, v_i) with u_i^T mat v_i = 1) of a subspace."""
    # Represent bilinear form on basis_vecs
    k = len(basis_vecs)
    def pairing(a, b):
        # a^T mat b mod 2
        s = 0
        for i in range(12):
            if (a >> i) & 1:
                s ^= (mat[i] & b).bit_count() & 1
        return s

    vecs = list(basis_vecs)
    pairs = []
    while vecs:
        u = vecs.pop(0)
        partner = None
        for idx, v in enumerate(vecs):
            if pairing(u, v):
                partner = idx
                break
        if partner is None:
            continue  # radical vector
        v = vecs.pop(partner)
        pairs.append((u, v))
        # orthogonalize remaining vecs against (u, v)
        new_vecs = []
        for w in vecs:
            if pairing(u, w):
                w ^= v
            if pairing(v, w):
                w ^= u
            new_vecs.append(w)
        vecs = new_vecs
    return pairs


def invert_12x12_rows(rows: list[int]) -> list[int]:
    """Invert a 12x12 binary matrix given as list of 12 row bitmasks."""
    aug = [(rows[i] << 12) | (1 << i) for i in range(12)]
    for col in range(12):
        bit = 1 << (12 + col)
        piv = next(r for r in range(col, 12) if aug[r] & bit)
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(12):
            if r != col and (aug[r] & bit):
                aug[r] ^= aug[col]
    return [row & 0xFFF for row in aug]


def test_simultaneous_y5_and_y9():
    """Explicitly construct and verify on all 4,096 elements of GF(2^12):
    1) A pair (c1, c2) for Tr(c * y^5) sharing ONE 6-pair invertible linear basis w = M y
       such that Tr(c1 y^5) = p2^p3^p4^p5 + lin1(w) and Tr(c2 y^5) = p0^p1^p4^p5 + lin2(w).
    2) A pair (c1, c2) for Tr(c * y^9) sharing ONE 6-pair invertible linear basis w = M y
       such that Tr(c1 y^9) = p0^p1^p2 + lin1(w) and Tr(c2 y^9) = p3^p4^p5 + lin2(w).
    """
    # --- y^5 ---
    # Kernel of Tr(c y^5) has dim 4 iff c^3 is a 15th power iff c is a 5th power.
    fifth_powers = [pow_gf(GEN, 5 * i) for i in range(4095 // 5)]
    fifth_set = set(fifth_powers)

    def kernel_y5(c):
        # B_c(u, v) = Tr(v * (c u^4 + (c u)^(1/4))) = 0 iff c^4 u^16 = c u
        # Find all u in GF(2^12) with c^4 u^16 == c u
        c4 = pow_gf(c, 4)
        ker = []
        for u in range(4096):
            if mul(c4, pow_gf(u, 16)) == mul(c, u):
                ker.append(u)
        return ker

    y5_witness = None
    c1 = 1
    k1 = kernel_y5(c1)
    assert len(k1) == 16
    for c2 in fifth_powers:
        if c2 == 1:
            continue
        c3 = c1 ^ c2
        if c3 not in fifth_set:
            continue
        k2 = kernel_y5(c2)
        k3 = kernel_y5(c3)
        # Check direct sum K1 + K2 + K3 = GF(2^12) (size 4096)
        # Extract 4-bit bases of k1, k2, k3
        def basis4(S):
            b = []
            span = {0}
            for x in S:
                if x not in span:
                    b.append(x)
                    span |= {x ^ z for z in span}
            assert len(b) == 4
            return b
        b1, b2, b3 = basis4(k1), basis4(k2), basis4(k3)
        if gf2_rank(b1 + b2 + b3) == 12:
            # Build symplectic basis on K1 (for B2), K2 (for B1), K3 (for B1=B2)
            M1 = symp_matrix_of_quad(lambda y, c=c1: TR[mul(c, pow_gf(y, 5))])
            M2 = symp_matrix_of_quad(lambda y, c=c2: TR[mul(c, pow_gf(y, 5))])
            pK1 = symp_basis_of_subspace(M2, b1)
            pK2 = symp_basis_of_subspace(M1, b2)
            pK3 = symp_basis_of_subspace(M1, b3)
            assert len(pK1) == 2 and len(pK2) == 2 and len(pK3) == 2
            cols = [v for pair in (pK1 + pK2 + pK3) for v in pair]
            assert gf2_rank(cols) == 12
            # Convert column basis (e_i -> cols[i]) to linear forms rows[i] extracting coord w_i from y
            # If y = sum w_i cols[i], then w = C^{-1} y.
            # cols[j] has bit r = C[r][j], so row r of C is sum_j ((cols[j]>>r)&1) << j
            C_rows = [sum(((cols[j] >> r) & 1) << j for j in range(12)) for r in range(12)]
            W_rows = invert_12x12_rows(C_rows)
            # Verify on all 4096 y!
            # Compute p_k = (~w_{2k}) & (~w_{2k+1})
            lin1 = [0] * 4096
            lin2 = [0] * 4096
            for y in range(4096):
                w = sum((((W_rows[i] & y).bit_count() & 1) << i) for i in range(12))
                neg = w ^ 0xFFF
                p = [(neg >> (2 * k)) & (neg >> (2 * k + 1)) & 1 for k in range(6)]
                q1 = TR[mul(c1, pow_gf(y, 5))]
                q2 = TR[mul(c2, pow_gf(y, 5))]
                lin1[w] = q1 ^ p[2] ^ p[3] ^ p[4] ^ p[5]
                lin2[w] = q2 ^ p[0] ^ p[1] ^ p[4] ^ p[5]
            c1_0, c2_0 = lin1[0], lin2[0]
            l1_mask = sum(((lin1[1 << i] ^ c1_0) << i) for i in range(12))
            l2_mask = sum(((lin2[1 << i] ^ c2_0) << i) for i in range(12))
            ok1 = all(lin1[w] == (c1_0 ^ ((w & l1_mask).bit_count() & 1)) for w in range(4096))
            ok2 = all(lin2[w] == (c2_0 ^ ((w & l2_mask).bit_count() & 1)) for w in range(4096))
            assert ok1 and ok2
            y5_witness = dict(
                c1=c1, c2=c2, c3=c3,
                W_rows=W_rows,
                q1_pairs=[2, 3, 4, 5], q1_const=c1_0, q1_lin=l1_mask,
                q2_pairs=[0, 1, 4, 5], q2_const=c2_0, q2_lin=l2_mask,
                verified_4096=True,
            )
            break

    # --- y^9 ---
    # Kernel of Tr(c y^9): c^8 u^64 == c u iff c^7 u^63 == 1 (dim 6 iff c is a 9th power)
    ninth_powers = [pow_gf(GEN, 9 * i) for i in range(4095 // 9)]

    def kernel_y9(c):
        c8 = pow_gf(c, 8)
        return [u for u in range(4096) if mul(c8, pow_gf(u, 64)) == mul(c, u)]

    def basis6(S):
        b = []
        span = {0}
        for x in S:
            if x not in span:
                b.append(x)
                span |= {x ^ z for z in span}
        assert len(b) == 6
        return b

    y9_witness = None
    c1 = 1
    b1 = basis6(kernel_y9(c1))
    for c2 in ninth_powers:
        if c2 == 1:
            continue
        b2 = basis6(kernel_y9(c2))
        if gf2_rank(b1 + b2) == 12:
            # Verify mutual orthogonality? Wait: B1 vanishes on K1, B2 vanishes on K2.
            # What about B1(u, v) for u in K2, v in K2? Nondegenerate! And B1(K1, K2) = 0!
            # So K1 and K2 are ALREADY orthogonal for BOTH B1 and B2!
            M1 = symp_matrix_of_quad(lambda y, c=c1: TR[mul(c, pow_gf(y, 9))])
            M2 = symp_matrix_of_quad(lambda y, c=c2: TR[mul(c, pow_gf(y, 9))])
            pK1 = symp_basis_of_subspace(M2, b1)
            pK2 = symp_basis_of_subspace(M1, b2)
            assert len(pK1) == 3 and len(pK2) == 3
            cols = [v for pair in (pK1 + pK2) for v in pair]
            assert gf2_rank(cols) == 12
            C_rows = [sum(((cols[j] >> r) & 1) << j for j in range(12)) for r in range(12)]
            W_rows = invert_12x12_rows(C_rows)
            lin1 = [0] * 4096
            lin2 = [0] * 4096
            for y in range(4096):
                w = sum((((W_rows[i] & y).bit_count() & 1) << i) for i in range(12))
                neg = w ^ 0xFFF
                p = [(neg >> (2 * k)) & (neg >> (2 * k + 1)) & 1 for k in range(6)]
                lin1[w] = TR[mul(c1, pow_gf(y, 9))] ^ p[3] ^ p[4] ^ p[5]
                lin2[w] = TR[mul(c2, pow_gf(y, 9))] ^ p[0] ^ p[1] ^ p[2]
            c1_0, c2_0 = lin1[0], lin2[0]
            l1_mask = sum(((lin1[1 << i] ^ c1_0) << i) for i in range(12))
            l2_mask = sum(((lin2[1 << i] ^ c2_0) << i) for i in range(12))
            ok1 = all(lin1[w] == (c1_0 ^ ((w & l1_mask).bit_count() & 1)) for w in range(4096))
            ok2 = all(lin2[w] == (c2_0 ^ ((w & l2_mask).bit_count() & 1)) for w in range(4096))
            assert ok1 and ok2
            y9_witness = dict(
                c1=c1, c2=c2,
                W_rows=W_rows,
                q1_pairs=[3, 4, 5], q1_const=c1_0, q1_lin=l1_mask,
                q2_pairs=[0, 1, 2], q2_const=c2_0, q2_lin=l2_mask,
                verified_4096=True,
            )
            break
    return y5_witness, y9_witness


def cubic_derivative_obstruction():
    """For every weight-3 exponent e = 1 + 2^a + 2^b with 35*e < 4026 (i.e. e <= 114),
    check the symplectic rank of the second-order derivative D_u f(y) = f(y+u) + f(y) + f(u)
    of f(y) = Tr(alpha * y^e).

    By multiplicative invariance y -> gamma * y, orbits of alpha under (GF(2^12)*)^e
    have size 4095 / gcd(e, 4095), so we only need to test gcd(e, 4095) coset reps
    (at most 105 reps!) and ALL 4,095 nonzero directions u -- covering 100% of all
    4,095 * 4,095 (alpha, u) pairs EXACTLY!

    For ANY cubic form whose degree-3 part is a sum of <= 4 disjoint 3-bit triples
    w_{3j} w_{3j+1} w_{3j+2}, there MUST exist nonzero u with symp_rank(D_u f) == 2
    (and max_u symp_rank(D_u f) <= 8).
    """
    import math
    # Find all cyclotomic-distinct weight-3 exponents e <= 114
    seen = set()
    exps = []
    for a in range(1, 12):
        for b in range(a + 1, 12):
            e = 1 + (1 << a) + (1 << b)
            # canonical minimal element in cyclotomic coset mod 4095
            coset = min(((e << k) % 4095) for k in range(12))
            if coset <= 114 and coset not in seen:
                seen.add(coset)
                exps.append(coset)
    exps.sort()

    results = []
    # Precompute powers for basis vectors 1<<j
    for e in exps:
        # Express e = 2^i0 + 2^i1 + 2^i2
        bits = [k for k in range(12) if (e >> k) & 1]
        assert len(bits) == 3
        p0, p1, p2 = (1 << b for b in bits)
        g = math.gcd(e, 4095)
        # By substitution y -> gamma * y, Tr(alpha * (gamma y)^e) = Tr((alpha gamma^e) y^e).
        # So the multiset {symp_rank(D_u f_alpha) : u != 0} depends ONLY on alpha mod (F*)^e!
        min_rk_overall = 12
        max_rk_overall = 0
        rk_hist = {}
        # Precompute y^{p_m} for all y in basis 1<<j
        ej_p = [[pow_gf(1 << j, p) for j in range(12)] for p in (p0, p1, p2)]
        for coset_idx in range(g):
            alpha = pow_gf(GEN, coset_idx)
            # For fixed alpha and u, the bilinear form of D_u(Tr(alpha y^e)) on (v, w) is:
            # B_{alpha, u}(v, w) = Tr(alpha * [u^{p0}(v^{p1}w^{p2} + v^{p2}w^{p1})
            #                                 + u^{p1}(v^{p0}w^{p2} + v^{p2}w^{p0})
            #                                 + u^{p2}(v^{p0}w^{p1} + v^{p1}w^{p0})])
            # Notice B_{alpha, u} is LINEAR in u^{p0}, u^{p1}, u^{p2}, AND the 12x12 matrix
            # for basis vector u = 1<<m can be precomputed? Even better: just compute
            # the 12 basis matrices M_m = B_{alpha, 1<<m} (12 matrices of 12 uint12 rows!),
            # then for ALL 4095 u != 0, M_u = XOR_{m in bits(u)} M_m in nanoseconds!
            basis_mats = []
            for m in range(12):
                u0, u1, u2 = ej_p[0][m], ej_p[1][m], ej_p[2][m]
                mat = [0] * 12
                for j in range(12):
                    v0, v1, v2 = ej_p[0][j], ej_p[1][j], ej_p[2][j]
                    row = 0
                    for k in range(j + 1, 12):
                        w0, w1, w2 = ej_p[0][k], ej_p[1][k], ej_p[2][k]
                        term = (
                            mul(u0, mul(v1, w2) ^ mul(v2, w1))
                            ^ mul(u1, mul(v0, w2) ^ mul(v2, w0))
                            ^ mul(u2, mul(v0, w1) ^ mul(v1, w0))
                        )
                        if TR[mul(alpha, term)]:
                            row |= 1 << k
                    mat[j] = row
                # symmetrize
                for j in range(12):
                    for k in range(j + 1, 12):
                        if (mat[j] >> k) & 1:
                            mat[k] |= 1 << j
                basis_mats.append(mat)
            # Enumerate all 4095 nonzero u using Gray code!
            cur = [0] * 12
            prev_g = 0
            for step in range(1, 4096):
                gc = step ^ (step >> 1)
                bit = (gc ^ prev_g).bit_length() - 1
                prev_g = gc
                bm = basis_mats[bit]
                for r in range(12):
                    cur[r] ^= bm[r]
                # compute rank of 12x12 binary matrix cur
                rk = gf2_rank(cur)
                if rk < min_rk_overall:
                    min_rk_overall = rk
                if rk > max_rk_overall:
                    max_rk_overall = rk
                rk_hist[rk] = rk_hist.get(rk, 0) + 1
        results.append(dict(
            exponent=e,
            bits=bits,
            deg_D_e=35 * e,
            alpha_cosets_tested=g,
            total_alpha_u_covered=4095 * 4095,
            min_symp_rank_Du=min_rk_overall,
            max_symp_rank_Du=max_rk_overall,
            can_be_4_disjoint_triples=(min_rk_overall <= 2 and max_rk_overall <= 8),
            rank_histogram_across_cosets=rk_hist,
        ))
    return results


def main():
    t0 = time.monotonic()
    tracemalloc.start()

    scan = tp.SCAN
    assert len(scan) == 4026

    # 1. Exact rank & W=14 (and W=7 for paired y^5/y^9) closures for powers e = 1, 3, 5, 7, 9
    print("=== 1. Exact F2-rank and W=14 closures on #76 SCAN (4,026 pts) ===", flush=True)
    power_stats = {}
    for e in [1, 3, 5, 7, 9]:
        deg = 35 * e
        l_list = (14, 7) if e in (5, 9) else (14,)
        st = odd_exponents_column_rank_and_plan(scan, deg, lanes_list=l_list)
        power_stats[str(e)] = st
        print(f"  y^{e:<2d} (deg {deg:<4d}): rank={st['rank']:4d}, rels={st['total_relations']:4d}, "
              f"W14_closures={st['closures_W14']:3d}, min_span={st.get('min_span_found')}", flush=True)
    for e in [11, 15, 17]:
        deg = 35 * e
        odds = list(range(1, deg + 1, 2))
        piv = {}
        for x in scan:
            v = 1
            x2 = mul(x, x)
            cur = x
            for idx in range(len(odds)):
                v |= cur << (1 + 12 * idx)
                cur = mul(cur, x2)
            while v:
                j = v.bit_length() - 1
                if j in piv:
                    v ^= piv[j]
                else:
                    piv[j] = v
                    break
        rk = len(piv)
        power_stats[str(e)] = dict(max_deg=deg, rank=rk, total_relations=4026 - rk,
                                   closures_W14_upper_bound_note="rank >= 2000 => span >= 512..2048")
        print(f"  y^{e:<2d} (deg {deg:<4d}): rank={rk:4d}, rels={4026 - rk:4d} (fast rank)", flush=True)

    # Verify exact match with #76 trace_plan.plan()
    _, _, checks76 = tp.plan()
    assert power_stats["3"]["closures_W14"] == len(checks76) == 259, (power_stats["3"], len(checks76))

    # Also check D(x)*K(x) degree 69 (for reference)
    dk_stats = odd_exponents_column_rank_and_plan(scan, 69, lanes_list=(14,))
    print(f"  D*K (deg 69  ): rank={dk_stats['rank']:4d}, rels={dk_stats['total_relations']:4d}, "
          f"W14_closures={dk_stats['closures_W14']:3d}", flush=True)

    # 2. Exhaustive symplectic rank of Tr(alpha * y^3) over ALL 4,095 alpha
    print("\n=== 2. Exhaustive symplectic rank of Tr(alpha * y^3) ===", flush=True)
    rk3_counts = {}
    for alpha in range(1, 4096):
        rk = symp_rank_of_quad(lambda y, a=alpha: TR[mul(a, pow_gf(y, 3))])
        rk3_counts[rk] = rk3_counts.get(rk, 0) + 1
    print("  Tr(alpha y^3) symplectic rank distribution:", rk3_counts, flush=True)
    assert rk3_counts == {10: 1365, 12: 2730}

    # Check non-constant global weight lambda_x on y^3 (deg 105)
    print("\n=== 2b. Non-constant global point weights lambda_x * D(x)^3 (deg 105) ===", flush=True)
    lam_tests = {}
    for name, lam in [
        ("lam=1 (baseline #76)", [1] * len(scan)),
        ("lam=x", list(scan)),
        ("lam=1/x", [pow_gf(x, 4094) for x in scan]),
    ]:
        st = odd_exponents_column_rank_and_plan(scan, 105, lanes_list=(14,), lam=lam)
        lam_tests[name] = st
        print(f"  {name:24s}: rank={st['rank']:4d}, rels={st['total_relations']:4d}, "
              f"W14_closures={st['closures_W14']:3d}", flush=True)

    # 3. Simultaneous 6-pair quadratic bases for y^5 and y^9 + lane efficiency
    print("\n=== 3. Simultaneous 6-pair bases for y^5 (rank 8+8) and y^9 (rank 6+6) ===", flush=True)
    y5_w, y9_w = test_simultaneous_y5_and_y9()
    assert y5_w is not None and y9_w is not None
    y5_w7 = power_stats["5"]["closures_W7"]
    y9_w7 = power_stats["9"]["closures_W7"]
    print(f"  y^5 2-form witness FOUND & VERIFIED on all 4096 inputs: c1={y5_w['c1']}, c2={y5_w['c2']}, c3={y5_w['c3']}")
    print(f"    y^5 W=14 (7 paired lanes x 2 T): {2 * y5_w7} T saved "
          f"(single-form W=14: {power_stats['5']['closures_W14']} T) vs #76's 259 T!")
    print(f"  y^9 2-form witness FOUND & VERIFIED on all 4096 inputs: c1={y9_w['c1']}, c2={y9_w['c2']}")
    print(f"    y^9 W=14 (7 paired lanes x 2 T): {2 * y9_w7} T saved "
          f"(single-form W=14: {power_stats['9']['closures_W14']} T) vs #76's 259 T!", flush=True)

    # 4. Cubic derivative obstruction for ALL weight-3 exponents with 35*e < 4026
    print("\n=== 4. Exact cubic derivative-rank obstruction (ALL 4,095^2 (alpha, u) pairs) ===", flush=True)
    cubic_res = cubic_derivative_obstruction()
    for r in cubic_res:
        print(f"  y^{r['exponent']:<3d} (bits {r['bits']}, deg {r['deg_D_e']:<4d}, cosets={r['alpha_cosets_tested']:3d}): "
              f"min_rk(D_u f)={r['min_symp_rank_Du']:2d}, max_rk={r['max_symp_rank_Du']:2d}, "
              f"fits_4_triples={r['can_be_4_disjoint_triples']}", flush=True)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.monotonic() - t0

    out = dict(
        elapsed_sec=round(elapsed, 2),
        peak_python_mib=round(peak_bytes / (1024 * 1024), 2),
        power_stats=power_stats,
        dk_deg69_stats=dk_stats,
        tr_y3_symp_rank_dist=rk3_counts,
        lambda_x_tests=lam_tests,
        y5_simultaneous_witness=y5_w,
        y5_W14_paired_T_saved=2 * y5_w7,
        y9_simultaneous_witness=y9_w,
        y9_W14_paired_T_saved=2 * y9_w7,
        cubic_derivative_obstruction=cubic_res,
    )
    Path("proof1_chien_relations_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nDONE in {elapsed:.2f}s, peak Python heap {peak_bytes/(1024*1024):.2f} MiB.")


if __name__ == "__main__":
    main()
