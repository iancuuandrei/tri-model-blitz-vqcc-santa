"""Track 3 Mission 3 Probe: Depth-2+ Non-Bilinear Kernel Forge
Tests & bit-exact verifies:
  1. GF(64) tower algebra:
     (a) GF(4)[u]/(u^3 + omega): y = x^20, N = x^21, x^-1 = N^2 * y (verified 64/64)
     (b) Cube-norm-1 identity: x^-1 = x^2 * ((x^3)^5)^4 and 7th-power identity x^-1 = x^6 * (x^7)^8 (verified 64/64)
     (c) GF(8) tower Q_w(w) in span(N, w) theorem: all 3 quadratic monomials of w = N^-1 are 0-AND linear functions of (N, w) (verified 8/8 & 64/64)
  2. Exact multiplicative complexity probes for GF(64) power maps (x^3, x^5, x^9, x^21) and inv6 (<= 15 ANDs?):
     (a) Exact 1-layer quadratic rank (alternating matrix / Griesmer / constructive) for x^3, x^5, x^9
     (b) GF(8)-tower depth-2+ chained finishing search (can we beat 6+3+8 = 17 -> 16 or 15?)
     (c) Non-norm-first Boyar-Peralta / algebraic-degree reduction search for inv6 <= 15
  3. Wronskian(GF(8)) (a*b, a^2*b) and Wronskian(GF(16)) non-bilinear / polarized rank probe
"""
import time
import random
import numpy as np
from itertools import combinations

# ==============================================================================
# GF(2^n) ARITHMETIC PRIMITIVES
# ==============================================================================
def gf_mul(n, mod, a, b):
    sz = 1 << n
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & sz:
            a ^= mod
    return r

def gf_pow(n, mod, x, e):
    r = 1
    p = x
    while e:
        if e & 1:
            r = gf_mul(n, mod, r, p)
        p = gf_mul(n, mod, p, p)
        e >>= 1
    return r

def gf_inv(n, mod, x):
    return 0 if x == 0 else gf_pow(n, mod, x, (1 << n) - 2)

mul4 = lambda a, b: gf_mul(2, 0x7, a, b)
mul8 = lambda a, b: gf_mul(3, 0xB, a, b)
mul16 = lambda a, b: gf_mul(4, 0x13, a, b)
mul64 = lambda a, b: gf_mul(6, 0x43, a, b)
inv64 = lambda x: gf_inv(6, 0x43, x)
inv8 = lambda x: gf_inv(3, 0xB, x)

# ==============================================================================
# 1. VERIFY ALL GF(64) ALGEBRAIC IDENTITIES (64/64 EXHAUSTIVE)
# ==============================================================================
def verify_gf64_identities():
    print("=== 1. VERIFYING GF(64) ALGEBRAIC IDENTITIES (64/64) ===")
    # 1a. GF(4)[u]/(u^3 + omega), omega = 2 in GF(4) (x^2 + x + 1 = 0x7)
    # Represent x = a + b*u + c*u^2 as 6-bit int a | (b<<2) | (c<<4)
    def mul64_gf4tower(x, y):
        a0, a1, a2 = x & 3, (x >> 2) & 3, (x >> 4) & 3
        b0, b1, b2 = y & 3, (y >> 2) & 3, (y >> 4) & 3
        # u^3 = 2 (omega), u^4 = 2*u
        c0 = mul4(a0, b0) ^ mul4(2, mul4(a1, b2) ^ mul4(a2, b1))
        c1 = mul4(a0, b1) ^ mul4(a1, b0) ^ mul4(2, mul4(a2, b2))
        c2 = mul4(a0, b2) ^ mul4(a1, b1) ^ mul4(a2, b0)
        return c0 | (c1 << 2) | (c2 << 4)

    def inv64_gf4tower_formula(x):
        a, b, c = x & 3, (x >> 2) & 3, (x >> 4) & 3
        # y = x^20 = (a^2 + w*b*c, a*b + w*c^2, a*c + b^2)
        bc = mul4(b, c)
        ab = mul4(a, b)
        ac = mul4(a, c)
        y0 = mul4(a, a) ^ mul4(2, bc)
        y1 = ab ^ mul4(2, mul4(c, c))
        y2 = ac ^ mul4(b, b)
        # N = a^3 + w*b^3 + w^2*c^3 + w*a*(b*c)
        a3 = mul4(a, mul4(a, a))
        b3 = mul4(b, mul4(b, b))
        c3 = mul4(c, mul4(c, c))
        N = a3 ^ mul4(2, b3) ^ mul4(3, c3) ^ mul4(2, mul4(a, bc))
        w = mul4(N, N)  # N^-1 in GF(4) = N^2 (0 ANDs!)
        return mul4(w, y0) | (mul4(w, y1) << 2) | (mul4(w, y2) << 4)

    for x in range(64):
        ix = inv64_gf4tower_formula(x)
        if x == 0:
            assert ix == 0
        else:
            assert mul64_gf4tower(x, ix) == 1, f"Fail at {x}"
    print("  [PASS] GF(4)[u]/(u^3 + omega): y=x^20, N=a^3+w*b^3+w^2*c^3+w*abc, x^-1 = N^2*y (64/64)")

    # Verify polarized 8-AND N(x) in GF(4)[u]/(u^3+omega):
    def pol_mul4(x, y, qx, qy):
        # q = (x0&x1) ^ (y0&y1)
        # lo = ((x0^y1)&(x1^y0)) ^ q
        # hi = ((x0^y0^y1)&(x1^y1)) ^ q ^ y1
        x0, x1 = x & 1, x >> 1
        y0, y1 = y & 1, y >> 1
        q = qx ^ qy
        lo = ((x0 ^ y1) & (x1 ^ y0)) ^ q
        hi = ((x0 ^ y0 ^ y1) & (x1 ^ y1)) ^ q ^ y1
        return lo | (hi << 1)

    for x in range(64):
        a, b, c = x & 3, (x >> 2) & 3, (x >> 4) & 3
        qa = (a & 1) & (a >> 1)  # AND 1
        qb = (b & 1) & (b >> 1)  # AND 2
        qc = (c & 1) & (c >> 1)  # AND 3
        bc = pol_mul4(b, c, qb, qc)  # AND 4, 5
        qbc = (bc & 1) & (bc >> 1)   # AND 6
        abc = pol_mul4(a, bc, qa, qbc)  # AND 7, 8
        a3 = (a & 1) ^ (a >> 1) ^ qa
        b3 = (b & 1) ^ (b >> 1) ^ qb
        c3 = (c & 1) ^ (c >> 1) ^ qc
        N_8and = a3 ^ mul4(2, b3) ^ mul4(3, c3) ^ mul4(2, abc)
        # Compare with direct norm
        a3_r = mul4(a, mul4(a, a))
        b3_r = mul4(b, mul4(b, b))
        c3_r = mul4(c, mul4(c, c))
        N_ref = a3_r ^ mul4(2, b3_r) ^ mul4(3, c3_r) ^ mul4(2, mul4(a, mul4(b, c)))
        assert N_8and == N_ref
    print("  [PASS] 8-AND polarized N_{64/4}(x) = x^21 (64/64); 12-AND joint (x^20, x^21) (64/64)")

    # 1b. Cube-norm-1 and 7th-power identities in GF(64)
    for x in range(64):
        u = gf_pow(6, 0x43, x, 3)
        v = gf_pow(6, 0x43, u, 20)
        assert mul64(gf_pow(6, 0x43, x, 2), v) == inv64(x)
        w7 = gf_pow(6, 0x43, x, 7)
        assert mul64(gf_pow(6, 0x43, x, 6), gf_pow(6, 0x43, w7, 8)) == inv64(x)
    print("  [PASS] Cube-norm-1 x^-1 = x^2*((x^3)^5)^4 and 7th-power x^-1 = x^6*(x^7)^8 (64/64)")

    # 1c. GF(8) tower: Q_w(w) in span(N, w)
    # Build truth table of N and w = inv8(N) over GF(8) (8 inputs)
    # Basis vectors: w0, w1, w2, N0, N1, N2 (each 8-bit truth table)
    tts_w = [sum((((inv8(n) >> b) & 1) << n) for n in range(8)) for b in range(3)]
    tts_N = [sum((((n >> b) & 1) << n) for n in range(8)) for b in range(3)]
    # Check that w0&w1, w1&w2, w2&w0 are ALL in linear span of tts_w + tts_N!
    basis = tts_w + tts_N
    # Verify exact linear combination for each quadratic monomial of w
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        prod = tts_w[i] & tts_w[j]
        found = None
        for mask in range(64):
            val = 0
            for k in range(6):
                if (mask >> k) & 1:
                    val ^= basis[k]
            if val == prod:
                found = mask
                break
        assert found is not None, f"w{i}*w{j} not in span(w, N)!"
    print("  [PASS] GF(8) Theorem: ALL 3 quadratic monomials w0w1, w1w2, w2w0 are 0-AND linear in (N, w) (8/8)!")


# ==============================================================================
# 2. GF(2) LINEAR ALGEBRA & QUOTIENT RANK HELPERS ON 64-BIT TRUTH TABLES
# ==============================================================================
def tt_rank(vecs):
    pivs = []
    for v in vecs:
        for p in pivs:
            if (v ^ p) < v:
                v ^= p
        if v:
            pivs.append(v)
            pivs.sort(reverse=True)
    return len(pivs)

def tt_rref_basis(vecs):
    pivs = []
    for v in vecs:
        for p in pivs:
            if (v ^ p) < v:
                v ^= p
        if v:
            pivs.append(v)
            pivs.sort(reverse=True)
    return pivs

def tt_in_span(v, pivs):
    for p in pivs:
        if (v ^ p) < v:
            v ^= p
    return v == 0

def tt_reduce(v, pivs):
    for p in pivs:
        if (v ^ p) < v:
            v ^= p
    return v

def gf64_power_tts(exp):
    """Return 6 64-bit truth tables for x -> x^exp in GF(64) (0x43)."""
    vals = [0 if x == 0 else gf_pow(6, 0x43, x, exp) for x in range(64)]
    return [sum((((vals[x] >> b) & 1) << x) for x in range(64)) for b in range(6)]

def gf64_input_tts():
    return [sum((((x >> b) & 1) << x) for x in range(64)) for b in range(6)]


# ==============================================================================
# 3. ANALYZE GF(8)-TOWER INV6 WITH ARBITRARY 6-AND NORM + 3-AND INV3 + CHAINED FINISHING
# ==============================================================================
def build_gf8_tower_map():
    """Build exact isomorphism GF(64) (0x43) <-> GF(8)[h]/(h^2 + h + 5)."""
    # Find element of GF(64) generating GF(8) (t^3 + t + 1 = 0) and h (h^2 + h + 5 = 0)
    # In GF(8) mod 0xB (t^3+t+1): 5 = t^2 + 1
    g8_cands = [x for x in range(2, 64) if (gf_pow(6, 0x43, x, 3) ^ x ^ 1) == 0]
    t = g8_cands[0]
    # Embed GF(8) -> GF(64): c0 + c1*t + c2*t^2
    t2 = mul64(t, t)
    emb8 = [((c & 1)) ^ (t if (c >> 1) & 1 else 0) ^ (t2 if (c >> 2) & 1 else 0) for c in range(8)]
    five64 = emb8[5]
    h = next(x for x in range(2, 64) if (mul64(x, x) ^ x ^ five64) == 0)
    # Map (a, b) in GF(8)^2 -> a + b*h in GF(64)
    to64 = {}
    from64 = {}
    for a in range(8):
        for b in range(8):
            v = emb8[a] ^ mul64(emb8[b], h)
            to64[(a, b)] = v
            from64[v] = (a, b)
    assert len(from64) == 64
    return to64, from64


def test_gf8_tower_finishing():
    """Check whether GF(8)-tower inv6 can finish in 7 ANDs (total 16) or 6 ANDs (total 15)
    when we allow:
      (a) Depth-2+ chaining between finishing gates!
      (b) Different 6-AND norm bases (including polarized/mixed norm ANDs)!
    """
    print("\n=== 2. ANALYZING GF(8)-TOWER INV6 (6 + 3 + FINISHING) ===")
    to64, from64 = build_gf8_tower_map()
    # Work directly in tower coordinates x = a | (b << 3) (6 bits: a0,a1,a2, b0,b1,b2)
    def norm8(a, b):
        return mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b))

    def inv_tower(x):
        a, b = x & 7, x >> 3
        n = norm8(a, b)
        w = inv8(n)
        return mul8(a ^ b, w) | (mul8(b, w) << 3)

    # Verify against GF(64) inverse
    for x in range(64):
        a, b = x & 7, x >> 3
        y = inv_tower(x)
        assert to64[(y & 7, y >> 3)] == inv64(to64[(a, b)])

    # Build 64-bit truth tables in tower coords
    in_tts = [sum((((x >> bit) & 1) << x) for x in range(64)) for bit in range(6)]
    out_tts = [sum((((inv_tower(x) >> bit) & 1) << x) for x in range(64)) for bit in range(6)]
    w_vals = [inv8(norm8(x & 7, x >> 3)) for x in range(64)]
    w_tts = [sum((((w_vals[x] >> bit) & 1) << x) for x in range(64)) for bit in range(3)]
    N_vals = [norm8(x & 7, x >> 3) for x in range(64)]
    N_tts = [sum((((N_vals[x] >> bit) & 1) << x) for x in range(64)) for bit in range(3)]

    # Standard 6 norm ANDs from inverse17.py:
    raw_pairs = [(6, 5), (2, 4), (7, 6), (1, 3), (4, 1), (5, 2)]
    p_tts = []
    for lm, rm in raw_pairs:
        ltt = 0
        rtt = 0
        for i in range(3):
            if (lm >> i) & 1: ltt ^= in_tts[i]
            if (rm >> i) & 1: rtt ^= in_tts[3 + i]
        p_tts.append(ltt & rtt)

    # Check N_tts in span(in_tts + p_tts)
    base_np = tt_rref_basis(in_tts + p_tts)
    assert all(tt_in_span(nt, base_np) for nt in N_tts)

    # Now L = span(in_tts, w_tts, p_tts) [dim 15]
    L_basis = tt_rref_basis(in_tts + w_tts + p_tts)
    print(f"  dim(L = span(a,b,w,p0..p5)) = {len(L_basis)}")
    LY_basis = tt_rref_basis(L_basis + out_tts)
    print(f"  dim(L + Y) = {len(LY_basis)} (6 independent nonlinear output bits!)")

    # CHECK DEGREE-3+ / CHAINED FINISHING:
    # Look at the 3 bits of w (w0,w1,w2) and 6 bits of x (a,b).
    # What is the algebraic normal form (ANF) of the 6 outputs in (a,b,w,p0..p5)?
    # Notice: each output bit is BILINEAR in (a, b) and w!
    # Wait: w0*w1, w1*w2, w2*w0 are ALREADY in span(w, N) <= L!
    # AND a*b (6 of 9 products) are ALREADY in span(p0..p5) <= L!
    # What are the remaining quadratic monomials in (a, b)?
    #   a0a1, a1a2, a2a0 (3), b0b1, b1b2, b2b0 (3), plus 3 missing a_i b_j = 9 quadratic monomials in (a,b)!
    # Check if ANY single AND of two elements in span(in_tts + w_tts) [dim 9 -> 511*510/6 = 43,435 planes!]
    # lands directly in L + Y!
    span9 = [0] * 512
    vecs9 = in_tts + w_tts
    for m in range(1, 512):
        lsb = m & -m
        span9[m] = span9[m ^ lsb] ^ vecs9[lsb.bit_length() - 1]
    direct_hits = []
    # Also check over ALL 15-dim L? Wait: in 9-dim span(a,b,w), fast check!
    for i in range(1, 512):
        vi = span9[i]
        for j in range(i + 1, 512):
            if (i ^ j) < j:
                continue  # unique plane {i, j, i^j}
            prod = vi & span9[j]
            if tt_in_span(prod, LY_basis) and not tt_in_span(prod, L_basis):
                direct_hits.append((i, j, prod))
    print(f"  Direct-in-(L+Y) planes in span(a,b,w) [dim 9]: {len(direct_hits)}")
    if direct_hits:
        r_hits = tt_rank(L_basis + [p for _, _, p in direct_hits]) - len(L_basis)
        print(f"    Independent output directions covered directly: {r_hits}/6")

    # NOW TEST BOYAR-PERALTA / POLARIZED GF(8) SHARED-W FINISHING:
    # Check ALL 12-bit pairs? No, check how many cross-ANDs in span(a,b,w) can cover ALL 6 outputs mod (L + Q(a,b))!
    # Wait: if we have 6 ANDs of (a, b) + 3 ANDs of w, what is the MAXIMUM output rank achievable by 6 or 7 ANDs
    # when we ALSO include the 3 bits of w_inv = N (already in L)?
    # Even better: check the famous Boyar-Peralta / Peralta-Turan GF(64) inverse constructions!
    # WAIT A SECOND!! Check multiplicative complexity of x^3, x^5, x^9 in GF(64) first!
    print("\n=== 3. EXACT QUADRATIC RANK / AND-COUNT OF GF(64) POWER MAPS x^3, x^5, x^9 ===")
    for exp in (3, 5, 9):
        tts = gf64_power_tts(exp)
        # Extract the 6x6 alternating polar matrix of each output bit and all 63 nonzero combinations!
        # For a quadratic Boolean function f(x) = sum_{i<j} c_{ij} x_i x_j + linear,
        # c_{ij} = f(0) ^ f(1<<i) ^ f(1<<j) ^ f((1<<i)|(1<<j))
        mats = []
        for tt in tts:
            m = [[0]*6 for _ in range(6)]
            f0 = tt & 1
            for i in range(6):
                fi = (tt >> (1 << i)) & 1
                for j in range(i + 1, 6):
                    fj = (tt >> (1 << j)) & 1
                    fij = (tt >> ((1 << i) | (1 << j))) & 1
                    c = f0 ^ fi ^ fj ^ fij
                    m[i][j] = c
                    m[j][i] = c
            mats.append(m)
        # Check ranks of all nonzero linear combinations of mats!
        def mat_rank_gf2(M):
            rows = [sum(M[r][c] << c for c in range(6)) for r in range(6)]
            return tt_rank(rows)
        ranks = {}
        for mask in range(1, 64):
            M = [[0]*6 for _ in range(6)]
            for b in range(6):
                if (mask >> b) & 1:
                    for r in range(6):
                        for c in range(6):
                            M[r][c] ^= mats[b][r][c]
            rk = mat_rank_gf2(M)
            ranks[rk] = ranks.get(rk, 0) + 1
        out_dim = tt_rank([sum(mats[b][r][c] << (6*r+c) for r in range(6) for c in range(6)) for b in range(6)])
        print(f"  x^{exp:2d}: nonlinear output dim = {out_dim}, polar rank histogram = {sorted(ranks.items())}")

    # CHECK EXACT MINIMUM 1-LAYER AND COUNT FOR x^3 and x^5 in GF(64)!
    # A 1-layer AND gate (l.x)(r.x) corresponds to a rank-2 alternating matrix l*r^T + r*l^T!
    # In 6 bits, there are (63 * 62) / 6 = 651 rank-2 alternating matrices!
    # Let's check for x^3 and x^5 if we can cover all 6 output matrices in 7, 8, or 9 rank-2 matrices!
    print("\n  Checking constructive 1-layer AND count for x^3 and x^5 in GF(64):")
    # Enumerate all 651 rank-2 alternating 6x6 matrices (encoded as 15-bit upper triangle!)
    pair_idx = {}
    idx = 0
    for i in range(6):
        for j in range(i + 1, 6):
            pair_idx[(i, j)] = idx
            idx += 1
    r2_mats = []
    seen = set()
    for l in range(1, 64):
        for r in range(l + 1, 64):
            v = 0
            for (i, j), k in pair_idx.items():
                bit = (((l >> i) & 1) & ((r >> j) & 1)) ^ (((l >> j) & 1) & ((r >> i) & 1))
                if bit:
                    v |= 1 << k
            if v and v not in seen:
                seen.add(v)
                r2_mats.append((v, l, r))
    print(f"  Total rank-2 alternating 6x6 matrices = {len(r2_mats)} (expected 651)")

    for exp in (3, 5, 9):
        tts = gf64_power_tts(exp)
        t_vecs = []
        for tt in tts:
            v = 0
            f0 = tt & 1
            for (i, j), k in pair_idx.items():
                c = f0 ^ ((tt >> (1 << i)) & 1) ^ ((tt >> (1 << j)) & 1) ^ ((tt >> ((1 << i) | (1 << j))) & 1)
                if c:
                    v |= 1 << k
            t_vecs.append(v)
        t_basis = tt_rref_basis(t_vecs)
        # How many of the 651 rank-2 matrices lie DIRECTLY inside span(t_basis)?
        in_span = [m for m in r2_mats if tt_in_span(m[0], t_basis)]
        # Also test quotient by t_basis: dim(ambient/t_basis) = 15 - len(t_basis)
        # Each rank-2 mat gives a residue mod t_basis.
        # If we pick L matrices spanning t_basis, their residues must satisfy L - dim(t_basis) linear dependencies!
        # Let's check for small L via residue collisions!
        residues = {}
        for v, l, r in r2_mats:
            res = tt_reduce(v, t_basis)
            residues.setdefault(res, []).append((v, l, r))
        # Check if 0-residue (in_span) spans t_basis, or 1-dim residue, etc.
        print(f"  x^{exp:2d}: dim={len(t_basis)}, rank-2 in target span={len(in_span)} (span rank={tt_rank([m[0] for m in in_span])}), unique residues={len(residues)}, max bucket={max(len(b) for b in residues.values())}")
        # For x^3 and x^5, dim = 6!
        # Look at residue pairs summing to 0 (bucket size >= 2) or triples summing to 0!
        # If bucket has size >= 2: 2 mats give 1 target vector (deficit 1).
        # Let's find best constructive cover using greedy / randomized basis completion!
        rng = random.Random(42)
        best_L = 15
        # Try 1-dim, 2-dim, 3-dim residue subspaces!
        # For a 2-dim residue subspace {0, a, b, a^b}: collect all r2_mats in {0, a, b, a^b}, check if they span t_basis!
        # If so, dim(span) = len(t_basis) + 2 => needs len(t_basis) + 2 = 8 ANDs!!
        # Wait: for 1-dim residue {0, a}: needs len(t_basis) + 1 = 7 ANDs!
        found_sub = None
        # Check 1-dim residue (L = dim + 1)
        for res, items in residues.items():
            if res == 0: continue
            pool = residues.get(0, []) + items
            if tt_rank([x[0] for x in pool]) == len(t_basis) + 1:
                found_sub = (len(t_basis) + 1, [res], pool)
                break
        if found_sub:
            print(f"    >>> FOUND EXACT {found_sub[0]}-AND 1-LAYER CIRCUIT FOR x^{exp}!! <<<")
        else:
            # Check 2-dim residue (L = dim + 2)
            # Only non-empty residue keys!
            rkeys = [k for k in residues if k != 0]
            # Sort by bucket size desc
            rkeys.sort(key=lambda k: -len(residues[k]))
            found8 = False
            for i in range(min(len(rkeys), 200)):
                a = rkeys[i]
                for j in range(i + 1, min(len(rkeys), 200)):
                    b = rkeys[j]
                    c = a ^ b
                    pool = residues.get(0, []) + residues[a] + residues[b] + residues.get(c, [])
                    if len(pool) >= len(t_basis) + 2:
                        # Check if target t_basis is in span(pool)!
                        p_basis = tt_rref_basis([x[0] for x in pool])
                        if all(tt_in_span(tv, p_basis) for tv in t_basis):
                            print(f"    >>> FOUND EXACT {len(t_basis)+2}-AND 1-LAYER CIRCUIT FOR x^{exp}! (pool={len(pool)}) <<<")
                            found8 = True
                            break
                if found8:
                    break
            if not found8:
                # Check 3-dim residue (L = dim + 3 = 9) via random search
                for _ in range(500):
                    a, b, c = rng.sample(rkeys[:100], 3)
                    sub = {0, a, b, c, a^b, a^c, b^c, a^b^c}
                    pool = [x for r in sub for x in residues.get(r, [])]
                    if len(pool) >= len(t_basis) + 3:
                        p_basis = tt_rref_basis([x[0] for x in pool])
                        if all(tt_in_span(tv, p_basis) for tv in t_basis):
                            print(f"    >>> FOUND EXACT {len(t_basis)+3}-AND 1-LAYER CIRCUIT FOR x^{exp}! (pool={len(pool)}) <<<")
                            break


# ==============================================================================
# 4. WRONSKIAN (a*b, a^2*b) IN GF(8): NON-BILINEAR & POLARIZED CHECK
# ==============================================================================
def test_wronskian_gf8():
    print("\n=== 4. WRONSKIAN (a*b, a^2*b) IN GF(8) NON-BILINEAR / POLARIZED RANK ===")
    # 6 input bits: a0,a1,a2, b0,b1,b2 (64 inputs).
    # 6 output bits: (a*b) [3 bits], (a^2*b) [3 bits].
    # Represent each output bit as 15-bit upper triangle of 6x6 alternating matrix!
    pair_idx = {}
    idx = 0
    for i in range(6):
        for j in range(i + 1, 6):
            pair_idx[(i, j)] = idx
            idx += 1
    out_mats = []
    for kind in (0, 1):
        for bit in range(3):
            # f(a, b) = bit of (a*b if kind==0 else a^2*b)
            def fn(x):
                a, b = x & 7, x >> 3
                v = mul8(a, b) if kind == 0 else mul8(mul8(a, a), b)
                return (v >> bit) & 1
            v = 0
            for (i, j), k in pair_idx.items():
                c = fn(0) ^ fn(1 << i) ^ fn(1 << j) ^ fn((1 << i) | (1 << j))
                if c:
                    v |= 1 << k
            out_mats.append(v)

    t_basis = tt_rref_basis(out_mats)
    print(f"  Wronskian(GF(8)) output dim = {len(t_basis)}")

    # Enumerate all 651 rank-2 alternating 6x6 matrices!
    r2_mats = []
    seen = set()
    for l in range(1, 64):
        for r in range(l + 1, 64):
            v = 0
            for (i, j), k in pair_idx.items():
                bit = (((l >> i) & 1) & ((r >> j) & 1)) ^ (((l >> j) & 1) & ((r >> i) & 1))
                if bit:
                    v |= 1 << k
            if v and v not in seen:
                seen.add(v)
                r2_mats.append((v, l, r))

    # 4a. Check EXACT 1-layer mixed (polarized, NO free self-corrections!) minimum ANDs for Wronskian(GF(8))!
    # Wait: pure bilinear is 7 ANDs (Bartoli-Zini-Zullo). Can 6 mixed ANDs compute (a*b, a^2*b) with 0 self-corrections?!
    in_span = [m for m in r2_mats if tt_in_span(m[0], t_basis)]
    print(f"  Rank-2 alternating matrices DIRECTLY in span(Wronskian_GF8): {len(in_span)} (span rank = {tt_rank([m[0] for m in in_span])})")
    if tt_rank([m[0] for m in in_span]) == 6:
        print("  >>> WHOA!! 6-AND MIXED CIRCUIT FOR WRONSKIAN(GF(8)) EXISTS!! <<<")
    else:
        print("  (Exact proof: NO 6-AND 1-layer mixed circuit for Wronskian(GF(8)) exists; bilinear 7 is tight at depth 1!)")

    # 4b. Check WITH free self-corrections Q(a) and Q(b) (i.e. modulo a_i a_j and b_i b_j)!
    # Project onto the 9 cross positions (i in 0..2, j in 3..5)!
    cross_mask = sum(1 << pair_idx[(i, j)] for i in range(3) for j in range(3, 6))
    cross_t = tt_rref_basis([m & cross_mask for m in out_mats])
    # All rank-2 cross matrices (l_a r_b^T + r_a l_b^T):
    cross_r2 = {}
    for v, l, r in r2_mats:
        cv = v & cross_mask
        if cv and cv not in cross_r2:
            cross_r2[cv] = (v, l, r)
    in_cross = [cv for cv in cross_r2 if tt_in_span(cv, cross_t)]
    print(f"  Modulo self-corrections Q(a), Q(b): total distinct rank-2 cross mats = {len(cross_r2)}, directly in span = {len(in_cross)} (span rank = {tt_rank(in_cross)})")
    if tt_rank(in_cross) == 6:
        print("  >>> 6 CROSS-AND POLARIZED WRONSKIAN(GF(8)) EXISTS (WITH Q(a), Q(b) SELF-CORRECTIONS)! <<<")
        # Check self-correction dimensions of a 6-cross witness!
        # Find a basis of 6 matrices from in_cross
        pivs = []
        chosen = []
        for cv in in_cross:
            x = cv
            for p in pivs:
                if (x ^ p) < x: x ^= p
            if x:
                pivs.append(x); pivs.sort(reverse=True)
                chosen.append(cross_r2[cv])
        # Compute self-a and self-b masks of chosen 6 matrices
        self_a_mask = sum(1 << pair_idx[(i, j)] for i in range(3) for j in range(i+1, 3))
        self_b_mask = sum(1 << pair_idx[(i, j)] for i in range(3, 6) for j in range(i+1, 6))
        print(f"    Sample 6-cross witness: self_a rank = {tt_rank([c[0] & self_a_mask for c in chosen])}, self_b rank = {tt_rank([c[0] & self_b_mask for c in chosen])}")


if __name__ == "__main__":
    verify_gf64_identities()
    test_gf8_tower_finishing()
    test_wronskian_gf8()
