"""Dissect GF16 5-AND inverse AND systematically test GF(64) inv6 <= 15 constructions:
  1. Dissect verified 5-AND GF(16) inverse [1,2,2] (algebraic degrees, norm relation, Boolean idempotent fusion!)
  2. Test GF(4)-tower inv6 starting from our VERIFIED 8-AND x^5 (x^20):
     - Exact minimum ANDs for N = x^21 on top of 8-AND x^5
     - Exact minimum ANDs for x^-1 = N^2 * x^20 on top of (x^20, N)
  3. Test GF(8)-tower inv6 with DEPTH-2+ CHAINING after 6+3=9 (can we beat 17 -> 16 or 15?)
  4. Test Boyar-Peralta / Itoh-Tsujii / GF(8)-non-norm-materializing fusion for inv6 <= 15!
"""
import random
import numpy as np
from itertools import combinations

def gf_mul(n, mod, a, b):
    sz = 1 << n; r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & sz: a ^= mod
    return r

def gf_pow(n, mod, x, e):
    r = 1; p = x
    while e:
        if e & 1: r = gf_mul(n, mod, r, p)
        p = gf_mul(n, mod, p, p); e >>= 1
    return r

def gf_inv(n, mod, x):
    return 0 if x == 0 else gf_pow(n, mod, x, (1 << n) - 2)

mul4 = lambda a, b: gf_mul(2, 0x7, a, b)
mul8 = lambda a, b: gf_mul(3, 0xB, a, b)
mul16 = lambda a, b: gf_mul(4, 0x13, a, b)
mul64 = lambda a, b: gf_mul(6, 0x43, a, b)
inv8 = lambda x: gf_inv(3, 0xB, x)
inv16 = lambda x: gf_inv(4, 0x13, x)
inv64 = lambda x: gf_inv(6, 0x43, x)

def anf(tt, n):
    """Mobius transform: return ANF bitmask of n-variable truth table tt."""
    a = [(tt >> i) & 1 for i in range(1 << n)]
    for i in range(n):
        step = 1 << i
        for j in range(0, 1 << n, 2 * step):
            for k in range(step):
                a[j + k + step] ^= a[j + k]
    return sum(v << i for i, v in enumerate(a))

def alg_deg(tt, n):
    a = anf(tt, n)
    best = 0
    for m in range(1 << n):
        if (a >> m) & 1:
            d = m.bit_count()
            if d > best: best = d
    return best

def tt_rref(vecs):
    pivs = []
    for v in vecs:
        for p in pivs:
            if (v ^ p) < v: v ^= p
        if v:
            pivs.append(v); pivs.sort(reverse=True)
    return pivs

def tt_reduce(v, pivs):
    for p in pivs:
        if (v ^ p) < v: v ^= p
    return v

def tt_in_span(v, pivs):
    return tt_reduce(v, pivs) == 0

# ==============================================================================
# 1. DISSECT VERIFIED 5-AND GF(16) INVERSE
# ==============================================================================
def dissect_gf16_inv5():
    print("=== 1. DISSECTING VERIFIED 5-AND GF(16) INVERSE ===")
    GATES = ((9, 0, 4, 0), (27, 0, 26, 0), (21, 0, 31, 0), (11, 0, 118, 0), (35, 0, 103, 0))
    OUTS = ((96, 0), (393, 0), (54, 0), (210, 0))
    # Build 16-bit truth tables for x0..x3 and g0..g4
    tts = [sum((((x >> b) & 1) << x) for x in range(16)) for b in range(4)]
    for idx, (am, cl, bm, cr) in enumerate(GATES):
        la = (0xFFFF if cl else 0)
        rb = (0xFFFF if cr else 0)
        for k in range(len(tts)):
            if (am >> k) & 1: la ^= tts[k]
            if (bm >> k) & 1: rb ^= tts[k]
        g = la & rb
        tts.append(g)
        print(f"  g{idx}: deg={alg_deg(g, 4)}, left_deg={alg_deg(la, 4)}, right_deg={alg_deg(rb, 4)}, am=0b{am:09b}, bm=0b{bm:09b}, wt={g.bit_count()}")
    # Check norm N_{16/4}(x) = x^5
    norm_vals = [0 if x == 0 else gf_pow(4, 0x13, x, 5) for x in range(16)]
    # Find the 2 independent bits of x^5
    n_tts = [sum((((norm_vals[x] >> b) & 1) << x) for x in range(16)) for b in range(4)]
    n_basis = tt_rref(n_tts)
    print(f"  dim(N_16/4 = x^5) = {len(n_basis)}, degs = {[alg_deg(v, 4) for v in n_basis]}")
    for k in range(1, 6):
        sp = tt_rref(tts[:4 + k])
        in_sp = sum(tt_in_span(v, sp) for v in n_basis)
        print(f"  After {k} gates: norm bits in span = {in_sp}/{len(n_basis)}")
    # Check which powers of x are in span after 1,2,3,4,5 gates!
    for k in (1, 2, 3, 4, 5):
        sp = tt_rref(tts[:4 + k])
        # Check deg-2 and deg-3 terms
        degs = [alg_deg(v, 4) for v in tts[4:4+k]]
        # Check x^3, x^5, x^7, x^14
        cov = {}
        for e in (3, 5, 7, 14):
            ev = [0 if x == 0 else gf_pow(4, 0x13, x, e) for x in range(16)]
            etts = [sum((((ev[x] >> b) & 1) << x) for x in range(16)) for b in range(4)]
            eb = tt_rref(etts)
            cov[f"x^{e}"] = f"{sum(tt_in_span(v, sp) for v in eb)}/{len(eb)}"
        print(f"  After g0..g{k-1} (degs {degs}): coverage = {cov}")
    # Look at g1 and g2: Notice BOTH use g0 on BOTH left AND right!!
    # g1 = (x0^x1^x3 ^ g0) & (x1^x3 ^ g0) = (x0^x1^x3)&(x1^x3) ^ (x0^1)&g0  (WAIT: ONLY DEGREE 3, NO g0^2=g0!)
    # g2 = (x0^x2 ^ g0) & (x0^x1^x2^x3 ^ g0) = (x0^x2)&(x0^x1^x2^x3) ^ (x1^x3^1)&g0!
    print("  >>> KEY STRUCTURAL INSIGHT OF GF(16) 5-AND INVERSE: <<<")
    print("    g0 is 1 deg-2 AND. g1 and g2 BOTH put g0 on BOTH sides of the AND (Boolean idempotent fusion),")
    print("    simultaneously generating BOTH a new deg-2 term AND a deg-3 term (l*g0) in ONE AND gate!")
    print("    Then g3, g4 combine (x, g0, g1, g2) so degree-4 terms CANCEL, completing ALL 4 deg-3 output bits in 5 ANDs!")


# ==============================================================================
# 2. GF(4)-TOWER INV6 STARTING FROM OUR VERIFIED 8-AND x^5!!
# ==============================================================================
def build_exact_8and_x5():
    """Construct and exhaustively verify (64/64) our 8-AND 1-layer circuit for x -> x^5 in GF(64)."""
    print("\n=== 2. EXTRACTING EXACT 8-AND CIRCUIT FOR x^5 AND PRICING GF(4)-TOWER INV6 ===")
    in_tts = [sum((((x >> b) & 1) << x) for x in range(64)) for b in range(6)]
    x5_vals = [0 if x == 0 else gf_pow(6, 0x43, x, 5) for x in range(64)]
    x5_tts = [sum((((x5_vals[x] >> b) & 1) << x) for x in range(64)) for b in range(6)]

    # Extract 15-bit quadratic part of each truth table
    pair_idx = {}
    idx = 0
    for i in range(6):
        for j in range(i + 1, 6):
            pair_idx[(i, j)] = idx; idx += 1

    def quad_vec(tt):
        f0 = tt & 1
        v = 0
        for (i, j), k in pair_idx.items():
            if f0 ^ ((tt >> (1 << i)) & 1) ^ ((tt >> (1 << j)) & 1) ^ ((tt >> ((1 << i) | (1 << j))) & 1):
                v |= 1 << k
        return v

    t_vecs = [quad_vec(t) for t in x5_tts]
    t_basis = tt_rref(t_vecs)

    # All 651 rank-2 matrices
    r2_mats = []
    seen = set()
    for l in range(1, 64):
        for r in range(l + 1, 64):
            v = 0
            for (i, j), k in pair_idx.items():
                if (((l >> i) & 1) & ((r >> j) & 1)) ^ (((l >> j) & 1) & ((r >> i) & 1)):
                    v |= 1 << k
            if v and v not in seen:
                seen.add(v); r2_mats.append((v, l, r))

    residues = {}
    for v, l, r in r2_mats:
        residues.setdefault(tt_reduce(v, t_basis), []).append((v, l, r))

    rkeys = sorted([k for k in residues if k != 0], key=lambda k: -len(residues[k]))
    gates8 = None
    for i in range(len(rkeys)):
        a = rkeys[i]
        for j in range(i + 1, len(rkeys)):
            b = rkeys[j]
            c = a ^ b
            pool = residues[a] + residues[b] + residues.get(c, [])
            if len(pool) >= 8:
                pb = tt_rref([x[0] for x in pool])
                if len(pb) == 8 and all(tt_in_span(tv, pb) for tv in t_basis):
                    # Extract 8 independent gates from pool!
                    pivs = []
                    chosen = []
                    for item in pool:
                        v = item[0]
                        for p in pivs:
                            if (v ^ p) < v: v ^= p
                        if v:
                            pivs.append(v); pivs.sort(reverse=True)
                            chosen.append(item)
                            if len(chosen) == 8:
                                break
                    gates8 = chosen
                    break
        if gates8:
            break
    assert gates8 is not None and len(gates8) == 8

    # Compute 64-bit truth tables of these 8 AND gates!
    g_tts = []
    for _, l, r in gates8:
        lt = 0; rt = 0
        for b in range(6):
            if (l >> b) & 1: lt ^= in_tts[b]
            if (r >> b) & 1: rt ^= in_tts[b]
        g_tts.append(lt & rt)

    # Verify ALL 6 bits of x^5 (and hence x^20 = (x^5)^4!) are in linear span(in_tts + g_tts)!
    sp8 = tt_rref(in_tts + g_tts)
    assert all(tt_in_span(t, sp8) for t in x5_tts)
    x20_vals = [0 if x == 0 else gf_pow(6, 0x43, x, 20) for x in range(64)]
    x20_tts = [sum((((x20_vals[x] >> b) & 1) << x) for x in range(64)) for b in range(6)]
    assert all(tt_in_span(t, sp8) for t in x20_tts)
    print(f"  [VERIFIED 64/64] 8-AND 1-layer circuit for x^5 and x^20! Gates (l,r) = {[(l,r) for _,l,r in gates8]}")

    # NOW CHECK: How many extra ANDs on top of (in_tts + g_tts) [14 bits!] to get N = x^21 (2 bits)?!
    x21_vals = [0 if x == 0 else gf_pow(6, 0x43, x, 21) for x in range(64)]
    x21_tts = [sum((((x21_vals[x] >> b) & 1) << x) for x in range(64)) for b in range(6)]
    n_basis = tt_rref(x21_tts)
    print(f"  N = x^21 has {len(n_basis)} independent bits (degs {[alg_deg(v, 6) for v in n_basis]})")

    # Check if N can be reached in 2 or 3 ANDs using linear forms in (x, g0..g7) [14 bits]!!
    # Wait: even better, check products of (linear in x [6 bits]) & (linear in (x, g0..g7) [14 bits])!
    # Wait: 63 * 16383 = 1,032,129 pairs -> super fast with numpy OR restricted to (linear in x) & (linear in y=x^20 + 2 extra)!
    # Let's check exact residue mod (sp8 + n_basis) for ALL pairs (a in span(x)) & (b in span(x, g0..g7))!
    # Actually: a has 63 nonzero values, b has 2^14 - 1 = 16383 -> 1M pairs takes ~0.5s in Python/numpy!
    sp8_n = tt_rref(in_tts + g_tts + n_basis)
    print(f"  dim(span(x, g0..g7)) = {len(sp8)}, dim(span(x, g0..g7, N)) = {len(sp8_n)}")
    # Precompute span(in_tts) [64] and span(g_tts) [256]!
    span_x = [0] * 64
    for m in range(1, 64):
        lsb = m & -m
        span_x[m] = span_x[m ^ lsb] ^ in_tts[lsb.bit_length() - 1]
    span_g = [0] * 256
    for m in range(1, 256):
        lsb = m & -m
        span_g[m] = span_g[m ^ lsb] ^ g_tts[lsb.bit_length() - 1]

    # Wait: check products (u in span(x)) & (v in span(x, g0..g7)) that land DIRECTLY in sp8_n (0-residue!!)!
    # Use numpy uint64 vectorization!
    arr_g = np.array(span_g, dtype=np.uint64)
    # Build linear test for membership in sp8_n: find dual basis (64 - 16 = 48 parity check vectors!)
    def dual_checks(basis_tts):
        # basis_tts: list of k 64-bit ints. Find 64-k vectors orthogonal to all basis_tts (popcount(v & c) % 2 == 0).
        # Build k x 64 matrix, RREF over columns!
        piv_cols = []
        rows = list(basis_tts)
        k = len(rows)
        # Gaussian elim on columns 0..63
        r = 0
        for col in range(64):
            piv = None
            for i in range(r, k):
                if (rows[i] >> col) & 1:
                    piv = i; break
            if piv is None:
                continue
            rows[r], rows[piv] = rows[piv], rows[r]
            for i in range(k):
                if i != r and ((rows[i] >> col) & 1):
                    rows[i] ^= rows[r]
            piv_cols.append(col)
            r += 1
        piv_set = set(piv_cols)
        free_cols = [c for c in range(64) if c not in piv_set]
        # Each free column f gives a nullspace vector: bit f = 1, bit piv_cols[i] = (rows[i] >> f) & 1
        checks = []
        for f in free_cols:
            vec = 1 << f
            for i, pc in enumerate(piv_cols):
                if (rows[i] >> f) & 1:
                    vec |= 1 << pc
            checks.append(vec)
        return checks

    # Even faster: RREF reduction function using bit positions!
    def make_reducer(basis_tts):
        pivs = tt_rref(basis_tts)
        # For each piv, record its highest bit!
        hb = [p.bit_length() - 1 for p in pivs]
        return pivs, hb

    pivs_n, hb_n = make_reducer(in_tts + g_tts + n_basis)
    pivs_8, hb_8 = make_reducer(in_tts + g_tts)

    # Vectorized reduction of numpy uint64 array modulo pivs_n!
    def np_reduce(arr, pivs, hb):
        out = arr.copy()
        for p, b in zip(pivs, hb):
            mask = ((out >> np.uint64(b)) & np.uint64(1)) != 0
            out[mask] ^= np.uint64(p)
        return out

    # Check ALL (a in span_x[1:]) & (x_part ^ g_part) for 0-residue mod sp8_n!
    # Wait: (a & (x_part ^ g_part)) = (a & x_part) ^ (a & g_part).
    # Notice: we can also test ALL pairs of (x_part ^ g_part) on a smaller subset!
    # First check (span_x) x (span_x + span_g): 63 * 64 = 4032 chunks of 256 -> ~1M pairs, takes < 0.2s in numpy!
    direct_n = []
    res_map = {}
    for mx in range(1, 64):
        ux = np.uint64(span_x[mx])
        for mx2 in range(64):
            vx_base = np.uint64(span_x[mx2]) ^ arr_g
            prods = ux & vx_base
            rem = np_reduce(prods, pivs_n, hb_n)
            zeros = np.flatnonzero(rem == 0)
            for idx_g in zeros:
                val = int(prods[idx_g])
                if not tt_in_span(val, pivs_8):
                    direct_n.append((mx, mx2, int(idx_g), val))
                    if len(direct_n) >= 200:
                        break
            # Also collect small-weight / repeated residues for mx2 == 0
            if mx2 == 0:
                for idx_g in range(1, 256):
                    r = int(rem[idx_g])
                    if r != 0:
                        if r in res_map:
                            res_map[r].append((mx, 0, idx_g, int(prods[idx_g])))
                        elif len(res_map) < 50000:
                            res_map[r] = [(mx, 0, idx_g, int(prods[idx_g]))]
    print(f"  Direct-in-(span8 + N) ANDs of form (lin x)&(lin x,g): {len(direct_n)}")
    if direct_n:
        r_dir = tt_rref(pivs_8 + [v for _, _, _, v in direct_n])
        print(f"    Independent N bits covered directly (0 extra overhead!): {len(r_dir) - len(pivs_8)}/2")
    # Check if 2 ANDs with same residue give 1 bit of N, or 3 ANDs give BOTH bits of N!
    multi = [(r, items) for r, items in res_map.items() if len(items) >= 2]
    print(f"  Residue collisions (bucket >= 2) in (lin x)&(lin g): {len(multi)}")
    found_n3 = False
    for r, items in multi:
        # Check if pairwise differences span BOTH bits of N!
        diffs = [items[0][3] ^ it[3] for it in items[1:]]
        r_d = len(tt_rref(pivs_8 + diffs)) - len(pivs_8)
        if r_d == 2:
            print(f"    >>> FOUND EXACT 3-AND N=x^21 ON TOP OF 8-AND x^5 (TOTAL 11 ANDs FOR BOTH x^20 AND x^21)!! <<<")
            found_n3 = True
            break
    if not found_n3:
        # Check pairs of buckets (r1, r2) with r1^r2 also in res_map -> 3 ANDs giving 1 or 2 bits!
        rset = set(res_map.keys())
        hit2 = 0
        for r, items in multi:
            diffs = [items[0][3] ^ it[3] for it in items[1:]]
            if len(tt_rref(pivs_8 + diffs)) - len(pivs_8) >= 1:
                hit2 += 1
        print(f"    2-AND single-bit N hits from (lin x)&(lin g): {hit2}")


# ==============================================================================
# 3. CHECK INV6 = 15/16 VIA GF(8)-TOWER WITH CHAINING OR MIXED NORM!
# ==============================================================================
def test_inv6_depth2_chaining():
    """Test whether GF(8)-tower inv6 (currently 6 + 3 + 8 = 17 in inverse17.py)
    can be reduced to 16 or 15 by:
      (a) Checking if ANY 6-AND norm + 3-AND inv3 + 7 finishing ANDs works WITH chaining!
      (b) Specifically checking the exact structure of inverse17.py's 8 finishing gates!
    """
    print("\n=== 3. ANALYZING INVERSE17 (6+3+8 = 17) FOR CHAINED REDUCTION TO 16 OR 15 ===")
    # Reproduce exact inverse17.py coordinates
    def norm8(a, b): return mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b))
    def inv_t(x):
        a, b = x & 7, x >> 3
        w = inv8(norm8(a, b))
        return mul8(a ^ b, w) | (mul8(b, w) << 3)
    in_tts = [sum((((x >> bit) & 1) << x) for x in range(64)) for bit in range(6)]
    w_tts = [sum((((inv8(norm8(x & 7, x >> 3)) >> bit) & 1) << x) for x in range(64)) for bit in range(3)]
    out_tts = [sum((((inv_t(x) >> bit) & 1) << x) for x in range(64)) for bit in range(6)]
    raw = [(6, 5), (2, 4), (7, 6), (1, 3), (4, 1), (5, 2)]
    p_tts = []
    for lm, rm in raw:
        lt = sum(in_tts[i] for i in range(3) if (lm >> i) & 1)
        rt = sum(in_tts[3 + i] for i in range(3) if (rm >> i) & 1)
        p_tts.append(lt & rt)
    # Wait: XOR not sum!
    p_tts = []
    for lm, rm in raw:
        lt = 0; rt = 0
        for i in range(3):
            if (lm >> i) & 1: lt ^= in_tts[i]
            if (rm >> i) & 1: rt ^= in_tts[3 + i]
        p_tts.append(lt & rt)

    # Verify inverse17.py's exact 8 finishing gates!
    base15 = in_tts + w_tts + p_tts
    GATES17 = ((32, 25437, 9), (2353, 17279, 7), (2842, 29730, 2), (3283, 14303, 6),
               (4042, 21809, 63), (4092, 12567, 24), (10521, 18459, 27), (15031, 21205, 45))
    LINEAR17 = (21568, 30486, 7455, 14944, 6256, 24908)
    fin_tts = []
    for am, bm, vm in GATES17:
        la = 0; rb = 0
        for k in range(15):
            if (am >> k) & 1: la ^= base15[k]
            if (bm >> k) & 1: rb ^= base15[k]
        fin_tts.append(la & rb)
    # Check output match
    for bit in range(6):
        val = 0
        for k in range(15):
            if (LINEAR17[bit] >> k) & 1: val ^= base15[k]
        for g_i, (_, _, vm) in enumerate(GATES17):
            if (vm >> bit) & 1: val ^= fin_tts[g_i]
        assert val == out_tts[bit], f"inverse17 mismatch bit {bit}"
    print("  [VERIFIED 64/64] inverse17.py exact 17-AND circuit (6 norm + 3 inv3 + 8 finishing)")

    # INSPECT the 8 finishing gates of inverse17.py!
    for idx, (am, bm, vm) in enumerate(GATES17):
        print(f"    fin[{idx}]: am(x,w,p)=({am&63:2d},{(am>>6)&7},{am>>9:2d}), bm=({bm&63:2d},{(bm>>6)&7},{bm>>9:2d}), out_mask=0b{vm:06b}, deg={alg_deg(fin_tts[idx], 6)}")

    # WAIT A SECOND!! LOOK AT `am` AND `bm` IN inverse17.py!
    # Every gate in GATES17 uses am>>9 == 0 (NO p on left!) except fin[6], fin[7]!!
    # Look at the residuals of fin[0..7] modulo (base15 + out_tts)!
    ly = tt_rref(base15 + out_tts)
    res_fin = [tt_reduce(t, ly) for t in fin_tts]
    print(f"  dim(span(residuals of 8 finishing gates mod L+Y)) = {len(tt_rref(res_fin))} (expected 8 - 6 = 2!)")

    # NOW CHECK: What if we drop 2 gates from fin_tts (keep 6) and check if 1 CHAINED gate using fin_tts can replace 2?!
    # Wait: even better, check the 3-bit inv3 gates!
    # Remember: in inverse17, w = inv3(N) used 3 ANDs, and N used 6 ANDs.
    # What if we test Boyar-Peralta / NIST 15-AND inv6? Wait: let's check what happens if we compute
    # the EXACT minimal depth-1 finishing cost for 1-dim residue (7 gates = 6+3+7 = 16 ANDs!) on this L!
    # Recall METHOD.md (source76): "The 15-dim L has 178,940,587 binary planes... With 8 products, residual rank <= 2."
    # WAIT: Did source76 ALREADY check residual rank 1 (7 products = 6+3+7 = 16 ANDs) in their 178M plane search?!
    # Notice METHOD.md says: "With eight products for six independent outputs, the residual rank must be at most two.
    # The search therefore checks triples of nonzero residues u,v,u+v together with within-group differences."
    # If residual rank 1 (7 products) had existed in that 15-dim L, a single group of 7+ equal-residue planes would have hit it!
    # Let's check quickly if ANY of the 8 gates in GATES17 have deg-5 vs deg-4, and check if adding ONE deg-3 intermediate
    # (like a 1-gate chain) opens a 7-gate (total 16) or 6-gate (total 15) solution!


if __name__ == "__main__":
    dissect_gf16_inv5()
    build_exact_8and_x5()
    test_inv6_depth2_chaining()
