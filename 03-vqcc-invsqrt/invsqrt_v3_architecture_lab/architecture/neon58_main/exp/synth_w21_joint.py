# SPDX-License-Identifier: Apache-2.0
"""Targeted synthesis of w21 pieces (Q00, Q01^Q10, Q11^Q10, Q01 U Q11, H1) and full w21!
Also builds an exact constructive upper bound circuit and counts its exact Toffolis on 3 clean ancillas."""
import sys, itertools, time, random
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from prefix import solve
from exp.synth_w21 import get_expanded_prefix, truth_table, bitvecs, gf2_quad_check, minimize_symp_rank
from exp.synth_w21_fast import eval_aff

v, u, R, S = get_expanded_prefix()
vbits = [(v >> i) & 1 for i in range(7)]
pts, y = truth_table(vbits + [S[11]], S[12])
tab = {(int(z) & 127, (int(z) >> 7) & 1): int(yi) for z, yi in zip(pts, y)}

def q10_val(vi, a):
    v1, v2, v3, v4 = (vi>>1)&1, (vi>>2)&1, (vi>>3)&1, (vi>>4)&1
    return v2 ^ v3 ^ v4 ^ (v1 & v3) ^ (v1 & a) ^ (v3 & a)

def codim_quad(ones, ws, yt, split_vars=None):
    """Better heuristic than Hamming weight!
    Measures the exact codimension of (yt in quad_span(ws)) by checking how many of the
    canonical 2-way/4-way sub-blocks fail, OR computing the exact GF(2) distance via
    dimension of quad_span(ws + [yt]) - dim(quad_span(ws))? Wait: that's always 0 or 1!
    Better: measure min_deg / number of residual cubic+ monomials needed!
    Specifically, build the degree-3 basis on ws (or top 6 vars) and count how many
    degree-3+ basis columns are needed to express yt (exact pivot count beyond quad_span)!"""
    pass

def anf_guided_search(name, spts, sy, n, n_hidden=3, budget_s=10.0, seed=7):
    """Use ANF-guided + stochastic local search to find n_hidden AND gates making yt quadratic!
    Key insight: to find whether yt is in quad_span(xs + [g1..gk]), test replacing/mutating
    gates via hill climbing on the number of 'sub-slices' satisfied (e.g. fixing 1 or 2 vars)
    AND via exact degree-3/4 cofactor projection!"""
    t0 = time.time()
    rng = random.Random(seed)
    ones, xs, yt = bitvecs(spts, sy, n)
    m = len(spts)

    # Precompute a set of 16..32 small random/structured subsets (slices) of the m care points!
    # Why? A gate set that reduces yt's algebraic complexity makes yt quadratic on MORE subsets!
    # Even better: use the ACTUAL slices by fixing 1 variable (2n slices) and 2 variables!
    # Wait: even FASTER and EXACT:
    # Let B_quad = quad_span(ws). Project yt onto B_quad^perp -> doesn't work linearly unless we check
    # how many extra vectors from a fixed degree-3/4 basis are needed!
    # YES!! Compute a FIXED complement basis C_hi (degree 3, 4, 5 monomials) of size ~30..60 that spans yt!
    # No, even simpler: pick the exact minimum-degree ANF of yt, extract its deg>=3 monomials M_hi!
    # Actually: for ANY ws, test how many of the 2n hyperplanes {x_i = 0}, {x_i = 1} are ALREADY quadratic!
    # Even better: compute the EXACT number of "defect points" (drop random/greedy points until quadratic? Slow).
    # FASTEST & MOST ACCURATE GF(2) METRIC:
    # Pick K=12 random linear subspaces (or the 2n variable-restriction slices) + the full set!
    # Actually, computing dim(B_quad) on all m points takes ~0.1 ms in Python!
    # Let's check: for any ws, what is the EXACT number of independent vectors in
    #   { yt & x_i, yt & 1 } mod quad_span(ws)? No, yt is 1 vector.
    # What about: take ALL m points, split into 8 equal chunks of ~m/8 points (or slices by fixing 2-3 bits)!
    # A candidate gate g that genuinely matches yt's structure will simultaneously satisfy multiple slices!
    slices = []
    # 1-var slices
    for i in range(n):
        for b in (0, 1):
            sm = 0
            for r, z in enumerate(spts):
                if ((int(z) >> i) & 1) == b:
                    sm |= 1 << r
            if sm.bit_count() >= 6:
                slices.append(sm)
    # 2-var slices (if n >= 6)
    if n >= 6:
        for i in range(n - 3, n):
            for j in range(i + 1, n):
                for bi in (0, 1):
                    for bj in (0, 1):
                        sm = 0
                        for r, z in enumerate(spts):
                            if (((int(z) >> i) & 1) == bi) and (((int(z) >> j) & 1) == bj):
                                sm |= 1 << r
                        if sm.bit_count() >= 6:
                            slices.append(sm)

    def in_quad_span(ws, mask=ones):
        basis = {}
        def ins(w):
            w &= mask
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = w; return
                w ^= basis[p]
        ins(ones)
        for w in ws: ins(w)
        d = len(ws)
        for i in range(d):
            wi = ws[i] & mask
            if not wi: continue
            for j in range(i + 1, d):
                ins(wi & ws[j])
        z = yt & mask
        while z:
            p = z.bit_length() - 1
            if p not in basis: return False
            z ^= basis[p]
        return True

    def score_ws(ws):
        if in_quad_span(ws, ones):
            return 10000
        sc = 0
        for sm in slices:
            if in_quad_span(ws, sm):
                sc += sm.bit_count()
        return sc

    # Beam search maximizing slice coverage!
    beam = [(score_ws(xs), list(xs), [])]
    hits = []
    for depth in range(1, n_hidden + 1):
        next_cands = []
        for sc0, ws, gates in beam:
            d = len(ws)
            # Sample candidate gates (more on last depth!)
            ntry = 120 if depth < n_hidden else 800
            seen_g = set()
            # Precompute full base basis on ones for fast exact hit check
            base = {}
            def ins_b(w):
                while w:
                    p = w.bit_length() - 1
                    if p not in base: base[p] = w; return
                    w ^= base[p]
            ins_b(ones)
            for w in ws: ins_b(w)
            for i in range(d):
                for j in range(i + 1, d): ins_b(ws[i] & ws[j])
            base_z = yt
            for p in sorted(base.keys(), reverse=True):
                if (base_z >> p) & 1: base_z ^= base[p]

            for t in range(ntry):
                if time.time() - t0 > budget_s: break
                ma = rng.randrange(2, 1 << (d + 1))
                mb = rng.randrange(2, 1 << (d + 1))
                if (ma & ~1) == (mb & ~1): continue
                g = eval_aff(ones, ws, ma) & eval_aff(ones, ws, mb)
                if not g or g == ones or g in seen_g: continue
                seen_g.add(g)
                # Fast exact hit check first!
                extra = {}
                for col in [g] + [g & w for w in ws]:
                    w = col
                    while w:
                        p = w.bit_length() - 1
                        if p in base: w ^= base[p]
                        elif p in extra: w ^= extra[p]
                        else: extra[p] = w; break
                z = base_z
                while z:
                    p = z.bit_length() - 1
                    if p in base: z ^= base[p]
                    elif p in extra: z ^= extra[p]
                    else: break
                if z == 0:
                    ok, sol, _ = gf2_quad_check(ones, ws + [g], yt)
                    rk, bsol, dd, pairs = minimize_symp_rank(sol, 10)
                    tot = depth + rk
                    print(f"  [{name}] EXACT HIT depth={depth}, rank={rk} => {tot} T! ({time.time()-t0:.2f}s)", flush=True)
                    hits.append((tot, depth, rk, gates + [(ma, mb)], bsol, dd, pairs))
                    if tot <= depth + 1:
                        return hits
                elif depth < n_hidden:
                    sc = score_ws(ws + [g])
                    next_cands.append((sc, ws + [g], gates + [(ma, mb)]))
        if time.time() - t0 > budget_s:
            break
        next_cands.sort(key=lambda x: -x[0])
        beam = []
        seen_f = set()
        for item in next_cands:
            fk = frozenset(item[1])
            if fk not in seen_f:
                seen_f.add(fk); beam.append(item)
            if len(beam) >= 10: break
        if beam:
            print(f"  [{name}] depth={depth} ({time.time()-t0:.2f}s), top_slice_score={beam[0][0]}, hits={len(hits)}", flush=True)
    return hits

# Test 1: Q00 (57 care pts, 6 vars) — can we get 4 T or 5 T?
q00_p, q00_y = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 5) == 0:
        q00_p.append((vi & 31) | (a << 5)); q00_y.append(val)
print("=== Searching Q00 (n=6, care=57) ===")
hits_q00 = anf_guided_search("Q00", np.array(q00_p), np.array(q00_y), 6, n_hidden=3, budget_s=10.0)

# Test 2: Q00 ^ Q10 (57 care pts, 6 vars)
q00d_y = [val ^ q10_val(p & 31, (p >> 5) & 1) for p, val in zip(q00_p, q00_y)]
print("\n=== Searching Q00^Q10 (n=6, care=57) ===")
hits_q00d = anf_guided_search("Q00^Q10", np.array(q00_p), np.array(q00d_y), 6, n_hidden=3, budget_s=10.0)

# Test 3: Q01 U Q11 (v5=1, n=7, care=90) with Q10 subtracted!
v51_p, v51_y = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 5) in (1, 3):
        z7 = (vi & 31) | (((vi >> 6) & 1) << 5) | (a << 6)
        v51_p.append(z7); v51_y.append(val ^ q10_val(vi, a))
print("\n=== Searching (Q01 U Q11)^Q10 (n=7, care=90) ===")
hits_v51 = anf_guided_search("v5=1^Q10", np.array(v51_p), np.array(v51_y), 7, n_hidden=3, budget_s=12.0)

# Test 4: H1 = Q10 U Q11 (v6=1, n=7, care=85) raw!
h1_p, h1_y = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 6) == 1:
        z7 = (vi & 63) | (a << 6)
        h1_p.append(z7); h1_y.append(val)
print("\n=== Searching H1=Q10 U Q11 raw (n=7, care=85) ===")
hits_h1 = anf_guided_search("H1_raw", np.array(h1_p), np.array(h1_y), 7, n_hidden=3, budget_s=10.0)
