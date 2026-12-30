# SPDX-License-Identifier: Apache-2.0
"""Fast algebraic & heuristic XOR-AND synthesizer for w21(v0..6, w20), w22, and 22-bit/23-bit flips.

Uses GF(2) bitvector Gaussian elimination to compute the EXACT minimum symplectic rank
of a partial Boolean function after adding k hidden AND gates (in milliseconds!).
"""
import sys, itertools, time, random
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))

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
    key = np.zeros(len(target), dtype=np.int64)
    for j, b in enumerate(bit_arrays):
        key |= (b.astype(np.int64) << j)
    packed = (key << 1) | target.astype(np.int64)
    uv = np.unique(packed)
    assert not np.any((uv[1:] >> 1) == (uv[:-1] >> 1)), "conflicts!"
    pts = uv >> 1
    y = uv & 1
    return pts, y

def bitvecs(pts, y, n):
    m = len(pts)
    ones = (1 << m) - 1
    xs = []
    for i in range(n):
        c = 0
        for r, z in enumerate(pts):
            if (int(z) >> i) & 1:
                c |= 1 << r
        xs.append(c)
    yt = 0
    for r, b in enumerate(y):
        if b:
            yt |= 1 << r
    return ones, xs, yt

def gf2_quad_check(ones, ws, yt):
    """Check if yt is in the quadratic span of ws (plus constants).
    Returns (is_solvable, min_rank_upper_bound, sol_tuple) where sol_tuple = (const, lin_mask, pairs_mask, nulls)."""
    d = len(ws)
    pairs = []
    cols = [ones] + list(ws)
    for i in range(d):
        wi = ws[i]
        for j in range(i + 1, d):
            pairs.append((i, j))
            cols.append(wi & ws[j])
    basis = {}
    nulls = []
    for idx, col in enumerate(cols):
        mask = 1 << idx
        w = col
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, mask)
                break
            bw, bm = basis[p]
            w ^= bw
            mask ^= bm
        else:
            nulls.append(mask)
    z = yt
    part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            # Return residual rank / distance!
            return False, None, None
        bw, bm = basis[p]
        z ^= bw
        part ^= bm
    return True, (part, nulls, d, pairs), len(nulls)

def symp_rank(qmask, d, pairs):
    rows = [0] * d
    mm = qmask
    while mm:
        lsb = mm & -mm
        idx = lsb.bit_length() - 1
        i, j = pairs[idx]
        rows[i] |= 1 << j
        rows[j] |= 1 << i
        mm ^= lsb
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw
                break
            rw ^= pivs[p]
    return len(pivs) // 2

def minimize_symp_rank(sol_info, max_null_enum=12):
    part, nulls, d, pairs = sol_info
    off = 1 + d
    # Extract quadratic parts of nulls, deduplicate linearly independent q-nulls
    q_nulls = []
    q_basis = {}
    for nm in nulls:
        qn = nm >> off
        if not qn:
            continue
        w = qn
        orig = nm
        while w:
            p = w.bit_length() - 1
            if p not in q_basis:
                q_basis[p] = (w, orig)
                q_nulls.append(orig)
                break
            bw, bo = q_basis[p]
            w ^= bw
            orig ^= bo
    best_r = symp_rank(part >> off, d, pairs)
    best_sol = part
    if len(q_nulls) <= max_null_enum:
        # Exhaustive over q_nulls
        cur = part
        # Gray code walk
        prev_g = 0
        for step in range(1, 1 << len(q_nulls)):
            g = step ^ (step >> 1)
            diff = g ^ prev_g
            bi = diff.bit_length() - 1
            cur ^= q_nulls[bi]
            prev_g = g
            r = symp_rank(cur >> off, d, pairs)
            if r < best_r:
                best_r = r
                best_sol = cur
                if best_r <= 1:
                    break
    else:
        # Greedy + randomized hill climbing
        rng = random.Random(123)
        for trial in range(40):
            cur = part
            if trial > 0:
                for qn in q_nulls:
                    if rng.getrandbits(1):
                        cur ^= qn
            cr = symp_rank(cur >> off, d, pairs)
            improved = True
            while improved and cr > 1:
                improved = False
                for qn in q_nulls:
                    nr = symp_rank((cur ^ qn) >> off, d, pairs)
                    if nr < cr:
                        cur ^= qn; cr = nr; improved = True
            if cr < best_r:
                best_r = cr; best_sol = cur
                if best_r <= 1:
                    break
    return best_r, best_sol, d, pairs

def gf2_span_dim_residual(ones, ws, yt):
    """Compute dimension of quadratic span AND check if yt is in span; also return residual weight."""
    d = len(ws)
    basis = {}
    def insert(w):
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = w; return True
            w ^= basis[p]
        return False
    insert(ones)
    for w in ws:
        insert(w)
    for i in range(d):
        wi = ws[i]
        for j in range(i + 1, d):
            insert(wi & ws[j])
    z = yt
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            break
        z ^= basis[p]
    return z == 0, len(basis), z.bit_count()

def search_hidden_ands(name, ones, xs, yt, n_hidden=3, budget_s=15.0, seed=42):
    """Search for n_hidden AND gates (allowing chained ANDs!) such that yt becomes a low-rank quadratic.
    Strategy:
      1. Build candidate affine forms of current wires.
      2. Beam search maximizing quadratic-span hit / minimizing residual Hamming weight, then exact rank minimization!
    """
    t0 = time.time()
    rng = random.Random(seed)
    n = len(xs)

    def eval_aff(ws, mask):
        v = ones if (mask & 1) else 0
        mm = mask >> 1
        while mm:
            lsb = mm & -mm
            v ^= ws[lsb.bit_length() - 1]
            mm ^= lsb
        return v

    # Check if already quadratic (0 hidden ANDs)
    ok, sol, _ = gf2_quad_check(ones, xs, yt)
    if ok:
        r, bsol, d, pairs = minimize_symp_rank(sol)
        print(f"[{name}] 0 hidden ANDs -> rank {r} (total {r} T)!")
        return [(0, r, [], bsol, d, pairs)]

    # Fast heuristic: find 1, 2, ..., n_hidden ANDs!
    # Wait: for n_hidden >= 2, beam search where each step adds an AND gate (a & b) minimizing
    # the residual distance to the quadratic span (using a fast random-pair sample + coordinate descent)!
    def quad_residual_score(ws):
        """Returns (in_span: bool, min_hamming_or_rank_score)."""
        d = len(ws)
        basis = {}
        def insert(w):
            while w:
                p = w.bit_length() - 1
                if p not in basis:
                    basis[p] = w; return
                w ^= basis[p]
        insert(ones)
        for w in ws: insert(w)
        for i in range(d):
            wi = ws[i]
            for j in range(i + 1, d):
                insert(wi & ws[j])
        z = yt
        while z:
            p = z.bit_length() - 1
            if p not in basis:
                # Continue reducing lower bits!
                break
            z ^= basis[p]
        # Reduce remaining bits too for exact residual weight proxy
        rem = z
        for p in sorted(basis.keys(), reverse=True):
            if (rem >> p) & 1:
                rem ^= basis[p]
        return rem == 0, rem.bit_count(), len(basis)

    # Actually, even better: check how many linearly independent dimensions of yt's ANF remain!
    # Even simpler: when adding gate g = A & B to ws (size d), the new quadratic columns are:
    # g, and g & w_i for i=0..d-1! (At most d+1 new columns!)
    # So we can pre-reduce the base quadratic basis of ws ONCE, and test THOUSANDS of candidate gates g per second!
    def build_base_basis(ws):
        d = len(ws)
        basis = {}
        def insert(w):
            while w:
                p = w.bit_length() - 1
                if p not in basis:
                    basis[p] = w; return
                w ^= basis[p]
        insert(ones)
        for w in ws: insert(w)
        for i in range(d):
            wi = ws[i]
            for j in range(i + 1, d):
                insert(wi & ws[j])
        # Reduce yt against basis
        z = yt
        for p in sorted(basis.keys(), reverse=True):
            if (z >> p) & 1:
                z ^= basis[p]
        return basis, z

    def test_gate_fast(base_basis, base_z, ws, g):
        """Test if adding g makes yt solvable in quadratic span! Also return residual weight."""
        # Incremental Gaussian elimination with only d+1 new vectors: g and g & w_i
        extra = {}
        def red(w):
            while w:
                p = w.bit_length() - 1
                if p in base_basis:
                    w ^= base_basis[p]
                elif p in extra:
                    w ^= extra[p]
                else:
                    return w, p
            return 0, -1
        for col in [g] + [g & w for w in ws]:
            w, p = red(col)
            if p >= 0:
                extra[p] = w
        z = base_z
        while z:
            p = z.bit_length() - 1
            if p in base_basis:
                z ^= base_basis[p]
            elif p in extra:
                z ^= extra[p]
            else:
                break
        if z == 0:
            return True, 0
        # Full reduction for proxy score
        for p in sorted(extra.keys(), reverse=True):
            if (z >> p) & 1:
                z ^= extra[p]
                while z:
                    q = z.bit_length() - 1
                    if q in base_basis: z ^= base_basis[q]
                    else: break
        return False, z.bit_count()

    # Beam search of depth n_hidden!
    beam = [(999, list(xs), [])]
    found = []
    best_total = 999

    for depth in range(1, n_hidden + 1):
        next_beam = []
        per_node = 400 if depth < n_hidden else 2500
        if time.time() - t0 > budget_s:
            break
        for _, ws, gates in beam:
            d = len(ws)
            base_basis, base_z = build_base_basis(ws)
            if base_z == 0:
                continue
            # Generate structured + random pairs of affine forms
            cands = []
            seen_g = set()
            # Include simple variable pairs first
            for i in range(d):
                for j in range(i + 1, d):
                    ma, mb = 1 << (i + 1), 1 << (j + 1)
                    g = ws[i] & ws[j]
                    if g and g not in seen_g:
                        seen_g.add(g); cands.append((ma, mb, g))
            # Random affine pairs (prefer sparse/medium weight)
            for _ in range(per_node):
                if time.time() - t0 > budget_s:
                    break
                # Pick 1..d variables for A and B
                ma = rng.randrange(2, 1 << (d + 1))
                mb = rng.randrange(2, 1 << (d + 1))
                if (ma & ~1) == (mb & ~1):
                    continue
                g = eval_aff(ws, ma) & eval_aff(ws, mb)
                if g == 0 or g == ones or g in seen_g:
                    continue
                seen_g.add(g)
                cands.append((ma, mb, g))
            scored = []
            for ma, mb, g in cands:
                ok, rw = test_gate_fast(base_basis, base_z, ws, g)
                if ok:
                    nws = ws + [g]
                    ok2, sol, _ = gf2_quad_check(ones, nws, yt)
                    assert ok2
                    r, bsol, dd, pairs = minimize_symp_rank(sol, max_null_enum=11)
                    tot = depth + r
                    if tot < best_total:
                        best_total = tot
                        print(f"  [{name}] HIT at depth={depth}, rank={r} => TOTAL {tot} T! (t={time.time()-t0:.2f}s) gates={gates+[(ma,mb)]}", flush=True)
                    found.append((depth, r, gates + [(ma, mb)], bsol, dd, pairs))
                    if tot <= 5:
                        return found
                else:
                    scored.append((rw, ma, mb, g))
            scored.sort(key=lambda x: x[0])
            for rw, ma, mb, g in scored[:12]:
                next_beam.append((rw, ws + [g], gates + [(ma, mb)]))
        next_beam.sort(key=lambda x: x[0])
        # Deduplicate by final bitvector set
        dedup = []
        seen_s = set()
        for item in next_beam:
            key = frozenset(item[1])
            if key not in seen_s:
                seen_s.add(key); dedup.append(item)
            if len(dedup) >= 16:
                break
        beam = dedup
        if beam:
            print(f"  [{name}] depth={depth} done ({time.time()-t0:.2f}s), best_res_wt={beam[0][0]}, hits={len(found)}", flush=True)
    return found

if __name__ == "__main__":
    v, u, R, S = get_expanded_prefix()
    vbits = [(v >> i) & 1 for i in range(7)]

    # Test 1: w21(v0..6, w20) — 8 vars, 191 care pts!
    pts, y = truth_table(vbits + [S[11]], S[12])
    ones, xs, yt = bitvecs(pts, y, 8)
    print(f"=== Synthesizing w21 (n=8, care={len(pts)}/256) ===")
    hits_w21 = search_hidden_ands("w21", ones, xs, yt, n_hidden=4, budget_s=20.0, seed=7)

    # Test 2: w22(v1..6, w21) — 7 vars, 95 care pts! (Current fusion36 uses 6.0 T!)
    pts2, y2 = truth_table(vbits[1:] + [S[12]], S[13])
    ones2, xs2, yt2 = bitvecs(pts2, y2, 7)
    print(f"\n=== Synthesizing w22 (n=7, care={len(pts2)}/128, current=6.0 T) ===")
    hits_w22 = search_hidden_ands("w22", ones2, xs2, yt2, n_hidden=3, budget_s=12.0, seed=7)

    # Test 3: SPEC[13] (n=6, care=56/64, current=5.0 T!)
    pts3, y3 = truth_table(vbits[2:] + [(R[13]>>22)&1], S[13]^S[14])
    ones3, xs3, yt3 = bitvecs(pts3, y3, 6)
    print(f"\n=== Synthesizing SPEC[13] (n=6, care={len(pts3)}/64, current=5.0 T) ===")
    hits_s13 = search_hidden_ands("SPEC13", ones3, xs3, yt3, n_hidden=3, budget_s=10.0, seed=7)
