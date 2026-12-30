# SPDX-License-Identifier: Apache-2.0
"""Fast slice-guided + coordinate-descent XOR-AND circuit finder for w21 (and H1, H0^H1, Q00^Q10).

Finds concrete, verified gate circuits with <= 10.5 T (aiming for 7..9 T) on 3 clean ancillas!
"""
import sys, itertools, time, random, json
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))

def get_w21_data():
    v = np.repeat(np.arange(128, dtype=np.int64), 256)
    u = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
    d = 257 + 2 * v
    use = (u <= (1 << 27) // (d - 1) + 16) & (u + 4095 >= -(1 << 27) // (d + 1) - 16)
    v, d, u = v[use], d[use], u[use]
    acc = (1 << 27) + u - 3 * d * (1 << 17)
    S = {}
    for t in range(16, 10, -1):
        S[t] = (acc >= 0).astype(np.int64)
        acc = acc - np.where(acc >= 0, d << t, -(d << t))
    key = v | (S[11] << 7)
    uv = np.unique((key << 1) | S[12])
    assert not np.any((uv[1:] >> 1) == (uv[:-1] >> 1))
    return uv >> 1, uv & 1

def bitvecs(pts, y, n):
    m = len(pts)
    ones = (1 << m) - 1
    xs = [0] * n
    for r, z in enumerate(pts):
        iz = int(z)
        bit = 1 << r
        for i in range(n):
            if (iz >> i) & 1:
                xs[i] |= bit
    yt = 0
    for r, b in enumerate(y):
        if b:
            yt |= 1 << r
    return ones, xs, yt

def eval_aff(ones, ws, mask):
    res = ones if (mask & 1) else 0
    mm = mask >> 1
    while mm:
        lsb = mm & -mm
        res ^= ws[lsb.bit_length() - 1]
        mm ^= lsb
    return res

def symp_rank(qmask, d, pairs):
    rows = [0] * d
    mm = qmask
    while mm:
        lsb = mm & -mm
        i, j = pairs[lsb.bit_length() - 1]
        rows[i] |= 1 << j
        rows[j] |= 1 << i
        mm ^= lsb
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs: pivs[p] = rw; break
            rw ^= pivs[p]
    return len(pivs) // 2

def quad_solve_min_rank(ones, ws, yt, max_enum=11):
    d = len(ws)
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    cols = [ones] + list(ws) + [ws[i] & ws[j] for i, j in pairs]
    basis = {}
    nulls = []
    for idx, col in enumerate(cols):
        mask = 1 << idx
        w = col
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, mask); break
            bw, bm = basis[p]
            w ^= bw; mask ^= bm
        else:
            nulls.append(mask)
    z = yt; part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis: return None
        bw, bm = basis[p]
        z ^= bw; part ^= bm
    off = 1 + d
    q_nulls = []
    qb = {}
    for nm in nulls:
        qn = nm >> off
        if not qn: continue
        w = qn; orig = nm
        while w:
            p = w.bit_length() - 1
            if p not in qb:
                qb[p] = (w, orig); q_nulls.append(orig); break
            bw, bo = qb[p]
            w ^= bw; orig ^= bo
    best_r = symp_rank(part >> off, d, pairs)
    best_sol = part
    if len(q_nulls) <= max_enum:
        cur = part; prev_g = 0
        for step in range(1, 1 << len(q_nulls)):
            g = step ^ (step >> 1)
            cur ^= q_nulls[(g ^ prev_g).bit_length() - 1]
            prev_g = g
            r = symp_rank(cur >> off, d, pairs)
            if r < best_r:
                best_r = r; best_sol = cur
                if best_r <= 1: break
    else:
        rng = random.Random(7)
        for tr in range(50):
            cur = part
            if tr > 0:
                for qn in q_nulls:
                    if rng.getrandbits(1): cur ^= qn
            cr = symp_rank(cur >> off, d, pairs)
            imp = True
            while imp and cr > 1:
                imp = False
                for qn in q_nulls:
                    nr = symp_rank((cur ^ qn) >> off, d, pairs)
                    if nr < cr: cur ^= qn; cr = nr; imp = True
            if cr < best_r:
                best_r = cr; best_sol = cur
                if best_r <= 1: break
    return best_r, best_sol, d, pairs

def factor_quadratic(sol, d, pairs):
    """Exact symplectic factorization of quadratic form (const, lin, pairs) into rank pairs (A_k, B_k) + lin."""
    off = 1 + d
    const = sol & 1
    lin = (sol >> 1) & ((1 << d) - 1)
    qmask = sol >> off
    # Alternating matrix M over GF(2)
    M = [0] * d
    for idx, (i, j) in enumerate(pairs):
        if (qmask >> idx) & 1:
            M[i] |= 1 << j
            M[j] |= 1 << i
    # Symplectic Gram-Schmidt: find i, j with M[i]>>j & 1
    prods = []
    while True:
        found = None
        for i in range(d):
            if M[i]:
                j = (M[i] & -M[i]).bit_length() - 1
                found = (i, j); break
        if found is None:
            break
        i, j = found
        # A = row j (contains i), B = row i (contains j)
        # Wait: A*B has cross term (u,v) iff (A_u B_v ^ A_v B_u) = 1.
        # Specifically for M symmetric with 0 diag:
        # Let u = M[i] (has bit j), v = M[j] (has bit i).
        # Then (u_a v_b ^ u_b v_a) matches M on row i and row j!
        # Note: u & v gives diagonal terms (x_k^2 = x_k) which fold into lin!
        u = M[j]  # has bit i
        v = M[i]  # has bit j
        prods.append((u << 1, v << 1))
        lin ^= (u & v)
        for a in range(d):
            ua = (u >> a) & 1
            va = (v >> a) & 1
            if ua: M[a] ^= v
            if va: M[a] ^= u
            M[a] &= ~(1 << a)  # clear diagonal
    return const, lin, prods

def verify_factored(ones, xs, yt, gates, const, lin, prods):
    ws = list(xs)
    for ma, mb in gates:
        ws.append(eval_aff(ones, ws, ma) & eval_aff(ones, ws, mb))
    out = ones if const else 0
    for i in range(len(ws)):
        if (lin >> i) & 1: out ^= ws[i]
    for ma, mb in prods:
        out ^= eval_aff(ones, ws, ma) & eval_aff(ones, ws, mb)
    return out == yt

def search_func(name, pts, y, n, n_hidden=3, budget_s=10.0, beam_w=10, seed=1, want_tot=None, fixed_first=None):
    t0 = time.time()
    rng = random.Random(seed)
    ones, xs, yt = bitvecs(pts, y, n)

    # Check depth 0
    res0 = quad_solve_min_rank(ones, xs, yt)
    if res0 is not None:
        r, bsol, dd, pairs = res0
        return (r, 0, r, [], bsol, dd, pairs)

    # Slices: 1-var and MSB 2-var
    slices = []
    for i in range(n):
        for b in (0, 1):
            sm = 0
            for r, z in enumerate(pts):
                if ((int(z) >> i) & 1) == b: sm |= 1 << r
            if sm.bit_count() >= 6: slices.append(sm)
    for i in range(max(0, n - 3), n):
        for j in range(i + 1, n):
            for bi in (0, 1):
                for bj in (0, 1):
                    sm = 0
                    for r, z in enumerate(pts):
                        if (((int(z) >> i) & 1) == bi) and (((int(z) >> j) & 1) == bj):
                            sm |= 1 << r
                    if sm.bit_count() >= 6: slices.append(sm)

    def in_quad(ws, mask):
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
            for j in range(i + 1, d): ins(wi & ws[j])
        z = yt & mask
        while z:
            p = z.bit_length() - 1
            if p not in basis: return False
            z ^= basis[p]
        return True

    def score_ws(ws):
        sc = 0
        for sm in slices:
            if in_quad(ws, sm): sc += sm.bit_count()
        return sc

    init_ws = list(xs)
    init_gates = []
    if fixed_first:
        for ma, mb in fixed_first:
            init_ws.append(eval_aff(ones, init_ws, ma) & eval_aff(ones, init_ws, mb))
            init_gates.append((ma, mb))
    start_d = len(init_gates) + 1
    beam = [(score_ws(init_ws), init_ws, init_gates)]
    best = None

    for depth in range(start_d, n_hidden + 1):
        next_cands = []
        for _, ws, gates in beam:
            if time.time() - t0 > budget_s: break
            d = len(ws)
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

            ntry = 140 if depth < n_hidden else 2500
            seen_g = set()
            for t in range(ntry):
                if time.time() - t0 > budget_s: break
                # Mix sparse (25%) and dense (75%) masks
                if t < 35 and d <= 10:
                    i1, i2 = rng.sample(range(d), 2)
                    ma = (1 << (i1 + 1)) | rng.getrandbits(1)
                    mb = (1 << (i2 + 1)) | rng.getrandbits(1)
                    if rng.getrandbits(1): ma ^= 1 << (rng.randrange(d) + 1)
                    if rng.getrandbits(1): mb ^= 1 << (rng.randrange(d) + 1)
                else:
                    ma = rng.randrange(2, 1 << (d + 1))
                    mb = rng.randrange(2, 1 << (d + 1))
                if (ma & ~1) == (mb & ~1) or (ma >> 1) == 0 or (mb >> 1) == 0: continue
                g = eval_aff(ones, ws, ma) & eval_aff(ones, ws, mb)
                if not g or g == ones or g in seen_g: continue
                seen_g.add(g)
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
                    res = quad_solve_min_rank(ones, ws + [g], yt, 11)
                    rk, bsol, dd, pairs = res
                    tot = depth + rk
                    if best is None or tot < best[0]:
                        best = (tot, depth, rk, gates + [(ma, mb)], bsol, dd, pairs)
                        print(f"  [{name}] HIT d={depth}, rk={rk} => {tot} T ({time.time()-t0:.2f}s)", flush=True)
                        if want_tot is not None and tot <= want_tot:
                            return best
                elif depth < n_hidden:
                    sc = score_ws(ws + [g])
                    next_cands.append((sc, ws + [g], gates + [(ma, mb)]))
        if time.time() - t0 > budget_s: break
        next_cands.sort(key=lambda x: -x[0])
        beam = []
        seen_f = set()
        for it in next_cands:
            fk = frozenset(it[1])
            if fk not in seen_f:
                seen_f.add(fk); beam.append(it)
            if len(beam) >= beam_w: break
        if beam:
            print(f"  [{name}] depth={depth} ({time.time()-t0:.2f}s) top_sc={beam[0][0]}", flush=True)
    return best

def eval_poly_from_best(best, n, pts_arr):
    _, _, _, gates, bsol, dd, pairs = best
    const, lin, prods = factor_quadratic(bsol, dd, pairs)
    out = np.zeros(len(pts_arr), dtype=np.int64)
    for idx, z in enumerate(pts_arr):
        iz = int(z)
        ws = [(iz >> i) & 1 for i in range(n)]
        for ma, mb in gates:
            va = ma & 1
            for j in range(len(ws)):
                if (ma >> (j + 1)) & 1: va ^= ws[j]
            vb = mb & 1
            for j in range(len(ws)):
                if (mb >> (j + 1)) & 1: vb ^= ws[j]
            ws.append(va & vb)
        val = const
        for i in range(len(ws)):
            if (lin >> i) & 1: val ^= ws[i]
        for ma, mb in prods:
            va = ma & 1
            for j in range(len(ws)):
                if (ma >> (j + 1)) & 1: va ^= ws[j]
            vb = mb & 1
            for j in range(len(ws)):
                if (mb >> (j + 1)) & 1: vb ^= ws[j]
            val ^= (va & vb)
        out[idx] = val
    return out, (const, lin, prods)

if __name__ == "__main__":
    pts, y = get_w21_data()
    print(f"w21 care={len(pts)}/256")

    # Strategy 1: H1 (v6=1, n=7, care=85) + (~v6) & (H0 ^ H1) (n=7, care=106)
    m1 = ((pts >> 6) & 1) == 1
    p1 = (pts[m1] & 63) | (((pts[m1] >> 7) & 1) << 6)
    y1 = y[m1]
    m0 = ~m1
    p0 = (pts[m0] & 63) | (((pts[m0] >> 7) & 1) << 6)
    y0 = y[m0]

    print("\n=== STEP 1: Find cheapest H1 (v6=1, 85 pts) ===")
    best_h1 = None
    for sd in (1, 2, 3):
        r = search_func(f"H1_s{sd}", p1, y1, 7, n_hidden=3, budget_s=4.0, beam_w=8, seed=sd, want_tot=4)
        if r and (best_h1 is None or r[0] < best_h1[0]):
            best_h1 = r
            if best_h1[0] <= 4: break
    print("Best H1:", best_h1[:3] if best_h1 else None)

    if best_h1:
        # Evaluate best_h1 on p0 (v6=0) and synthesize D = H0 ^ H1!
        h1_on_p0, h1_fac = eval_poly_from_best(best_h1, 7, p0)
        h1_on_p1, _ = eval_poly_from_best(best_h1, 7, p1)
        assert np.array_equal(h1_on_p1, y1)
        d0_y = y0 ^ h1_on_p0
        print(f"\n=== STEP 2: Synthesize D0 = H0 ^ H1 (n=7, care={len(p0)}) ===")
        # Remember: (~v6) & D0 on 3 clean wires costs:
        #   - If D0 has h<=2 hidden ANDs + rank r: h + r + 1 T!
        #   - If D0 has h==3 hidden ANDs + rank r (with shear overwrite!): 3.5 + r + 1 = 4.5 + r T!
        # Also try D0 directly with 3 hidden ANDs!
        best_d0 = None
        for sd in (1, 2, 3):
            r = search_func(f"D0_s{sd}", p0, d0_y, 7, n_hidden=3, budget_s=5.0, beam_w=10, seed=sd, want_tot=4)
            if r and (best_d0 is None or r[0] < best_d0[0]):
                best_d0 = r
                if best_d0[0] <= 4: break
        print("Best D0 = H0^H1:", best_d0[:3] if best_d0 else None)

    # Strategy 2: Also check H0 raw (v6=0, 106 pts) + v6 & (H1 ^ H0)!
    print("\n=== STEP 3: Find cheapest H0 raw (v6=0, 106 pts) ===")
    best_h0 = None
    for sd in (10, 11, 12):
        r = search_func(f"H0_s{sd}", p0, y0, 7, n_hidden=3, budget_s=5.0, beam_w=10, seed=sd, want_tot=5)
        if r and (best_h0 is None or r[0] < best_h0[0]):
            best_h0 = r
            if best_h0[0] <= 5: break
    print("Best H0 raw:", best_h0[:3] if best_h0 else None)

    if best_h0:
        h0_on_p1, h0_fac = eval_poly_from_best(best_h0, 7, p1)
        h0_on_p0, _ = eval_poly_from_best(best_h0, 7, p0)
        assert np.array_equal(h0_on_p0, y0)
        d1_y = y1 ^ h0_on_p1
        print(f"\n=== STEP 4: Synthesize D1 = H1 ^ H0 (n=7, care={len(p1)}) ===")
        best_d1 = None
        for sd in (20, 21):
            r = search_func(f"D1_s{sd}", p1, d1_y, 7, n_hidden=3, budget_s=4.0, beam_w=10, seed=sd, want_tot=4)
            if r and (best_d1 is None or r[0] < best_d1[0]):
                best_d1 = r
                if best_d1[0] <= 4: break
        print("Best D1 = H1^H0:", best_d1[:3] if best_d1 else None)

    # Save best found components!
    def pack(r, n):
        if r is None: return None
        tot, depth, rk, gates, bsol, dd, pairs = r
        const, lin, prods = factor_quadratic(bsol, dd, pairs)
        return dict(tot=tot, depth=depth, rank=rk, gates=gates, const=const, lin=lin, prods=prods, n=n)

    out = dict(
        H1=pack(best_h1, 7),
        D0=pack(best_d0, 7) if best_h1 else None,
        H0=pack(best_h0, 7),
        D1=pack(best_d1, 7) if best_h0 else None,
    )
    open("architecture/neon58_main/exp/w21_candidates.json", "w").write(json.dumps(out, indent=2))
    print("\nSaved w21_candidates.json")
