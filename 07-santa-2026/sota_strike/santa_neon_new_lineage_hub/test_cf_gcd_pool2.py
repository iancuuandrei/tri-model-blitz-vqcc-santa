import csv, json, math, time
from collections import Counter, defaultdict

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
IDS30 = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\ids_strat30.txt"

puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

ids = [line.strip() for line in open(IDS30) if line.strip()]
for extra in ['scored_0025', 'scored_0027', 'scored_0028', 'scored_0035', 'scored_0214', 'scored_0205', 'scored_0206', 'scored_0219']:
    if extra not in ids: ids.append(extra)

def cf_convergents(a, b, max_den=48):
    p0, q0 = 0, 1; p1, q1 = 1, 0; res = []
    while b > 0:
        k = a // b; a, b = b, a - k * b
        p2, q2 = k * p1 + p0, k * q1 + q0
        if q2 > max_den: break
        res.append((p2, q2)); p0, q0, p1, q1 = p1, q1, p2, q2
    return res

def extract_v2(pid):
    init, targ, vlim = puzzles[pid]
    t = sorted(targ)
    n = len(t)
    if n < 3 or t[-1] < (1 << 16):
        return [], [], 0, 0
    max_u = min(1 << 23, math.isqrt(t[-1]) * 8)

    # STEP 1: Dirichlet-tight CF clusters
    pair_hits = []
    for i in range(n):
        if t[i] < 10000: continue
        for j in range(i + 1, n):
            for p, q in cf_convergents(t[j], t[i], max_den=48):
                if p == 0 or q == 0 or p > 200000 or math.gcd(p, q) != 1: continue
                err = abs(p * t[i] - q * t[j])
                if err * q * 1000 < t[i] and err <= max(p, q) * 25000:
                    P_est = (t[j] + p // 2) // p
                    if P_est >= 10000:
                        pair_hits.append((i, j, p, q, P_est, err / max(p, q)))
                        break
    par = list(range(n))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i, j, p, q, P_est, re in pair_hits: par[find(i)] = find(j)
    cl = defaultdict(list)
    for i in range(n): cl[find(i)].append(i)

    P_bases = []  # (P_est, cidxs)
    for c in cl.values():
        if len(c) < 2: continue
        cs = set(c)
        cp = [h for h in pair_hits if h[0] in cs and h[1] in cs]
        cp.sort(key=lambda h: (-h[2], h[5]))
        P_bases.append((cp[0][4], c))
        # Also include T[c[0]] if it's a clean integer fraction of P_est (e.g. P_est = 20*T[c[0]])!
        if cp[0][4] > t[c[0]] * 2:
            P_bases.append((t[c[0]], c))
    P_bases.sort(key=lambda x: -len(x[1]))

    seeds = set()
    def add_seed_and_divs(val):
        if 300 <= val <= max_u:
            seeds.add(val)
            for c in (2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 30, 36):
                if val % c == 0 and 300 <= val // c <= max_u:
                    seeds.add(val // c)

    # STEP 2: High-tolerance near-squares on BOTH targets T[i] AND CF bases P_c!
    sq_sources = list(t) + [p for p, _ in P_bases]
    for X in sq_sources:
        for c in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25):
            if X < c * 90000: break
            u = math.isqrt(X // c)
            for cand in (u, u + 1):
                if 300 <= cand <= max_u:
                    rem = abs(X - c * cand * cand)
                    # Notice: gap between cand^2 and (cand+1)^2 is 2*cand, so cand is EXACT if rem < c*cand!
                    if rem <= min(50000, cand // 4):
                        add_seed_and_divs(cand)

    # STEP 3: Pairwise shifted GCD of CF bases + exact target GCDs
    for a in range(len(P_bases)):
        Pa = P_bases[a][0]
        for b in range(a + 1, len(P_bases)):
            Pb = P_bases[b][0]
            if Pa == Pb: continue
            best_g = 0; best_pair = None
            for d1 in range(-4, 5):
                va = Pa + d1
                if va <= 1: continue
                for d2 in range(-4, 5):
                    vb = Pb + d2
                    if vb <= 1: continue
                    g = math.gcd(va, vb)
                    if 300 <= g <= max_u and g < min(va, vb) // 4:
                        if g > best_g:
                            best_g = g; best_pair = (va, vb, g)
            if best_pair:
                va, vb, g = best_pair
                add_seed_and_divs(g)
                add_seed_and_divs(va // g)
                add_seed_and_divs(vb // g)
    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(t[i], t[j])
            if 300 <= g <= max_u: add_seed_and_divs(g)

    # STEP 4: Bidirectional Factor-Graph BFS across BOTH P_bases AND T!
    def eval_u(u):
        # Hits on P_bases (tolerate larger |r| since P_est can have +-1000 error!)
        rmax_p = min(10000, u // 20)
        p_hits = []
        seen_cl = set()
        for a, (Pa, cidxs) in enumerate(P_bases):
            if Pa < u * 2: continue
            q, r = divmod(Pa, u)
            if r > u // 2: q += 1; r -= u
            if abs(r) <= rmax_p and q >= 2:
                # Avoid double counting same cluster
                sig = cidxs[0]
                if sig not in seen_cl:
                    seen_cl.add(sig)
                    p_hits.append((a, q, r))
        # Tight hits on targets T[i]
        rmax_t = min(2000, u // 60)
        t_hits = []
        surp = 0.0
        for i, x in enumerate(t):
            if x < u * 2: continue
            q, r = divmod(x, u)
            if r > u // 2: q += 1; r -= u
            if abs(r) <= rmax_t and q >= 2:
                ig = math.log2(u / (2 * abs(r) + 1)) - math.log2(n)
                if ig > 1.5:
                    t_hits.append((i, q, r, ig))
                    surp += ig
        return p_hits, t_hits, surp

    verified = {}
    queue = list(seeds)
    visited = set(seeds)
    while queue and len(visited) < 6000:
        u = queue.pop(0)
        if u < 300 or u > max_u: continue
        ph, th, surp = eval_u(u)
        ok = (len(ph) >= 2) or (len(ph) >= 1 and len(th) >= 3) or (len(th) >= 3 and surp >= 14.0)
        if not ok: continue
        verified[u] = (ph, th, surp)
        # Propagate cofactors from P_bases AND from tight target hits!
        for a, q, r in ph:
            if 300 <= q <= max_u and q not in visited:
                visited.add(q); queue.append(q)
            for c in (2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 30, 36):
                if q % c == 0 and 300 <= q // c <= max_u and (q // c) not in visited:
                    visited.add(q // c); queue.append(q // c)
        for i, q, r, ig in th:
            if abs(r) <= min(500, u // 80):
                if 300 <= q <= max_u and q not in visited:
                    visited.add(q); queue.append(q)
                for c in (2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24):
                    if q % c == 0 and 300 <= q // c <= max_u and (q // c) not in visited:
                        visited.add(q // c); queue.append(q // c)

    # STEP 5: Clean Primitive Factor Pool Selection (<= 8 factors) maximizing bilinear pair coverage!
    # Rank by: distinct P_bases hit * 15 + surp + bilinear partner bonus
    # First deduplicate multiples/divisors (u vs k*u) with same hit set, preferring u with smaller/cleaner quotients!
    scored = []
    for u, (ph, th, surp) in verified.items():
        # Count how many P_hits have q ALSO in verified (or small multiple of a verified factor!)
        # Quick score:
        sc = len(ph) * 20.0 + surp + len(th) * 2.0
        scored.append((sc, u, {x[0] for x in ph}, {x[0] for x in th}, ph, th))
    scored.sort(key=lambda x: (-x[0], -x[1]))

    pool = []
    sel_u = []
    cov_t = set()
    for _ in range(8):
        best_sc = 12.0
        best_it = None
        for sc0, u, pset, tset, ph, th in scored[:80]:
            if u in sel_u: continue
            # Skip simple multiple/divisor of already selected unless >= 2 new P-clusters or >= 3 new targets
            dup = False
            for su, spset, stset in pool:
                if (u % su == 0 and u // su <= 64) or (su % u == 0 and su // u <= 64):
                    if len(pset - spset) == 0 and len(tset - stset) <= 1:
                        dup = True; break
            if dup: continue
            # Compute NEW bilinear target hits with already selected sel_u (and u*u)!
            new_bil = set()
            for v in sel_u + [u]:
                pv = u * v
                if pv < 10000: continue
                for idx, x in enumerate(t):
                    if idx in cov_t or x < pv // 2: continue
                    q, r = divmod(x, pv)
                    if r > pv // 2: q += 1; r -= pv
                    if q >= 1 and abs(r) * 1000 < pv and abs(r) <= max(25000, q * 6000):
                        new_bil.add(idx)
            # Score combines new bilinear coverage + P-cluster hits + target hits
            score = len(new_bil) * 25.0 + len(pset) * 8.0 + len(tset - cov_t) * 2.5
            if score > best_sc:
                best_sc = score; best_it = (u, pset, tset, new_bil)
        if not best_it: break
        u, pset, tset, new_bil = best_it
        pool.append((u, pset, tset))
        sel_u.append(u)
        cov_t.update(new_bil)

    # Also measure total coverage: Bilinear (u_i*u_j) U Direct CF bases!
    bilin_cov = set()
    for i in range(len(sel_u)):
        for j in range(i, len(sel_u)):
            pv = sel_u[i] * sel_u[j]
            if pv < 10000: continue
            for idx, x in enumerate(t):
                if x < pv // 2: continue
                q, r = divmod(x, pv)
                if r > pv // 2: q += 1; r -= pv
                if q >= 1 and abs(r) * 1000 < pv and abs(r) <= max(25000, q * 6000):
                    bilin_cov.add(idx)
    union_cov = set(bilin_cov)
    for Pa, cidxs in P_bases:
        if len(cidxs) >= 2: union_cov.update(cidxs)
    return sel_u, P_bases, len(bilin_cov), len(union_cov)

t0 = time.time()
tot_t = tot_bil = tot_un = 0
for pid in ids:
    sel_u, pbs, nbil, nun = extract_v2(pid)
    n = len(puzzles[pid][1])
    tot_t += n; tot_bil += nbil; tot_un += nun
    print(f"{pid} (nT={n:2d}): bilin={nbil:2d}/{n:2d} | bil+CF={nun:2d}/{n:2d} | F({len(sel_u)})={sel_u[:6]}")
print(f"\nTOTAL ({len(ids)} puzzles, {time.time()-t0:.2f}s): Bilin={tot_bil}/{tot_t} ({100*tot_bil/tot_t:.1f}%) | Bilin+CF={tot_un}/{tot_t} ({100*tot_un/tot_t:.1f}%)")
