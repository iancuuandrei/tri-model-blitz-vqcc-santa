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
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    res = []
    while b > 0:
        k = a // b
        a, b = b, a - k * b
        p2, q2 = k * p1 + p0, k * q1 + q0
        if q2 > max_den: break
        res.append((p2, q2))
        p0, q0, p1, q1 = p1, q1, p2, q2
    return res

def extract_two_level(pid):
    init, targ, vlim = puzzles[pid]
    t = sorted(targ)
    n = len(t)
    if n < 3 or t[-1] < (1 << 16):
        return [], [], 0, 0

    # LEVEL 2: Dirichlet-tight CF clusters -> exact bilinear bases P_c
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
    for i, j, p, q, P_est, re in pair_hits:
        par[find(i)] = find(j)
    cl = defaultdict(list)
    for i in range(n): cl[find(i)].append(i)
    
    # For each cluster, keep top-2 P_est estimates (largest p AND smallest err)
    P_bases = [] # (P_est, cluster_idxs)
    for c in cl.values():
        if len(c) < 2: continue
        cs = set(c)
        cp = [h for h in pair_hits if h[0] in cs and h[1] in cs]
        cp.sort(key=lambda h: (-h[2], h[5]))
        P_est = cp[0][4]
        # Also if there is another pair with different scale (e.g. 2*P or P/2), check T[c[0]]/P_est
        P_bases.append((P_est, c))
    P_bases.sort(key=lambda x: -len(x[1]))

    # LEVEL 1: Primitive factors u via:
    # (A) Pairwise gcd(P_a + d1, P_b + d2) across ALL CF cluster bases! (d1, d2 in -4..4)
    #     Also check gcd(2*P_a + d1, P_b + d2) or small factor multiples!
    # (B) Near-squares on P_bases AND on all targets: c*u^2 + r (c=1..24)
    prim_votes = defaultdict(set)  # u -> set of P_base indices it divides (or -1-tidx for target squares)
    prim_cof = defaultdict(set)    # u -> cofactors P_c // u

    for a in range(len(P_bases)):
        Pa = P_bases[a][0]
        # Near-square of Pa itself!
        for c in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16):
            if Pa < c * 100000: break
            u = math.isqrt(Pa // c)
            for cand in (u, u + 1):
                if cand >= 300 and abs(Pa - c * cand * cand) <= 64:
                    prim_votes[cand].add(('P', a))
        for b in range(a + 1, len(P_bases)):
            Pb = P_bases[b][0]
            # Check small shifts d1, d2 in -4..4
            best_g = 0
            best_pair = None
            for d1 in range(-4, 5):
                va = Pa + d1
                if va <= 1: continue
                for d2 in range(-4, 5):
                    vb = Pb + d2
                    if vb <= 1: continue
                    g = math.gcd(va, vb)
                    if g >= 300 and g < min(va, vb) // 4:
                        # Prefer g whose bit-length is near sqrt(min(va,vb))
                        if g > best_g:
                            best_g = g
                            best_pair = (va, vb, g)
            if best_pair:
                va, vb, g = best_pair
                # Strip small factors 2,3,5,7 if needed? Keep BOTH g and stripped g!
                prim_votes[g].add(('P', a))
                prim_votes[g].add(('P', b))
                ca = va // g
                cb = vb // g
                if 300 <= ca <= (1 << 24):
                    prim_cof[g].add(ca)
                    prim_votes[ca].add(('P', a))
                if 300 <= cb <= (1 << 24):
                    prim_cof[g].add(cb)
                    prim_votes[cb].add(('P', b))

    # Also near-squares of ALL targets T[i]
    for i, x in enumerate(t):
        for c in range(1, 25):
            if x < c * 100000: break
            u = math.isqrt(x // c)
            for cand in (u, u + 1):
                if cand >= 300 and abs(x - c * cand * cand) <= min(512, cand // 40):
                    prim_votes[cand].add(('Tsq', i))

    # Propagate: for every candidate u in prim_votes (and cofactors), check how many P_bases AND targets it divides!
    # Strip tiny prime factors (2,3,5) so if gcd picked 2*u we also test u!
    all_u = set(prim_votes.keys())
    for u in list(all_u):
        v = u
        for p in (2, 3, 5, 7):
            while v % p == 0 and v // p >= 300:
                v //= p
                all_u.add(v)
        for c in (2, 3, 4, 6, 8, 10, 12):
            if u % c == 0 and u // c >= 300: all_u.add(u // c)

    # Also propagate cofactors of ALL P_bases divided by any u in all_u!
    for _pass in range(2):
        new_u = set()
        for u in list(all_u):
            if u < 300 or u > (1 << 23): continue
            for a, (Pa, cidxs) in enumerate(P_bases):
                if Pa < u * 2: continue
                q, r = divmod(Pa, u)
                if r > u // 2: q += 1; r -= u
                if abs(r) <= min(128, u // 100) and 300 <= q <= (1 << 23):
                    new_u.add(q)
                    for c in (2, 3, 4, 5, 6, 8, 10, 12):
                        if q % c == 0 and q // c >= 300: new_u.add(q // c)
        all_u.update(new_u)

    # Score every u in all_u by:
    # 1) How many distinct P_bases it divides (|Pa mod u| <= min(128, u//100))
    # 2) How many targets it hits cleanly (|T[i] mod u| <= min(512, u//100))
    # Cap u bit-length to <= 23 (never pick a 30+ bit product!)
    scored = []
    for u in all_u:
        if u < 300 or u > (1 << 23): continue
        p_hits = set()
        for a, (Pa, cidxs) in enumerate(P_bases):
            if Pa < u * 2: continue
            q, r = divmod(Pa, u)
            if r > u // 2: q += 1; r -= u
            if abs(r) <= min(128, u // 100) and q >= 2:
                p_hits.add(a)
        t_hits = set()
        rmax = min(512, u // 80)
        for i, x in enumerate(t):
            if x < u * 2: continue
            q, r = divmod(x, u)
            if r > u // 2: q += 1; r -= u
            if abs(r) <= rmax and q >= 2:
                t_hits.add(i)
        if len(p_hits) >= 2 or (len(p_hits) >= 1 and len(t_hits) >= 3) or len(t_hits) >= 5:
            scored.append((u, p_hits, t_hits))

    # Deduplicate by (p_hits, t_hits) preferring maximal u that divides all its p_hits (up to small factor)
    # Wait: if u2 = k*u1 has the SAME p_hits & t_hits, keep u2 ONLY if k*u1 divides all p_hits with q >= 300 (so it's still a primitive factor, not a full product!)
    scored.sort(key=lambda x: (-len(x[1])*10 - len(x[2]), -x[0]))
    pool = []
    for u, ph, th in scored:
        # Skip if already a multiple/divisor of an existing pool member with same or subset p_hits
        dup = False
        for pu, pph, pth in pool:
            if (u % pu == 0 and u // pu <= 64) or (pu % u == 0 and pu // u <= 64):
                if len(ph - pph) == 0 and len(th - pth) <= 1:
                    dup = True; break
        if dup: continue
        pool.append((u, ph, th))
        if len(pool) >= 8: break

    sel_u = [x[0] for x in pool]
    # Measure coverage by BOTH:
    # (1) Bilinear products u_i * u_j of sel_u!
    # (2) Direct CF bases P_c!
    bilin_cov = set()
    for i in range(len(sel_u)):
        for j in range(i, len(sel_u)):
            pv = sel_u[i] * sel_u[j]
            if pv < 10000: continue
            for idx, x in enumerate(t):
                if x < pv // 2: continue
                q, r = divmod(x, pv)
                if r > pv // 2: q += 1; r -= pv
                if q >= 1 and abs(r) * 1000 < pv and abs(r) <= max(20000, q * 6000):
                    bilin_cov.add(idx)
    cf_cov = set()
    for Pa, cidxs in P_bases:
        cf_cov.update(cidxs)
    return sel_u, [p for p, _ in P_bases], len(bilin_cov), len(cf_cov)

t0 = time.time()
tot_t = tot_bil = tot_cf = 0
for pid in ids:
    sel_u, pbs, nbil, ncf = extract_two_level(pid)
    n = len(puzzles[pid][1])
    tot_t += n; tot_bil += nbil; tot_cf += ncf
    print(f"{pid} (nT={n:2d}): CF_bases={len(pbs):2d} (cov={ncf:2d}/{n:2d}) | F_pool={len(sel_u)} (bilin_cov={nbil:2d}/{n:2d}) | F={sel_u[:6]}")
print(f"\nTOTAL ({len(ids)} puzzles, {time.time()-t0:.2f}s): CF_cov={tot_cf}/{tot_t} ({100*tot_cf/tot_t:.1f}%) | Bilin_cov={tot_bil}/{tot_t} ({100*tot_bil/tot_t:.1f}%)")
