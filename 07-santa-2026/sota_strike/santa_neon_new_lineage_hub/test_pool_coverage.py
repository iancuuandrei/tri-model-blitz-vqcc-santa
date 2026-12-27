import csv, json, math, time
from collections import Counter, defaultdict

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

SMALL_PRIMES = [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,
                101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199]

def is_prime(x):
    if x < 2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if x == p: return True
        if x % p == 0: return False
    d, s = x - 1, 0
    while (d & 1) == 0: d >>= 1; s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % x == 0: continue
        v = pow(a, d, x)
        if v == 1 or v == x - 1: continue
        for _ in range(s - 1):
            v = (v * v) % x
            if v == x - 1: break
        else:
            return False
    return True

def factor(n):
    res = []
    for p in SMALL_PRIMES:
        while n % p == 0:
            res.append(p); n //= p
    if n == 1: return res
    def rho(x):
        if x % 2 == 0: return 2
        for c in range(1, 20):
            y, g, q, r = 2, 1, 1, 1
            while g == 1:
                x0 = y
                for _ in range(r): y = (y * y + c) % x
                k = 0
                while k < r and g == 1:
                    ys = y
                    for _ in range(min(128, r - k)):
                        y = (y * y + c) % x
                        q = (q * abs(x0 - y)) % x
                    g = math.gcd(q, x)
                    k += 128
                r <<= 1
            if g == x:
                while True:
                    ys = (ys * ys + c) % x
                    g = math.gcd(abs(x0 - ys), x)
                    if g > 1: break
            if g != x: return g
        return x
    st = [n]
    while st:
        x = st.pop()
        if x == 1: continue
        if is_prime(x): res.append(x)
        else:
            d = rho(x)
            st.append(d); st.append(x // d)
    return sorted(res)

def divisors_in_range(n, lo, hi, max_divs=128):
    pf = Counter(factor(n))
    divs = [1]
    for p, e in pf.items():
        nd = []
        pe = 1
        for _ in range(e + 1):
            for d in divs:
                v = d * pe
                if v <= hi:
                    nd.append(v)
            pe *= p
            if pe > hi: break
        divs = nd
        if len(divs) > max_divs * 4:
            divs = sorted(divs)[:max_divs * 4]
    return [d for d in divs if lo <= d <= hi]

def extract_latent_pool(pid):
    t0 = time.time()
    init, targ, vlim = puzzles[pid]
    t = sorted(targ)
    n = len(t)
    R = 512

    def eval_u(u):
        # Statistically tight remainder bound: false-positive prob per target <= 1/60!
        rmax = min(R, u // 120)
        if rmax < 1: return []
        hits = []
        for i, x in enumerate(t):
            if x < u * 2: continue
            q, r = divmod(x, u)
            if r > u // 2: q += 1; r -= u
            if abs(r) <= rmax and q >= 2:
                hits.append((i, q, r))
        return hits

    seeds = set()
    # Seed 1: Near-squares c*u^2 + r (c=1..32)
    for x in t:
        for c in range(1, 33):
            if x < c * 100000: break
            u = math.isqrt(x // c)
            for cand in (u, u + 1):
                if cand >= 500 and abs(x - c * cand * cand) <= min(R, cand // 40):
                    seeds.add(cand)
    # Seed 2: Exact pairwise GCDs >= 500
    for i in range(n):
        for j in range(i+1, n):
            g = math.gcd(t[i], t[j])
            if 500 <= g <= (1 << 25):
                seeds.add(g)
    # Seed 3: Small-delta factoring of smallest 12 targets (|delta| <= 32)
    # Only factor targets <= 46 bits for speed in Python (in C++ we can do all 60 bits!)
    cand_votes = Counter()
    for i, x in enumerate(t[:14]):
        if x.bit_length() < 18 or x.bit_length() > 46: continue
        seen_t = set()
        for dl in range(-32, 33):
            v = x + dl
            if v <= 1: continue
            for d in divisors_in_range(v, 500, min(1 << 23, v // 4)):
                if d not in seen_t:
                    seen_t.add(d)
                    cand_votes[d] += 1
    for d, cnt in cand_votes.items():
        if cnt >= 2:
            seeds.add(d)
    # Seed 4: Pairwise target differences T[j]-T[i] (if in 500..2^23)
    for i in range(n):
        for j in range(i+1, n):
            df = t[j] - t[i]
            if 500 <= df <= (1 << 23):
                for dl in range(-16, 17):
                    if df + dl >= 500: seeds.add(df + dl)

    # Full Factor-Graph BFS WITH Pollard-Rho factoring of quotients q!
    verified = {}  # u -> hits
    queue = list(seeds)
    visited = set(seeds)

    while queue and len(visited) < 8000:
        u = queue.pop(0)
        if u < 500 or u > (1 << 25): continue
        hits = eval_u(u)
        min_h = 3 if u < 10000 else 2
        if len(hits) < min_h: continue
        # Snap u UP to maximal common divisor of (T[i] - r_i) for its hit set!
        g = 0
        for i, q, r in hits:
            g = math.gcd(g, t[i] - r)
        if g > u and g <= (1 << 25) and g not in visited:
            visited.add(g)
            queue.append(g)
        verified[u] = hits
        # Factor every quotient q (even 40-bit q from 59-bit targets!) to extract sibling factors!
        for i, q, r in hits:
            if q < 500: continue
            if q <= (1 << 25) and q not in visited:
                visited.add(q)
                queue.append(q)
            if q <= (1 << 44):
                for d in divisors_in_range(q, 500, min(1 << 24, q)):
                    if d not in visited:
                        visited.add(d)
                        queue.append(d)

    # Deduplicate by cluster signature & prefer maximal GCD representative (or largest u with same hits)!
    # Greedy set-cover of targets by latent factors maximizing (hits_score - build_cost)
    # Filter to factors where at least 2 hits have q that is EITHER another verified factor (up to small mult) OR smaller than T/u
    cands = []
    for u, hits in verified.items():
        # Count how many hits have |r| <= 64 vs <= 512, and average bit savings
        avg_r = sum(abs(h[2]) for h in hits) / len(hits)
        # Check if u is strictly dominated by a multiple k*u with the exact same (or superset) hit indices!
        cands.append((u, hits, set(h[0] for h in hits), avg_r))

    # Remove dominated sub-factors: if u2 = k*u1 and hits(u2) == hits(u1), keep u2 (exact maximal divisor!)
    sig_best = {}
    for u, hits, hset, avg_r in cands:
        key = frozenset(hset)
        if key not in sig_best or u > sig_best[key][0]:
            sig_best[key] = (u, hits, hset, avg_r)
    uniq = list(sig_best.values())
    # Greedy select up to 10 hubs maximizing newly covered targets + pair-product hits!
    selected = []
    covered_once = set()
    covered_pair = set()
    pool_set = set()
    for step in range(10):
        best_sc = -1
        best_it = None
        for it in uniq:
            u, hits, hset, avg_r = it
            if u in pool_set: continue
            # Skip simple multiples/divisors of already chosen hubs unless covering >=2 NEW targets
            new_cov = len(hset - covered_once)
            # Also bonus if q for any hit is a small multiple of an existing pool member!
            pair_new = 0
            for idx, q, r in hits:
                if idx in covered_pair: continue
                for p in pool_set:
                    if q == p or (q % p == 0 and q // p <= 64) or (p % q == 0 and p // q <= 64):
                        pair_new += 1; break
                if q == u or (q % u == 0 and q // u <= 64):
                    pair_new += 1
            sc = new_cov * 10 + pair_new * 8 + len(hset) * 1.5 - u.bit_length() * 0.2
            if new_cov == 0 and pair_new == 0: continue
            if sc > best_sc:
                best_sc = sc; best_it = it
        if not best_it or best_sc <= 5: break
        u, hits, hset, avg_r = best_it
        selected.append(best_it)
        pool_set.add(u)
        covered_once.update(hset)
        for idx, q, r in hits:
            for p in pool_set:
                if q == p or (q % p == 0 and q // p <= 64) or (p % q == 0 and p // q <= 64):
                    covered_pair.add(idx); break

    dt = time.time() - t0
    print(f"\n=== {pid} (nT={n}, {dt:.2f}s) | verified={len(verified)} | pool={len(selected)} | 1-fac={len(covered_once)}/{n} | BILINEAR(u*v)={len(covered_pair)}/{n} ===")
    for u, hits, hset, avg_r in selected:
        print(f"  HUB u={u:<9d} ({u.bit_length():2d}b) hits={len(hits):2d} avg|r|={avg_r:5.1f}  targs={sorted(hset)[:10]}")

for pid in ['scored_0028', 'scored_0770', 'scored_0577', 'scored_0731', 'scored_0025', 'scored_0027', 'scored_0035', 'scored_0430', 'scored_0486', 'scored_0193']:
    extract_latent_pool(pid)
