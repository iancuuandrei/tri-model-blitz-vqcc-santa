import csv, json, math, time
from collections import Counter, defaultdict

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
IDS30 = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\ids_strat30.txt"
FORENSIC = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\forensic_1000.json"

puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

cat_map = {}
with open(FORENSIC, encoding="utf-8") as f:
    for rec in json.load(f):
        cat_map[rec['id']] = rec.get('category', rec.get('cat', '?'))

ids = [line.strip() for line in open(IDS30) if line.strip()]
# Add scored_0025, scored_0027, scored_0028, scored_0035, scored_0214
for extra in ['scored_0025', 'scored_0027', 'scored_0028', 'scored_0035', 'scored_0214']:
    if extra not in ids: ids.append(extra)

SMALL_PRIMES = [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97]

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

def divisors_in_range(n, lo, hi, max_divs=96):
    pf = Counter(factor(n))
    divs = [1]
    for p, e in pf.items():
        nd = []
        pe = 1
        for _ in range(e + 1):
            for d in divs:
                v = d * pe
                if v <= hi: nd.append(v)
            pe *= p
            if pe > hi: break
        divs = nd
        if len(divs) > max_divs * 4:
            divs = sorted(divs)[:max_divs * 4]
    return [d for d in divs if lo <= d <= hi]

def cf_convergents(a, b, max_den=64):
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

def discover_pool(pid):
    init, targ, vlim = puzzles[pid]
    t = sorted(targ)
    n = len(t)
    if n < 3 or t[-1] < (1 << 16):
        return [], [], 0

    seeds = set()
    cf_bases = []  # (P_est, cluster_size)

    # STAGE A: Dirichlet-tight Continued Fraction clusters -> recover exact P = u*v!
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
    # Union-find clusters
    par = list(range(n))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i, j, p, q, P_est, re in pair_hits:
        par[find(i)] = find(j)
    cl = defaultdict(list)
    for i in range(n): cl[find(i)].append(i)
    for c in cl.values():
        if len(c) < 2: continue
        cs = set(c)
        cp = [h for h in pair_hits if h[0] in cs and h[1] in cs]
        cp.sort(key=lambda h: (-h[2], h[5]))
        P_est = cp[0][4]
        cf_bases.append((P_est, len(c)))
        # Factor P_est + dl for dl in [0, 1, -1, 2, -2] to seed u, v!
        for dl in (0, 1, -1, 2, -2):
            v = P_est + dl
            if v > 10000 and v.bit_length() <= 52:
                for d in divisors_in_range(v, 300, min(1 << 24, v // 2)):
                    seeds.add(d)

    # STAGE B: Near-squares c*u^2 + r (c=1..24) + exact pairwise GCDs + small-delta factoring
    for x in t:
        for c in range(1, 25):
            if x < c * 100000: break
            u = math.isqrt(x // c)
            for cand in (u, u + 1):
                if cand >= 300 and abs(x - c * cand * cand) <= min(512, cand // 40):
                    seeds.add(cand)
    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(t[i], t[j])
            if 300 <= g <= (1 << 24): seeds.add(g)

    # Small-delta factoring on first 10 targets (|dl| <= 24)
    votes = Counter()
    for x in t[:10]:
        if x.bit_length() < 16 or x.bit_length() > 45: continue
        seen_t = set()
        for dl in range(-24, 25):
            v = x + dl
            if v <= 1: continue
            for d in divisors_in_range(v, 300, min(1 << 23, v // 4)):
                if d not in seen_t:
                    seen_t.add(d); votes[d] += 1
    for d, cnt in votes.items():
        if cnt >= 2: seeds.add(d)

    # STAGE C: Tight-Likelihood BFS + Bilinear Clique Verification!
    def eval_u_bits(u):
        # Compute total log2 surprise (bits explained above random) across all targets!
        rmax = min(512, u // 80)
        if rmax < 1: return 0.0, []
        hits = []
        surprise = 0.0
        for i, x in enumerate(t):
            if x < u * 2: continue
            q, r = divmod(x, u)
            if r > u // 2: q += 1; r -= u
            if abs(r) <= rmax and q >= 2:
                # Information gain = log2(u / (2*|r|+1)) - log2(n)
                ig = math.log2(u / (2 * abs(r) + 1)) - math.log2(n)
                if ig > 1.5:
                    hits.append((i, q, r, ig))
                    surprise += ig
        return surprise, hits

    verified = {}
    queue = list(seeds)
    visited = set(seeds)
    while queue and len(visited) < 4000:
        u = queue.pop(0)
        if u < 300 or u > (1 << 25): continue
        surp, hits = eval_u_bits(u)
        if len(hits) < 2 or surp < 12.0: continue
        # Snap u up to exact GCD of (T[i] - r_i)
        g = 0
        for i, q, r, _ in hits:
            g = math.gcd(g, t[i] - r)
        if g > u and g <= (1 << 25) and g not in visited:
            visited.add(g); queue.append(g)
        verified[u] = (surp, hits)
        if len(verified) < 600:
            for i, q, r, _ in hits:
                if q < 300: continue
                if q <= (1 << 25) and q not in visited:
                    visited.add(q); queue.append(q)
                if q <= (1 << 42):
                    for d in divisors_in_range(q, 300, min(1 << 24, q)):
                        if d not in visited:
                            visited.add(d); queue.append(d)

    # Deduplicate by hit-set signature, keeping largest u (maximal exact divisor!)
    sig_best = {}
    for u, (surp, hits) in verified.items():
        key = frozenset(h[0] for h in hits)
        if key not in sig_best or (surp + 0.3 * u.bit_length()) > (sig_best[key][1] + 0.3 * sig_best[key][0].bit_length()):
            sig_best[key] = (u, surp, hits)

    # Select top <= 8 TRUE latent factors by surprise + bilinear cross-links!
    cands = sorted(sig_best.values(), key=lambda x: -x[1])[:40]
    selected = []
    sel_u = []
    cov = set()
    for _ in range(8):
        best_sc = 10.0
        best_c = None
        for u, surp, hits in cands:
            if u in sel_u: continue
            # Skip if simple multiple/divisor of already selected unless >= 2 new targets
            is_mult = any((u % s == 0 and u // s <= 64) or (s % u == 0 and s // u <= 64) for s in sel_u)
            hset = {h[0] for h in hits}
            new_h = hset - cov
            if is_mult and len(new_h) < 2: continue
            # Surprise on NEW targets + bilinear match bonus with existing sel_u
            new_surp = sum(h[3] for h in hits if h[0] in new_h)
            bilin = 0
            for idx, q, r, ig in hits:
                for s in sel_u:
                    if q == s or (q % s == 0 and q // s <= 64) or (s % q == 0 and s // q <= 64):
                        bilin += 1; break
                if q == u or (q % u == 0 and q // u <= 64):
                    bilin += 1
            sc = new_surp + bilin * 12.0 + 0.25 * surp
            if sc > best_sc:
                best_sc = sc; best_c = (u, surp, hits)
        if not best_c: break
        selected.append(best_c)
        sel_u.append(best_c[0])
        cov.update(h[0] for h in best_c[2])

    # Count how many targets are explained by q * (u_i * u_j) + r (with |r| <= max(5000, q*5000) and tight relative error)!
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
    return sel_u, cf_bases, len(bilin_cov)

t0 = time.time()
for pid in ids:
    sel_u, cf_b, nbil = discover_pool(pid)
    n = len(puzzles[pid][1])
    cat = cat_map.get(pid, '?')
    print(f"{pid} ({cat:17s}, nT={n:2d}): pool={len(sel_u)} CF={len(cf_b)} bilin_cov={nbil:2d}/{n:2d} | U={sel_u[:6]}")
print(f"Total time for {len(ids)} puzzles: {time.time()-t0:.1f}s")
