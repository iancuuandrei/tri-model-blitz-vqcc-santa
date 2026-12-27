import csv, json, math, time
from collections import Counter, defaultdict

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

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

def cf_convergents(a, b, max_den=500):
    # Convergents p/q of a/b (a >= b) with q <= max_den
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

def test_cf_clusters(pid):
    init, targ, vlim = puzzles[pid]
    t = sorted(targ)
    n = len(t)
    # Find all pairs (i, j) where T[j] / T[i] ≈ p / q with p/q small OR q=1 and p <= 100000,
    # such that |q*T[j] - p*T[i]| / max(p,q) is small relative to T[i]!
    P_cands = Counter()
    pair_hits = []
    for i in range(n):
        if t[i] < 10000: continue
        for j in range(i + 1, n):
            # Case 1: continued fraction with small denominator q <= 64 and p <= 200000
            for p, q in cf_convergents(t[j], t[i], max_den=64):
                if p == 0 or q == 0 or p > 200000: continue
                if math.gcd(p, q) != 1: continue
                # Candidate base P ≈ T[i]/q ≈ T[j]/p
                # Wait: if T[i] = q*P + r1 and T[j] = p*P + r2, then
                # |p*T[i] - q*T[j]| = |p*r1 - q*r2| <= max(p,q) * 20000
                # By Dirichlet's theorem, random pair has |p*T[i] - q*T[j]| ~ T[i]/q.
                # Require 1000x tighter than Dirichlet (p < 1e-3 per pair -> almost zero false positives!)
                err = abs(p * t[i] - q * t[j])
                # Also require err / max(p, q) <= min(25000, t[i] // (q * 500))
                if err * q * 1000 < t[i] and err <= max(p, q) * 25000:
                    P_est = (t[j] + p // 2) // p
                    if P_est >= 10000:
                        pair_hits.append((i, j, p, q, P_est, err / max(p, q)))
                        break
    # Cluster P_est values that are within +-2000 of each other (or exact ratios)!
    # Even simpler: cluster targets into equivalence classes via union-find on pair_hits!
    parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j, p, q, P_est, rel_e in pair_hits:
        parent[find(i)] = find(j)
    clusters = defaultdict(list)
    for i in range(n): clusters[find(i)].append(i)
    big_c = [c for c in clusters.values() if len(c) >= 2]
    big_c.sort(key=lambda c: -len(c))
    covered = sum(len(c) for c in big_c)
    print(f"\n=== {pid} (nT={n}, bits={t[0].bit_length()}..{t[-1].bit_length()}) | CF-clusters={len(big_c)} covering {covered}/{n} targets ===")
    # For each cluster, pick the best P_est (from the pair with largest p, smallest rel_e) and check its factors!
    all_prime_facs = Counter()
    for ci, c in enumerate(big_c[:8]):
        # Find best pair inside cluster
        c_set = set(c)
        c_pairs = [h for h in pair_hits if h[0] in c_set and h[1] in c_set]
        # Prefer largest p (so r2/p is smallest -> P_est is within +-1 of true P!)
        c_pairs.sort(key=lambda h: (-h[2], h[5]))
        i, j, p, q, P_est, rel_e = c_pairs[0]
        # Check P_est + delta for delta in [0, 1, -1, 2, -2, 3, -3, 4, -4]
        best_split = None
        for dl in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            v = P_est + dl
            if v <= 1 or v.bit_length() > 54: continue
            pf = factor(v)
            bigp = [x for x in pf if x >= 500]
            if len(bigp) >= 2 and best_split is None:
                best_split = (dl, v, pf)
            for x in set(bigp):
                if abs(dl) <= 1:
                    all_prime_facs[x] += 1
        print(f"  Cluster {ci} (sz={len(c):2d}): targs={c[:8]} | best ({i},{j}) {p}/{q} -> P_est={P_est} ({P_est.bit_length()}b) err={rel_e:.1f} | split={best_split}")
    if all_prime_facs:
        shared_p = [(p, cnt) for p, cnt in all_prime_facs.most_common(10) if cnt >= 2]
        if shared_p:
            print("  SHARED PRIME FACTORS ACROSS CLUSTERS:", shared_p)

for pid in ['scored_0028', 'scored_0770', 'scored_0577', 'scored_0731', 'scored_0025', 'scored_0027', 'scored_0035', 'scored_0430', 'scored_0486', 'scored_0193']:
    test_cf_clusters(pid)
