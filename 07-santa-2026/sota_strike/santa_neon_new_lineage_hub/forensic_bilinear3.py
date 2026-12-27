import csv, json, math
from collections import Counter, defaultdict

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

def isqrt(n): return math.isqrt(n)

def analyze_puzzle(pid, R=500, u_max=200000):
    init, targ, vlim = puzzles[pid]
    t = sorted(targ)
    n = len(t)
    print(f"\n================ {pid} (nT={n}, bits={t[0].bit_length()}..{t[-1].bit_length()}, init={init}) ================")
    
    # 1. Seed from near-squares c * u^2 + r (|r| <= R, c in 1..64)
    seeds = set()
    sq_hits = []
    for i, x in enumerate(t):
        for c in range(1, 65):
            if x < c * 10000: break
            u = isqrt(x // c)
            for cand in (u, u + 1):
                if cand < 100: continue
                r = x - c * cand * cand
                if abs(r) <= R:
                    sq_hits.append((i, c, cand, r))
                    seeds.add(cand)
    print(f"  Near-squares c*u^2+r (|r|<={R}): {len(sq_hits)} hits, sample={sq_hits[:8]}")

    # 2. Seed from small-target brute scan u in [200, min(u_max, isqrt(t[min(10,n-1)])+1)]
    # Check how many targets have |T[i] mod u| <= R AND q >= 200!
    # Use a fast check in Python by scanning u for the smallest 12 targets with |r|<=R
    # Wait: in Python scanning 200k*12 takes ~0.2s — let's do u up to 100000 on first 12 targets
    best_u = []
    # Also add exact pairwise gcds >= 200
    for i in range(n):
        for j in range(i+1, n):
            g = math.gcd(t[i], t[j])
            if g >= 200: seeds.add(g)
    
    # BFS propagation from seeds!
    pool = set()
    queue = list(seeds)
    visited = set(seeds)
    
    def score_u(u):
        rmax = min(R, u // 40)
        if rmax < 1: return []
        hits = []
        for i, x in enumerate(t):
            if x < u * 2: continue
            q, r = divmod(x, u)
            if r > u // 2: q += 1; r -= u
            if abs(r) <= rmax and q >= 2:
                hits.append((i, q, r))
        return hits

    # Strip tiny prime factors (2,3,5,7,11,13,17,19,23,29,31,37) to find core latent factor
    def strip_small(q):
        cands = [q]
        v = q
        for p in (2,3,5,7,11,13,17,19,23,29,31,37):
            while v % p == 0 and v // p >= 1000:
                v //= p
                cands.append(v)
        for c in range(2, 33):
            if q % c == 0 and q // c >= 1000:
                cands.append(q // c)
        return set(cands)

    good_factors = {}
    while queue and len(visited) < 20000:
        u = queue.pop(0)
        if u < 1000: continue
        hits = score_u(u)
        # Statistical significance: expected random hits = n * (2*rmax / u) <= n/20. Require >= max(2, expected*4)
        min_hits = 3 if u < 10000 else 2
        if len(hits) >= min_hits:
            good_factors[u] = hits
            for i, q, r in hits:
                if 1000 <= q <= (1 << 26):
                    for cand in strip_small(q):
                        if cand not in visited and 1000 <= cand <= (1 << 25):
                            visited.add(cand)
                            queue.append(cand)
                if q >= 40000:
                    s = isqrt(q)
                    for sc in (s, s+1):
                        if abs(q - sc*sc) <= 50 and sc not in visited and sc >= 1000:
                            visited.add(sc)
                            queue.append(sc)

    # Sort good_factors by number of hits
    gf = sorted(good_factors.items(), key=lambda kv: (-len(kv[1]), -kv[0]))
    covered = set()
    print(f"  BFS-discovered latent factors (>=2 hits, |r|<={R}): {len(gf)}")
    for u, hits in gf[:12]:
        idxs = [h[0] for h in hits]
        covered.update(idxs)
        print(f"    u={u} ({u.bit_length()}b): hits={len(hits)} targets={idxs[:10]} sample_qr={[(h[0],h[1],h[2]) for h in hits[:4]]}")
    print(f"  Total targets touched by BFS pool (top 12): {len(covered)}/{n}")

    # Check if top discovered factors have relationships among themselves!
    top_u = [u for u, _ in gf[:15]]
    rels = []
    for i in range(len(top_u)):
        for j in range(i+1, len(top_u)):
            a, b = sorted((top_u[i], top_u[j]))
            if b % a == 0:
                rels.append(f"{b}={b//a}*{a}")
            else:
                q, r = divmod(b, a)
                if r > a // 2: q += 1; r -= a
                if abs(r) <= 100:
                    rels.append(f"{b}={q}*{a}+{r}")
    if rels:
        print("  Inter-factor relations:", rels[:10])

for pid in ['scored_0028', 'scored_0770', 'scored_0577', 'scored_0731', 'scored_0025', 'scored_0027', 'scored_0035', 'scored_0430', 'scored_0486', 'scored_0193']:
    analyze_puzzle(pid, R=500)
