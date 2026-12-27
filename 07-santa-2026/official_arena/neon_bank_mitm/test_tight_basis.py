import csv, json, math

off = {r['id']: (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}

def recover_bilinear_tight(ts, lim):
    n = len(ts)
    if n < 3: return []
    # ULTRA-TIGHT tolerance: true B_i has |T % B_i| <= 500 (or <= B_i/1000 for huge B_i)!
    def score_cand(c):
        if c < 150: return (0, 0)
        tol = max(80, min(15000, c // 100))
        tight_tol = max(60, min(2000, c // 500))
        hits = 0
        tight_hits = 0
        qual = 0
        for t in ts:
            if t < c * 50: continue
            r = t % c
            rem = min(r, c - r)
            if rem <= tol:
                hits += 1
                qual += 2000 // (1 + rem)
                if rem <= tight_tol:
                    tight_hits += 1
        return (tight_hits, hits, qual)

    seeds = set()
    # 1. Direct near-squares ONLY (tight: |T - s^2| <= max(500, s/50)!)
    for t in ts:
        if t < 100000: continue
        s = math.isqrt(t)
        for c in (s, s+1):
            if c >= 150 and abs(t - c*c) <= max(500, c // 50):
                th, h, _ = score_cand(c)
                if h >= 2 and (th >= 2 or abs(t - c*c) <= 5000):
                    seeds.add(c)
    # 2. Cross-ratio recovery T[a]*T[b] ~= T[c]*T[d] (even if NO square target exists!)
    if not seeds:
        m = min(16, n)
        for a in range(m):
            if ts[a] < 100000: continue
            for b in range(a+1, m):
                ab = ts[a] * ts[b]
                for c in range(m):
                    if c == a or c == b: continue
                    q = ab // ts[c]
                    if q < 100000: continue
                    s = math.isqrt(q)
                    for cand in (s, s+1):
                        if cand >= 150 and abs(q - cand*cand) <= max(500, cand // 100):
                            th, h, _ = score_cand(cand)
                            if th >= 2 or h >= 3:
                                seeds.add(cand)

    # Deduplicate and keep strongest scale cluster FIRST!
    if not seeds: return []
    ranked_s = sorted(((score_cand(s), s) for s in seeds), reverse=True)
    basis = []
    for sc, s in ranked_s:
        if any(abs(s - b) <= 5 or (s > b and s % b == 0 and s // b <= 16) or (b > s and b % s == 0 and b // s <= 16) for b in basis):
            continue
        if basis and (s > basis[0] * 25 or basis[0] > s * 25):
            continue
        basis.append(s)
        if len(basis) >= 4: break

    # 3. Quotient closure from confirmed basis!
    for _ in range(2):
        for b in list(basis):
            tol = max(100, min(15000, b // 100))
            for t in ts:
                if t < b * 50: continue
                q = (t + b // 2) // b
                if q < 150 or q > b * 25 or b > q * 25: continue
                rem = abs(t - q * b)
                if rem <= tol:
                    th, h, _ = score_cand(q)
                    if h >= 2 and (th >= 1 or rem <= 500):
                        if not any(abs(q - x) <= 5 or (q > x and q % x == 0 and q // x <= 16) or (x > q and x % q == 0 and x // q <= 16) for x in basis):
                            basis.append(q)
    # Sort by score and keep top 6
    basis.sort(key=lambda x: score_cand(x), reverse=True)
    return basis[:6]

hit_puzzles = 0
tot_non_indep = 0
for i in range(1, 51):
    pid = f'scored_{i:04d}'
    ss, ts, lim = off[pid]
    if max(ss) > 35 or max(ts) <= 100: continue
    tot_non_indep += 1
    b = recover_bilinear_tight(ts, lim)
    if b:
        hit_puzzles += 1
        print(f'  {pid} (starts={ss}, nt={len(ts):2d}): BASIS = {b}')
print(f'\nHit tight bilinear basis on {hit_puzzles}/{tot_non_indep} non-independent puzzles!')
