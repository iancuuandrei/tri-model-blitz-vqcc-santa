import csv, json, math, sys
from collections import Counter, defaultdict

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
REF = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"

puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        pid = r['id']
        init = json.loads(r['starting_values'])
        targ = json.loads(r['targets'])
        vlim = int(r['value_limit'])
        puzzles[pid] = (init, targ, vlim)

ref_len = {}
with open(REF, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        ref_len[r['id']] = len(json.loads(r['program']))

def pollard_rho_factor(n):
    if n <= 1: return []
    res = []
    for p in (2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97):
        while n % p == 0:
            res.append(p)
            n //= p
    if n == 1: return res
    def is_prime(x):
        if x < 2: return False
        for p in (2,3,5,7,11,13,17,19,23,29,31,37):
            if x == p: return True
            if x % p == 0: return False
        d, s = x - 1, 0
        while d % 2 == 0:
            d //= 2; s += 1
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
    stack = [n]
    while stack:
        x = stack.pop()
        if x == 1: continue
        if is_prime(x):
            res.append(x)
        else:
            d = rho(x)
            stack.append(d)
            stack.append(x // d)
    return sorted(res)

def all_divisors_in_range(n, lo=1000, hi=1<<24):
    pf = Counter(pollard_rho_factor(n))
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
        divs = nd
    return [d for d in divs if lo <= d <= hi]

# Inspect several puzzles from our recent Stage 1C log & strat30!
sample_ids = ['scored_0025', 'scored_0028', 'scored_0027', 'scored_0032', 'scored_0035', 'scored_0039',
              'scored_0770', 'scored_0577', 'scored_0731', 'scored_0430', 'scored_0486', 'scored_0175', 'scored_0193', 'scored_0023']

for pid in sample_ids:
    init, targ, vlim = puzzles[pid]
    t_sorted = sorted(targ)
    maxb = max(t.bit_length() for t in t_sorted)
    print(f"\n=== {pid} nT={len(t_sorted)} maxb={maxb} ref={ref_len[pid]} init={init[:6]} ===")
    # 1. Check exact pairwise gcds
    gcd_hits = Counter()
    for i in range(len(t_sorted)):
        for j in range(i+1, len(t_sorted)):
            g = math.gcd(t_sorted[i], t_sorted[j])
            if g >= 100:
                gcd_hits[g] += 1
    if gcd_hits:
        print("  exact pairwise GCDs >= 100:", gcd_hits.most_common(8))
    # 2. Check divisors of T_k + delta for small |delta| <= 30 (and delta=0)
    # Specifically check how many targets have a factor in [2^12, 2^23] for delta in [-20, 20]!
    fac_targets = defaultdict(list)
    # First check delta = 0
    zero_facs = defaultdict(list)
    for idx, t in enumerate(t_sorted):
        if t.bit_length() < 20: continue
        for d in all_divisors_in_range(t, 1<<11, 1<<23):
            q = t // d
            if 1<<11 <= q <= 1<<24:
                zero_facs[d].append((idx, 0, q))
    shared0 = [(d, len(v), [x[0] for x in v]) for d, v in zero_facs.items() if len(v) >= 2]
    shared0.sort(key=lambda x: -x[1])
    if shared0:
        print(f"  delta=0 shared 11..23b factors (top 8):", [(d, d.bit_length(), cnt) for d, cnt, _ in shared0[:8]])
    # Next check small delta in [-32, 32] AND delta in init values (or +- init)!
    deltas = list(range(-32, 33))
    for iv in init:
        if iv > 32 and iv <= 100000:
            deltas.extend([iv, -iv])
    deltas = sorted(set(deltas))
    hit_per_d = defaultdict(set)
    hit_detail = defaultdict(list)
    for idx, t in enumerate(t_sorted):
        if t.bit_length() < 22 or t.bit_length() > 48: continue
        seen_d = set()
        for dl in deltas:
            v = t + dl
            if v <= 1: continue
            for d in all_divisors_in_range(v, 1<<13, 1<<23):
                q = v // d
                if 1<<13 <= q <= 1<<24:
                    if d not in seen_d:
                        seen_d.add(d)
                        hit_per_d[d].add(idx)
                        hit_detail[d].append((idx, -dl, q))
    shared_small = [(d, len(s), hit_detail[d]) for d, s in hit_per_d.items() if len(s) >= 3]
    shared_small.sort(key=lambda x: (-x[1], -x[0]))
    if shared_small:
        print(f"  |delta|<=32 shared 13..23b factors (count={len(shared_small)}, top 8):")
        for d, cnt, det in shared_small[:8]:
            print(f"    u={d} ({d.bit_length()}b): hits={cnt} targets, sample={[(i,r,q,q.bit_length()) for i,r,q in det[:4]]}")
    else:
        print("  NO |delta|<=32 shared 13..23b factors (with >=3 hits)")
        # Show max hits for |delta|<=32
        top2 = sorted([(d, len(s), hit_detail[d]) for d, s in hit_per_d.items() if len(s) >= 2], key=lambda x: -x[1])[:5]
        if top2:
            print("    2-hit sample:", [(d, d.bit_length(), [(i,r,q) for i,r,q in det]) for d, cnt, det in top2])
        # Also test if |r| is larger (up to 500 or 2000) by checking first 8 targets with [-200, 200]
        hit200 = defaultdict(set)
        det200 = defaultdict(list)
        for idx, t in enumerate(t_sorted[:10]):
            if t.bit_length() < 22 or t.bit_length() > 48: continue
            seen_d = set()
            for dl in range(-250, 251):
                v = t + dl
                if v <= 1: continue
                for d in all_divisors_in_range(v, 1<<14, 1<<23):
                    q = v // d
                    if 1<<14 <= q <= 1<<24:
                        if d not in seen_d:
                            seen_d.add(d)
                            hit200[d].add(idx)
                            det200[d].append((idx, -dl, q))
        sh200 = sorted([(d, len(s), det200[d]) for d, s in hit200.items() if len(s) >= 3], key=lambda x: -x[1])[:5]
        if sh200:
            print("    |delta|<=250 (first 10 targets) >=3 hits:")
            for d, cnt, det in sh200:
                print(f"      u={d} ({d.bit_length()}b): hits={cnt}, sample={[(i,r,q) for i,r,q in det[:4]]}")
