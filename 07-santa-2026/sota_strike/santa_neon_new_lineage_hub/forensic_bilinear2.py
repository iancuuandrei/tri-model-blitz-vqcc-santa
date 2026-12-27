import csv, json, math
from collections import Counter, defaultdict

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

for pid in ['scored_0025', 'scored_0027', 'scored_0028', 'scored_0035', 'scored_0430', 'scored_0193', 'scored_0770', 'scored_0577']:
    init, targ, vlim = puzzles[pid]
    t = sorted(targ)
    print(f"\n=== {pid} init={init} nT={len(t)} ===")
    print("  bit_lengths:", [x.bit_length() for x in t])
    print("  first 12 targets:", t[:12])
    print("  last 6 targets  :", t[-6:])
    # Check pairwise ratios T[j] / T[i], and T[j] % T[i] (signed remainder)!
    rel_hits = []
    for j in range(len(t)):
        for i in range(j):
            if t[i] < 100: continue
            q, r = divmod(t[j], t[i])
            if r > t[i] // 2:
                q += 1; r -= t[i]
            if abs(r) <= 1000:
                rel_hits.append((j, i, q, r))
    print(f"  T[j] = q*T[i] + r (|r|<=1000): {len(rel_hits)} hits, sample:", rel_hits[:10])
    # Also check T[j] = T[a]*T[b] + r!
    prod_hits = []
    for j in range(len(t)):
        for a in range(j):
            if t[a] * t[a] > t[j] + 10000: break
            for b in range(a, j):
                p = t[a] * t[b]
                if p > t[j] + 10000: break
                if abs(t[j] - p) <= 10000:
                    prod_hits.append((j, a, b, t[j] - p))
    if prod_hits:
        print(f"  T[j] = T[a]*T[b] + r (|r|<=10000): {len(prod_hits)} hits, sample:", prod_hits[:10])
    # For scored_0028 check u=31741 and v=513059 across ALL 32 targets!
    if pid == 'scored_0028':
        for u in [31741, 513059, 473240, 380892, 12*31741]:
            hits = []
            for j, x in enumerate(t):
                q, r = divmod(x, u)
                if r > u // 2: q += 1; r -= u
                if abs(r) <= 500:
                    hits.append((j, q, r))
            print(f"  [0028] u={u}: {len(hits)} targets with |r|<=500 -> {hits[:10]}")
