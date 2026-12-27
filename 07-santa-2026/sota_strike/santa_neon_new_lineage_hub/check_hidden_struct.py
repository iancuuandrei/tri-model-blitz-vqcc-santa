import csv, json, collections, math
from math import gcd

P = {r["id"]: (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]))
     for r in csv.DictReader(open(r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"))}
F = json.load(open(r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\forensic_1000.json"))
Fmap = {r["id"]: r for r in F}

# Check hidden affine-shift GCD: gcd(t_j - t_i, t_k - t_l) >= 2^12 across all 1000 puzzles
hits_shift_gcd = []
for pid in sorted(P):
    s, targets, L = P[pid]
    ts = sorted(set(targets) - set(s))
    n = len(ts)
    if n < 3: continue
    diffs = [ts[i+1] - ts[i] for i in range(n - 1)]
    # check gcd among diffs and pairwise diffs
    gmax = 0
    g_cnt = collections.Counter()
    for i in range(len(diffs)):
        for j in range(i + 1, len(diffs)):
            g = gcd(diffs[i], diffs[j])
            if g >= (1 << 12):
                g_cnt[g] += 1
                if g > gmax: gmax = g
    if gmax >= (1 << 12) and Fmap[pid]["max_gcd_b"] < 12:
        hits_shift_gcd.append((pid, gmax.bit_length(), gmax, Fmap[pid]["n"], Fmap[pid]["fam_est"], Fmap[pid]["max_b"]))

print(f"Puzzles with HIDDEN shift-GCD >= 2^12 (but target-GCD < 2^12): {len(hits_shift_gcd)}")
for h in hits_shift_gcd[:20]:
    print(" ", h)

# Check if any puzzle has targets that are EXACT multiples/products of small-factor numbers or near-squares/cubes
near_sq = []
for pid in sorted(P):
    s, targets, L = P[pid]
    ts = sorted(set(targets) - set(s))
    if len(ts) < 5 or max(t.bit_length() for t in ts) < 30: continue
    # Check how many targets are within 2^14 of a perfect square!
    sq_hits = 0
    for t in ts:
        r = math.isqrt(t)
        if min(t - r*r, (r+1)*(r+1) - t) < (1 << 14):
            sq_hits += 1
    if sq_hits >= 3:
        near_sq.append((pid, sq_hits, len(ts), Fmap[pid]["n"], Fmap[pid]["fam_est"]))
print(f"Puzzles with >=3 near-square targets (|t - r^2| < 2^14): {len(near_sq)}")
for x in near_sq[:15]:
    print(" ", x)

# Also check pairwise quotients round(t_j / t_i) for small remainder across ALL 1000 puzzles where near_mult_pairs == 0
# (checking if q up to 4096 has small remainder!)
hidden_q = []
for pid in sorted(P):
    r = Fmap[pid]
    if r["near_mult_pairs"] > 0 or r["max_b"] < 30: continue
    s, targets, L = P[pid]
    ts = sorted(set(targets) - set(s))
    # check if any target t_j = q * t_i +- small for q up to 4096
    cnt = 0
    for i in range(len(ts)):
        ti = ts[i]
        for j in range(i + 1, len(ts)):
            tj = ts[j]
            q = (tj + ti // 2) // ti
            if 1 <= q <= 4096 and abs(tj - q * ti) < (1 << 16):
                cnt += 1
    if cnt >= 2:
        hidden_q.append((pid, cnt, r["n"], r["max_b"], r["fam_est"]))
print(f"Puzzles with hidden large-q (<=4096) near-multiples: {len(hidden_q)}")
for x in hidden_q[:15]:
    print(" ", x)
