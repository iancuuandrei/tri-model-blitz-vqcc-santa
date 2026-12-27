import csv
import json
import math
from collections import Counter, defaultdict

OFFICIAL_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PRACTICE_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv"
BASELINE_SUB = r"D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_official_fused_v1.csv"

def load_puzzles(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            row["starts"] = json.loads(row["starting_values"])
            row["targets"] = json.loads(row["targets"])
            row["limit"] = int(row["value_limit"])
            rows.append(row)
    return rows

def load_sub_lens(path):
    lens = {}
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            prog = json.loads(row["program"])
            lens[row["id"]] = len(prog)
    return lens

def analyze_puzzle_features(p):
    starts = p["starts"]
    targets = p["targets"]
    limit = p["limit"]
    max_t = max(targets)
    min_t = min(targets)
    bits = max_t.bit_length()
    min_bits = min_t.bit_length()
    span_ratio = max_t / min_t if min_t > 0 else 0
    limit_ratio = limit / max_t if max_t > 0 else 0
    
    # Check diffs, ratios, gcds, clusters
    diffs = [targets[i+1] - targets[i] for i in range(len(targets)-1)]
    small_diffs = sum(1 for d in diffs if d <= 10000)
    tiny_diffs = sum(1 for d in diffs if d <= 100)
    unique_diffs = len(set(diffs))
    
    # Check exact or near-exact ratios between targets
    near_mults = 0
    exact_mults = 0
    for i in range(len(targets)):
        for j in range(i+1, len(targets)):
            q, rem = divmod(targets[j], targets[i])
            if rem == 0 and q <= 100:
                exact_mults += 1
                break
            elif min(rem, targets[i] - rem) <= 1000 and q <= 100:
                near_mults += 1
                break
    
    # Check small prime factor smoothness of targets (trial div up to 1000)
    small_primes = [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97]
    smooth_cnt = 0
    for t in targets:
        x = t
        for pr in small_primes:
            while x % pr == 0:
                x //= pr
        if x == 1:
            smooth_cnt += 1
    
    # Check near-smooth (t +- d for d in -50..50)
    near_smooth_cnt = 0
    for t in targets[:10]:
        ok = False
        for d in range(-20, 21):
            x = t + d
            if x <= 0: continue
            for pr in small_primes[:12]:
                while x % pr == 0:
                    x //= pr
            if x <= 1000:
                ok = True
                break
        if ok:
            near_smooth_cnt += 1

    # Check overall GCD of targets and diffs
    g_all = 0
    for t in targets:
        g_all = math.gcd(g_all, t)
    g_diff = 0
    for d in diffs:
        g_diff = math.gcd(g_diff, d)
        
    return {
        "n_starts": len(starts),
        "max_start": max(starts),
        "min_start": min(starts),
        "n_targets": len(targets),
        "max_bits": bits,
        "min_bits": min_bits,
        "bit_spread": bits - min_bits,
        "limit_ratio": limit_ratio,
        "small_diffs": small_diffs,
        "tiny_diffs": tiny_diffs,
        "unique_diffs": unique_diffs,
        "exact_mults": exact_mults,
        "near_mults": near_mults,
        "smooth_cnt": smooth_cnt,
        "near_smooth10": near_smooth_cnt,
        "g_all": g_all,
        "g_diff": g_diff,
    }

print("=== PRACTICE PUZZLES (FAMILIES & TIERS) ===")
practice = load_puzzles(PRACTICE_PUZZLES)
print(f"Total practice puzzles: {len(practice)}")
fam_stats = defaultdict(list)
for p in practice:
    feat = analyze_puzzle_features(p)
    feat["tier"] = p.get("design_tier", "")
    feat["id"] = p["id"]
    fam_stats[p.get("family", "unknown")].append(feat)

for fam, items in sorted(fam_stats.items()):
    n = len(items)
    avg_nt = sum(x["n_targets"] for x in items) / n
    avg_ns = sum(x["n_starts"] for x in items) / n
    min_b = min(x["max_bits"] for x in items)
    max_b = max(x["max_bits"] for x in items)
    avg_spread = sum(x["bit_spread"] for x in items) / n
    avg_sdiff = sum(x["small_diffs"] for x in items) / n
    avg_emul = sum(x["exact_mults"] for x in items) / n
    avg_nmul = sum(x["near_mults"] for x in items) / n
    avg_sm = sum(x["smooth_cnt"] for x in items) / n
    avg_nsm = sum(x["near_smooth10"] for x in items) / n
    avg_lim = sum(x["limit_ratio"] for x in items) / n
    avg_ms = sum(x["max_start"] for x in items) / n
    tiers = Counter(x["tier"] for x in items)
    print(f"Family={fam:26s} n={n:3d} tiers={dict(tiers)}")
    print(f"   starts={avg_ns:4.1f}(max={avg_ms:7.1f}) tgts={avg_nt:4.1f} bits=[{min_b:2d},{max_b:2d}] spread={avg_spread:4.1f} lim_r={avg_lim:5.2f} sdiff={avg_sdiff:4.1f} emul={avg_emul:4.1f} nmul={avg_nmul:4.1f} smooth={avg_sm:4.1f} nsmooth10={avg_nsm:4.1f}")

print("\n=== OFFICIAL PUZZLES & BASELINE AUDIT ===")
official = load_puzzles(OFFICIAL_PUZZLES)
sub_lens = load_sub_lens(BASELINE_SUB)
total_ops = sum(sub_lens.values())
total_targets = sum(len(p["targets"]) for p in official)
print(f"Official puzzles: {len(official)}, total targets: {total_targets}, baseline total ops: {total_ops}, avg ops/puzzle: {total_ops/len(official):.2f}, avg ops/target: {total_ops/total_targets:.3f}")

# Bit-width buckets
buckets = [(1, 15), (16, 20), (21, 30), (31, 40), (41, 50), (51, 55), (56, 60)]
print("\nBit-width breakdown (by max target bit_length):")
for lo, hi in buckets:
    ps = [p for p in official if lo <= max(p["targets"]).bit_length() <= hi]
    if not ps: continue
    ops = sum(sub_lens[p["id"]] for p in ps)
    tgts = sum(len(p["targets"]) for p in ps)
    print(f"  bits {lo:2d}-{hi:2d}: {len(ps):4d} puzzles, {tgts:5d} targets, {ops:7d} ops ({100*ops/total_ops:5.2f}% of total), {ops/len(ps):6.1f} ops/puz, {ops/tgts:5.2f} ops/tgt")

# Classify official puzzles by structural signature!
print("\nStructural signature breakdown of Official 1,000:")
sigs = defaultdict(list)
for p in official:
    f = analyze_puzzle_features(p)
    ops = sub_lens[p["id"]]
    # Heuristic classification
    if f["max_bits"] <= 22:
        cat = "small_bits_<=22"
    elif f["bit_spread"] >= 15 and (f["small_diffs"] >= 2 or f["exact_mults"] + f["near_mults"] >= 2):
        cat = "wide_spread_chain_like"
    elif f["bit_spread"] >= 15:
        cat = "wide_spread_other"
    elif f["small_diffs"] >= 3 or f["tiny_diffs"] >= 2:
        cat = "clustered_diffs"
    elif f["smooth_cnt"] >= len(p["targets"]) // 2:
        cat = "mostly_smooth"
    elif f["g_all"] > 10 or f["g_diff"] > 10:
        cat = "shared_gcd"
    elif f["bit_spread"] <= 4 and f["max_bits"] >= 45:
        cat = f"uniform_large_{f['max_bits']//10*10}s"
    elif f["bit_spread"] <= 4 and f["max_bits"] >= 23:
        cat = f"uniform_med_{f['max_bits']//10*10}s"
    else:
        cat = "mixed_other"
    sigs[cat].append((p, f, ops))

for cat, items in sorted(sigs.items(), key=lambda kv: -sum(x[2] for x in kv[1])):
    ops = sum(x[2] for x in items)
    tgts = sum(len(x[0]["targets"]) for x in items)
    print(f"  {cat:25s}: {len(items):4d} puz, {tgts:5d} tgts, {ops:7d} ops ({100*ops/total_ops:5.2f}%), {ops/tgts:5.2f} ops/tgt")

# Top 25 most expensive puzzles
print("\nTop 25 most expensive puzzles in baseline:")
ranked = sorted(official, key=lambda p: -sub_lens[p["id"]])
for p in ranked[:25]:
    f = analyze_puzzle_features(p)
    ops = sub_lens[p["id"]]
    print(f"  {p['id']}: ops={ops:4d} ({ops/len(p['targets']):5.2f}/tgt) tgts={len(p['targets']):2d} starts={p['starts']} bits={f['min_bits']}..{f['max_bits']} lim_r={f['limit_ratio']:.2f} sdiff={f['small_diffs']} mul={f['exact_mults']}/{f['near_mults']} sm={f['smooth_cnt']}")

# Check sample puzzles of each practice family
print("\nSample 1 puzzle per practice family:")
seen = set()
for p in practice:
    fam = p["family"]
    if fam in seen: continue
    seen.add(fam)
    print(f"\n  [{fam}] {p['id']} tier={p['design_tier']} starts={p['starts']} limit={p['limit']} n_tgts={len(p['targets'])}")
    print(f"     first 8 targets: {p['targets'][:8]}")
    print(f"     last 4 targets:  {p['targets'][-4:]}")
