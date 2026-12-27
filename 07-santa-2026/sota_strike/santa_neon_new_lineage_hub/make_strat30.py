import json, collections, os, csv

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
F = json.load(open(os.path.join(BASE, "forensic_1000.json")))

cats = collections.defaultdict(list)
for r in F:
    mb = r["max_b"]
    if mb <= 10:
        c = "tiny"
    elif r["min_b"] >= mb - 5 and r["min_diff_bits"] >= mb - 14 and r["near_mult_pairs"] == 0:
        c = f"true_indep_{(mb//10)*10}b"
    elif r["near_mult_pairs"] >= 15:
        c = "mult_rich"
    elif r["small_diffs_20"] >= 2 or r["max_gcd_b"] >= 16:
        c = "shared_structured"
    else:
        c = "mixed_other"
    r["cat"] = c
    cats[c].append(r)

# Stratified 30-puzzle sample: proportional to puzzle count & ops weight
quotas = {
    "mult_rich": 8,
    "shared_structured": 7,
    "mixed_other": 4,
    "true_indep_40b": 3,
    "true_indep_50b": 3,
    "true_indep_60b": 3,
    "true_indep_30b": 1,
    "tiny": 1,
}

strat = []
for c, q in quotas.items():
    items = sorted(cats[c], key=lambda x: x["n"])
    m = len(items)
    for i in range(q):
        idx = int((i + 0.5) * m / q)
        strat.append(items[min(idx, m - 1)])

with open(os.path.join(BASE, "ids_strat30.txt"), "w") as f:
    for r in strat:
        f.write(r["id"] + "\n")

print(f"Wrote ids_strat30.txt ({len(strat)} puzzles, total ref={sum(r['n'] for r in strat)}):")
for r in strat:
    print(f"  {r['id']}  cat={r['cat']:18s} ref={r['n']:3d} lb={r['lb']:2d} maxb={r['max_b']:2d} wall={int(r['peak_live']>=48)}")

# Also write bucketed queues for all 1000 puzzles (easy/med/hard/huge)
all_ids = [r["id"] for r in sorted(F, key=lambda x: x["id"])]
with open(os.path.join(BASE, "ids_all1000.txt"), "w") as f:
    for pid in all_ids:
        f.write(pid + "\n")

tiny_ids = [r["id"] for r in F if r["n"] <= 30]
small_ids = [r["id"] for r in F if 30 < r["n"] <= 90]
med_ids = [r["id"] for r in F if 90 < r["n"] <= 155]
hard_ids = [r["id"] for r in F if r["n"] > 155]
for name, lst in [("ids_b1_tiny.txt", tiny_ids), ("ids_b2_small.txt", small_ids),
                  ("ids_b3_med.txt", med_ids), ("ids_b4_hard.txt", hard_ids)]:
    with open(os.path.join(BASE, name), "w") as f:
        for pid in sorted(lst):
            f.write(pid + "\n")
    print(f"  {name}: {len(lst)} puzzles")
