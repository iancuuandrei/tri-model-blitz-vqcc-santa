import json, collections, os

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
F = json.load(open(os.path.join(BASE, "forensic_1000.json")))

# Categorize cleanly
for r in F:
    mb = r["max_b"]
    if mb <= 10: r["cat"] = "tiny"
    elif r["min_b"] >= mb - 5 and r["min_diff_bits"] >= mb - 14 and r["near_mult_pairs"] == 0:
        r["cat"] = f"true_indep_{(mb//10)*10}b"
    elif r["near_mult_pairs"] >= 15:
        r["cat"] = "mult_rich"
    elif r["small_diffs_20"] >= 2 or r["max_gcd_b"] >= 16:
        r["cat"] = "shared_structured"
    else:
        r["cat"] = "mixed_other"

# Also select puzzles by highest excess overall + diverse families
by_cat = collections.defaultdict(list)
for r in F:
    by_cat[r["cat"]].append(r)
for c in by_cat:
    by_cat[c].sort(key=lambda r: -r["excess"])

picked = []
seen = set()
def take(cat, k):
    for r in by_cat[cat]:
        if len([x for x in picked if x["cat"] == cat]) >= k: break
        if r["id"] not in seen:
            seen.add(r["id"])
            picked.append(r)

take("true_indep_60b", 59)
take("true_indep_50b", 72)
take("mixed_other", 50)
take("shared_structured", 45)
take("true_indep_40b", 14)
take("mult_rich", 10)

# Sort top 250 by excess descending
picked.sort(key=lambda r: -r["excess"])
with open(os.path.join(BASE, "ids_top250.txt"), "w", newline="\n") as f:
    for r in picked:
        f.write(r["id"] + "\n")

# Also write a fast mid-size batch (len 80..170, NOT at 48-reg wall!) — easier to schedule & polish fast!
mid_no_wall = [r for r in F if 75 <= r["n"] <= 175 and r["peak_live"] <= 46]
mid_no_wall.sort(key=lambda r: -r["excess"])
with open(os.path.join(BASE, "ids_mid100_nowall.txt"), "w", newline="\n") as f:
    for r in mid_no_wall[:100]:
        f.write(r["id"] + "\n")

print(f"ids_top250.txt: {len(picked)} puzzles, total ops={sum(r['n'] for r in picked)}, excess={sum(r['excess'] for r in picked)}")
print(f"ids_mid100_nowall.txt: {min(100, len(mid_no_wall))} puzzles, total ops={sum(r['n'] for r in mid_no_wall[:100])}")
