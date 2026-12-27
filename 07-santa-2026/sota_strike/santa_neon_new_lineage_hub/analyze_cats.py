import json, collections
F = json.load(open(r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\forensic_1000.json"))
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
    cats[c].append(r)

for k, items in sorted(cats.items(), key=lambda kv: -sum(x["n"] for x in kv[1])):
    tot = sum(x["n"] for x in items)
    lb = sum(x["lb"] for x in items)
    wall = sum(1 for x in items if x["peak_live"] >= 48)
    print(f"{k:22s}: n={len(items):3d} tot={tot:6d} avg={tot/len(items):6.1f} ops/T={tot/max(1,lb):.2f} wall48={wall:3d}")
