import csv, json, collections, math

forensic = json.load(open(r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\forensic_1000.json"))
P = {r["id"]: (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]))
     for r in csv.DictReader(open(r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"))}
S = {r["id"]: json.loads(r["program"])
     for r in csv.DictReader(open(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"))}

# Group puzzles by (fam_est, lb_bucket, max_b_bucket) and find variance!
print("=== VARIANCE AMONG 60-BIT INDEPENDENT PUZZLES (max_b==60, lb in 28..32) ===")
ind60 = [r for r in forensic if r["fam_est"] == "independent_like" and r["max_b"] == 60 and r["lb"] >= 28]
ind60.sort(key=lambda r: r["ops_per_target"])
print(f"Count = {len(ind60)}, ops/T range = {ind60[0]['ops_per_target']:.2f} .. {ind60[-1]['ops_per_target']:.2f}")
print("SHORTEST 8:")
for r in ind60[:8]:
    s = P[r["id"]][0]
    print(f"  {r['id']} len={r['n']:3d} lb={r['lb']:2d} ops/T={r['ops_per_target']:.2f} nStarts={r['n_starts']} starts={s} peak={r['peak_live']}(@48:{r['steps_at_48']:2d}) smh={r['shared_mid_helpers']:3d} firstT={r['first_t_frac']:.2f} medT={r['med_t_frac']:.2f}")
print("LONGEST 8:")
for r in ind60[-8:]:
    s = P[r["id"]][0]
    print(f"  {r['id']} len={r['n']:3d} lb={r['lb']:2d} ops/T={r['ops_per_target']:.2f} nStarts={r['n_starts']} starts={s} peak={r['peak_live']}(@48:{r['steps_at_48']:2d}) smh={r['shared_mid_helpers']:3d} firstT={r['first_t_frac']:.2f} medT={r['med_t_frac']:.2f}")

# Check correlation of ops/T with n_starts, first_t_frac, med_t_frac, shared_mid_helpers, peak_live across ALL ind60!
for k in ["n_starts", "first_t_frac", "med_t_frac", "shared_mid_helpers", "steps_at_48", "min_b"]:
    lo = ind60[:len(ind60)//3]
    hi = ind60[-len(ind60)//3:]
    print(f"  ind60 feature {k:20s}: best-third avg={sum(r[k] for r in lo)/len(lo):.3f} vs worst-third avg={sum(r[k] for r in hi)/len(hi):.3f}")

# Same for 50-bit independent puzzles (max_b in 48..52)
ind50 = [r for r in forensic if r["fam_est"] == "independent_like" and 48 <= r["max_b"] <= 52 and r["lb"] >= 28]
ind50.sort(key=lambda r: r["ops_per_target"])
print(f"\n=== 50-BIT INDEPENDENT (n={len(ind50)}) ops/T = {ind50[0]['ops_per_target']:.2f} .. {ind50[-1]['ops_per_target']:.2f} ===")
for r in ind50[:4] + ind50[-4:]:
    print(f"  {r['id']} len={r['n']:3d} lb={r['lb']:2d} ops/T={r['ops_per_target']:.2f} nStarts={r['n_starts']} maxB={r['max_b']} peak={r['peak_live']} smh={r['shared_mid_helpers']:3d} firstT={r['first_t_frac']:.2f}")

# Same for 40-bit independent puzzles (max_b in 38..42)
ind40 = [r for r in forensic if r["fam_est"] == "independent_like" and 38 <= r["max_b"] <= 42 and r["lb"] >= 28]
ind40.sort(key=lambda r: r["ops_per_target"])
print(f"\n=== 40-BIT INDEPENDENT (n={len(ind40)}) ops/T = {ind40[0]['ops_per_target']:.2f} .. {ind40[-1]['ops_per_target']:.2f} ===")
for r in ind40[:4] + ind40[-4:]:
    print(f"  {r['id']} len={r['n']:3d} lb={r['lb']:2d} ops/T={r['ops_per_target']:.2f} nStarts={r['n_starts']} maxB={r['max_b']} peak={r['peak_live']} smh={r['shared_mid_helpers']:3d} firstT={r['first_t_frac']:.2f}")

# Check ALL 1000 puzzles: how many puzzles have HUGE ops/T relative to peers of same (fam_est, round(med_b/5)*5)?
groups = collections.defaultdict(list)
for r in forensic:
    if r["lb"] >= 10:
        groups[(r["fam_est"], (r["med_b"] // 5) * 5)].append(r)

anomalies = []
for gkey, items in groups.items():
    if len(items) < 5: continue
    vals = sorted(r["ops_per_target"] for r in items)
    p20 = vals[len(vals)//5]
    med = vals[len(vals)//2]
    for r in items:
        gap = (r["ops_per_target"] - p20) * r["lb"]
        anomalies.append((gap, r["id"], r["n"], r["lb"], r["ops_per_target"], p20, r["med_b"], r["max_b"], r["fam_est"], r["peak_live"]))
anomalies.sort(reverse=True)
print("\n=== TOP 35 HIGHEST PEER-GAP PUZZLES (ops above 20th-percentile peer in same family & bit-band) ===")
print(f"Total positive peer-gap across top 250 puzzles = {sum(max(0, a[0]) for a in anomalies[:250]):.0f} ops")
for a in anomalies[:35]:
    print(f"  {a[1]} len={a[2]:3d} lb={a[3]:2d} ops/T={a[4]:.2f} (peer_p20={a[5]:.2f}, gap={a[0]:+5.1f} ops) medB={a[6]:2d} maxB={a[7]:2d} peak={a[9]:2d} {a[8]}")
