import csv, json, math, os

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
F = {r["id"]: r for r in json.load(open(os.path.join(BASE, "forensic_1000.json")))}

P = {}
with open(PUZ_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))

ids = [x.strip() for x in open(os.path.join(BASE, "ids_clean9.txt")) if x.strip()]
for pid in ids:
    sv, tg, lim, regs = P[pid]
    tg_s = sorted(tg)
    r = F[pid]
    print(f"\n=== {pid} ref={r['n']} lb={r['lb']} lim={lim} (bits={lim.bit_length()}) regs={regs} sv={sv} ===")
    print(f"  min_b={r['min_b']} max_b={r['max_b']} near_mult={r['near_mult_pairs']} small_diffs20={r['small_diffs_20']} max_gcd_b={r['max_gcd_b']}")
    print(f"  targets[:8] = {tg_s[:8]}")
    print(f"  targets[-4:] = {tg_s[-4:]}")
    # Check pairwise ratios, gcds, differences, and small-prime smoothness
    gcds = []
    for i in range(len(tg_s)):
        for j in range(i+1, len(tg_s)):
            g = math.gcd(tg_s[i], tg_s[j])
            if g > 100: gcds.append(g)
    diffs = [tg_s[i+1] - tg_s[i] for i in range(len(tg_s)-1)]
    print(f"  top gcds (>100): {sorted(set(gcds), reverse=True)[:8]}")
    print(f"  min 8 consec diffs: {sorted(diffs)[:8]}")
    # Check if targets share approximate ratios (t_j / t_i close to small integer or fraction)
    close_mults = 0
    for i in range(len(tg_s)):
        for j in range(i+1, len(tg_s)):
            q = round(tg_s[j] / tg_s[i])
            if q >= 1 and abs(tg_s[j] - q * tg_s[i]) <= max(1024, tg_s[i] // 64):
                close_mults += 1
    print(f"  close_mult_pairs={close_mults}")
