import csv, json, math, collections

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ZIKUAN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"

def shannon_lb(n_targets, total_bits, n_starts):
    # Solve: log2(prod_{t=1..n} (3*(n_starts+t-1)^2) / (n - n_targets)!) >= total_bits
    # Plus factor for choosing which n_targets outputs map to targets: actually each distinct DAG of size n
    # with n_targets labeled target outputs has at most prod(3*(k+t)^2) / (n - n_targets)! distinct target-tuples!
    for n in range(n_targets, 400):
        log_dags = 0.0
        for t in range(n):
            m = n_starts + t
            # unordered pairs * 2 (+,*) + ordered pairs * 2 (-,/) ~ 3 * m^2
            log_dags += math.log2(3.0 * m * m + 1.0)
        log_dags -= math.lgamma(n - n_targets + 1) / math.log(2.0)
        if log_dags >= total_bits:
            return n
    return 400

puzzles = {}
with open(PUZZLES_CSV, newline="") as f:
    for r in csv.DictReader(f):
        puzzles[r["id"]] = {
            "id": r["id"],
            "starts": json.loads(r["starting_values"]),
            "targets": json.loads(r["targets"]),
            "limit": int(r["value_limit"]),
        }

z = {}
with open(ZIKUAN_CSV, newline="") as f:
    for r in csv.DictReader(f):
        z[r["id"]] = json.loads(r["program"])

# Compare z[pid] length to Shannon LB and analyze gap by family!
gaps = []
for pid, p in puzzles.items():
    ts = p["targets"]
    starts = set(p["starts"])
    missing = [t for t in ts if t not in starts]
    total_bits = sum(t.bit_length() for t in missing)
    slb = shannon_lb(len(missing), total_bits, len(p["starts"]))
    lz = len(z[pid])
    gaps.append((lz - slb, lz, slb, len(missing), p["limit"].bit_length(), pid))

gaps.sort(reverse=True)
print(f"Total Zikuan = {sum(g[1] for g in gaps)}, Total naive-indep Shannon LB = {sum(g[2] for g in gaps)}")
print(f"Puzzles ABOVE indep Shannon LB: {sum(1 for g in gaps if g[0] > 0)} (sum of excess = {sum(g[0] for g in gaps if g[0] > 0)})")
print(f"Puzzles BELOW indep Shannon LB (structured targets!): {sum(1 for g in gaps if g[0] < 0)}")

print("\nTop 25 puzzles MOST ABOVE Shannon LB (pure independent/random targets with MASSIVE fat!):")
for g in gaps[:25]:
    print(f"  {g[5]}: len={g[1]:3d}, shannon_LB={g[2]:3d}, EXCESS=+{g[0]:2d} ops (#T={g[3]:2d}, L_bits={g[4]:2d})")

# Also check distribution of excess by L_bits!
by_bits = collections.defaultdict(lambda: [0, 0, 0])
for excess, lz, slb, nt, lb, pid in gaps:
    if excess > 0:
        b = (lb // 10) * 10
        by_bits[b][0] += 1
        by_bits[b][1] += excess
        by_bits[b][2] += lz
print("\nExcess above Shannon LB by limit bit-length (only puzzles with excess > 0):")
for b in sorted(by_bits):
    c, ex, sl = by_bits[b]
    print(f"  L_bits {b:2d}-{b+9:2d}: {c:3d} puzzles, sum_len={sl:6d}, sum_excess=+{ex:5d} (avg +{ex/c:.1f}/puzzle)")
