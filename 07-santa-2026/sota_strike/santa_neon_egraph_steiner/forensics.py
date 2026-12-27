import csv, json, collections, math

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ZIKUAN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
YESHEN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\best_verified.csv"

def load_puzzles():
    puzzles = {}
    with open(PUZZLES_CSV, newline="") as f:
        for row in csv.DictReader(f):
            puzzles[row["id"]] = {
                "id": row["id"],
                "starts": json.loads(row["starting_values"]),
                "targets": json.loads(row["targets"]),
                "limit": int(row["value_limit"]),
            }
    return puzzles

def load_sub(path):
    subs = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            subs[row["id"]] = json.loads(row["program"])
    return subs

def eval_prog(p, prog):
    reg = [0] * 48
    for i, v in enumerate(p["starts"]):
        reg[i] = v
    nodes = []
    for idx, (op, i, j, k) in enumerate(prog):
        a, b = reg[i], reg[j]
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        elif op == "/": v = a // b
        reg[k] = v
        nodes.append((idx, v, op, a, b))
    return nodes

puzzles = load_puzzles()
z = load_sub(ZIKUAN_CSV)

# Analyze bit-length distribution of all nodes in scored_0051 and across all 1000 puzzles
for pid in ["scored_0051", "scored_0002", "scored_0001", "scored_0010"]:
    p = puzzles[pid]
    nodes = eval_prog(p, z[pid])
    targets = set(p["targets"])
    starts = set(p["starts"])
    bits_hist = collections.Counter()
    users = collections.defaultdict(int)
    for _, v, op, a, b in nodes:
        users[a] += 1
        if b != a: users[b] += 1
    for _, v, op, a, b in nodes:
        bkt = (v.bit_length() // 10) * 10
        bits_hist[(bkt, "T" if v in targets else ("S" if users[v] >= 2 else "P"))] += 1
    print(f"\n=== {pid}: len={len(nodes)}, #T={len(targets)}, limit_bits={p['limit'].bit_length()} ===")
    for bkt in sorted(set(k[0] for k in bits_hist)):
        print(f"  bits {bkt:2d}-{bkt+9:2d}: shared(use>=2)={bits_hist[(bkt,'S')]:3d}, priv(use=1)={bits_hist[(bkt,'P')]:3d}, target={bits_hist[(bkt,'T')]:3d}")

    # Trace expression tree of 3 targets in scored_0051
    if pid == "scored_0051":
        def_of = {v: (op, a, b) for _, v, op, a, b in nodes}
        def expr(v, depth=0):
            if v in starts: return f"S({v})"
            if depth > 0 and users[v] >= 2: return f"V{v.bit_length()}b({v},u={users[v]})"
            op, a, b = def_of[v]
            return f"({expr(a, depth+1)} {op} {expr(b, depth+1)})"
        print("  Sample target expressions (stopping at shared nodes u>=2):")
        for t in p["targets"][:8]:
            print(f"    T={t} ({t.bit_length()}b) = {expr(t)}")

# Classify all 1000 puzzles roughly by ops per target and bit length
print("\n=== Global distribution across 1000 puzzles ===")
buckets = collections.defaultdict(lambda: [0, 0, 0]) # count, sum_len, sum_T
for pid, p in puzzles.items():
    L_bits = p["limit"].bit_length()
    lz = len(z[pid])
    nt = len(p["targets"])
    ratio = lz / nt
    # check min target diff
    ts = p["targets"]
    min_diff = min(ts[i+1] - ts[i] for i in range(len(ts)-1)) if len(ts) > 1 else ts[0]
    diff_bits = min_diff.bit_length()
    if L_bits <= 30: cat = "small_L(<=30b)"
    elif diff_bits <= L_bits - 20: cat = "close_targets(shared/mult)"
    elif ratio >= 6.0: cat = "hard_indep(ratio>=6)"
    elif ratio >= 4.0: cat = "med_indep(4<=ratio<6)"
    else: cat = "other_low_ratio(<4)"
    buckets[cat][0] += 1
    buckets[cat][1] += lz
    buckets[cat][2] += nt

for cat, (cnt, sl, st) in sorted(buckets.items(), key=lambda x: -x[1][1]):
    print(f"  {cat:28s}: {cnt:4d} puzzles, {sl:6d} ops ({100*sl/123788:5.1f}%), avg_len={sl/cnt:5.1f}, ops/T={sl/st:.2f}")
