import csv, json, os, collections, glob

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PUBLIC_BENCH_CSV = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
ARENA_DIR = r"D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena"

puzzles = {}
with open(PUZZLES_CSV, newline="") as f:
    for r in csv.DictReader(f):
        puzzles[r["id"]] = {"starts": json.loads(r["starting_values"]), "targets": json.loads(r["targets"]), "limit": int(r["value_limit"])}

# Read-only numerical benchmark lengths ONLY (NEVER used as donor!)
pub_lens = {}
with open(PUBLIC_BENCH_CSV, newline="") as f:
    for r in csv.DictReader(f):
        pub_lens[r["id"]] = len(json.loads(r["program"]))

def load_full_sub(path):
    subs = {}
    try:
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            if not rd.fieldnames or rd.fieldnames[:2] != ["id", "program"]:
                return None
            for r in rd:
                subs[r["id"]] = json.loads(r["program"])
    except Exception:
        return None
    if len(subs) != 1000:
        return None
    return subs

# Find top clean-room 1000-puzzle CSVs in official_arena
cands = []
for root, dirs, files in os.walk(ARENA_DIR):
    for fn in files:
        if not fn.endswith(".csv"): continue
        p = os.path.join(root, fn)
        if os.path.getsize(p) < 500000: continue
        if "metrics" in fn or "practice" in fn or "per_puzzle" in fn: continue
        sub = load_full_sub(p)
        if sub is not None:
            tot = sum(len(v) for v in sub.values())
            cands.append((tot, p, sub))

cands.sort(key=lambda x: x[0])
print(f"Found {len(cands)} full 1000-puzzle clean-room CSVs in official_arena:")
for tot, p, _ in cands[:25]:
    rel = os.path.relpath(p, ARENA_DIR)
    print(f"  {tot:7d}  {rel}")

# Check simple min across ALL clean-room donors vs superfusion_v8
v8_path = os.path.join(ARENA_DIR, "sub_official_superfusion_v8.csv")
v8 = load_full_sub(v8_path)
v8_tot = sum(len(v) for v in v8.values())

all_min = 0
beat_v8 = 0
for pid in puzzles:
    m = min(len(sub[pid]) for _, _, sub in cands)
    all_min += m
    if m < len(v8[pid]): beat_v8 += 1
print(f"\nsuperfusion_v8 = {v8_tot}, simple min across all clean-room CSVs = {all_min} (beat v8 on {beat_v8} puzzles)")

# Analyze superfusion_v8 DAG structure & gap vs numerical public benchmark
def eval_prog(p, prog):
    reg = [0] * 48
    for i, v in enumerate(p["starts"]): reg[i] = v
    seen = set(p["starts"])
    dups = 0
    nodes = []
    for op, i, j, k in prog:
        a, b = reg[i], reg[j]
        v = a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a//b
        reg[k] = v
        if v in seen: dups += 1
        seen.add(v)
        nodes.append((v, op, a, b))
    return nodes, dups, seen

dup_tot = 0
dup_puz = 0
dead_tot = 0
cone_hist = collections.Counter()
gap_by_bits = collections.defaultdict(lambda: [0, 0, 0]) # cnt, v8_sum, pub_sum
beats_pub = 0
ties_pub = 0
top_gaps = []

for pid, p in puzzles.items():
    nodes, dups, seen = eval_prog(p, v8[pid])
    if dups > 0:
        dup_puz += 1
        dup_tot += dups
    starts = set(p["starts"])
    tset = set(p["targets"])
    users = collections.defaultdict(int)
    for v, op, a, b in nodes:
        users[a] += 1
        if b != a: users[b] += 1
    dead = sum(1 for v, _, _, _ in nodes if v not in tset and users[v] == 0)
    dead_tot += dead

    # Reachable targets per node
    reach = collections.defaultdict(set)
    for v, op, a, b in reversed(nodes):
        if v in tset: reach[v].add(v)
        if a not in starts: reach[a] |= reach[v]
        if b not in starts: reach[b] |= reach[v]
    priv_per_t = collections.Counter()
    for v, op, a, b in nodes:
        if len(reach[v]) == 1:
            priv_per_t[next(iter(reach[v]))] += 1
    for t in tset:
        if t not in starts: cone_hist[priv_per_t[t]] += 1

    lv8 = len(v8[pid])
    lpub = pub_lens[pid]
    if lv8 < lpub: beats_pub += 1
    elif lv8 == lpub: ties_pub += 1
    lb = (p["limit"].bit_length() // 10) * 10
    gap_by_bits[lb][0] += 1
    gap_by_bits[lb][1] += lv8
    gap_by_bits[lb][2] += lpub
    top_gaps.append((lv8 - lpub, lv8, lpub, len(tset), p["limit"].bit_length(), pid))

print(f"\nsuperfusion_v8 diagnostics:")
print(f"  Duplicate writes: {dup_tot} across {dup_puz} puzzles; Dead ops: {dead_tot}")
print(f"  vs public benchmark (123788): beats={beats_pub}, ties={ties_pub}, behind={1000-beats_pub-ties_pub}, gap=+{v8_tot-sum(pub_lens.values())}")
print("  Private cone size (incl target) histogram:")
for k in sorted(cone_hist):
    if k <= 12 or cone_hist[k] >= 5:
        print(f"    size {k:2d}: {cone_hist[k]:5d}")
print("  Gap vs public benchmark by limit bit-length:")
for b in sorted(gap_by_bits):
    c, s8, sp = gap_by_bits[b]
    print(f"    L_bits {b:2d}-{b+9:2d}: {c:3d} puz | v8={s8:6d}, pub_bench={sp:6d}, gap=+{s8-sp:5d} (avg +{(s8-sp)/c:.1f}/puz)")

top_gaps.sort(reverse=True)
print("  Top 15 biggest gaps (v8 - pub_bench):")
for g in top_gaps[:15]:
    print(f"    {g[5]}: v8={g[1]:3d}, pub_bench={g[2]:3d}, gap=+{g[0]:3d} (#T={g[3]}, L_bits={g[4]})")
