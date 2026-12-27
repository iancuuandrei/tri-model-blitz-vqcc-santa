import csv, json, collections, math

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ZIKUAN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
YESHEN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\best_verified.csv"
MERGED_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\merged_best_v1.csv"
STARTS_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\vendor\slow_cooling\starts.csv"

def load_puzzles():
    puzzles = {}
    with open(PUZZLES_CSV, newline="") as f:
        for row in csv.DictReader(f):
            puzzles[row["id"]] = {
                "id": row["id"],
                "starts": json.loads(row["starting_values"]),
                "targets": json.loads(row["targets"]),
                "limit": int(row["value_limit"]),
                "regs": int(row["registers"]),
            }
    return puzzles

def load_sub(path):
    subs = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            subs[row["id"]] = json.loads(row["program"])
    return subs

def load_starts(path):
    out = collections.defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out[row["id"]].append(json.loads(row["program"]))
    return out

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
y = load_sub(YESHEN_CSV)
m = load_sub(MERGED_CSV)
s = load_starts(STARTS_CSV)

# 1. Multi-lineage diversity
multi_vset_puzzles = 0
union_extra_nodes = 0
for pid, p in puzzles.items():
    vsets = []
    for prog in [z[pid], y[pid], m[pid]] + s.get(pid, []):
        vs = frozenset(v for _, v, _, _, _ in eval_prog(p, prog))
        if vs not in vsets:
            vsets.append(vs)
    if len(vsets) > 1:
        multi_vset_puzzles += 1
        u = set().union(*vsets)
        union_extra_nodes += len(u) - min(len(vs) for vs in vsets)

print(f"Puzzles with >=2 distinct value sets across Z,Y,M,S: {multi_vset_puzzles} (total extra union nodes: {union_extra_nodes})")

# 2. Analyze target private cone sizes across all 1000 puzzles
cone_sizes = collections.Counter()
total_private_nodes = 0
big_cone_puzzles = []

for pid, p in puzzles.items():
    nodes = eval_prog(p, z[pid])
    starts = set(p["starts"])
    targets = set(p["targets"])
    # Build value -> (op, a, b) (last or first)
    def_of = {}
    users = collections.defaultdict(set)
    for idx, v, op, a, b in nodes:
        if v not in def_of:
            def_of[v] = (op, a, b)
        users[a].add(v)
        users[b].add(v)
    # Dominator/private cone of each target: nodes that only reach this one target
    # Compute set of targets reachable from each node (reverse topological)
    reach = collections.defaultdict(set)
    for idx, v, op, a, b in reversed(nodes):
        if v in targets:
            reach[v].add(v)
        r = reach[v]
        if a not in starts: reach[a] |= r
        if b not in starts: reach[b] |= r
    priv_per_t = collections.Counter()
    for idx, v, op, a, b in nodes:
        if len(reach[v]) == 1:
            t = next(iter(reach[v]))
            priv_per_t[t] += 1
            if v not in targets:
                total_private_nodes += 1
    for t in targets:
        if t not in starts:
            cone_sizes[priv_per_t[t]] += 1
    big_cones = sum(max(0, priv_per_t[t] - 1) for t in targets if t not in starts)
    big_cone_puzzles.append((big_cones, len(z[pid]), len(targets), p["limit"].bit_length(), pid))

print(f"\nTotal non-target nodes private to a SINGLE target: {total_private_nodes} / {sum(len(v) for v in z.values())}")
print("Private cone size (including target itself) distribution:")
for k in sorted(cone_sizes):
    print(f"  size {k:2d}: {cone_sizes[k]:5d} targets")

big_cone_puzzles.sort(reverse=True)
print("\nTop 15 puzzles by private-node bloat:")
for row in big_cone_puzzles[:15]:
    print(f"  {row[4]}: priv_nontarget={row[0]}, len={row[1]}, #T={row[2]}, limit_bits={row[3]}")

# 3. Dump a sample puzzle's structure: scored_0001 and scored_0005 and scored_0051
for pid in ["scored_0005", "scored_0001", "scored_0051"]:
    p = puzzles[pid]
    nodes = eval_prog(p, z[pid])
    targets = set(p["targets"])
    starts = set(p["starts"])
    users = collections.defaultdict(int)
    for _, v, op, a, b in nodes:
        users[a] += 1
        if b != a: users[b] += 1
    print(f"\n=== {pid}: starts={p['starts']}, #T={len(p['targets'])}, limit={p['limit']} ({p['limit'].bit_length()}b), len={len(nodes)} ===")
    # Show first 25 and last 25 ops, plus any dup
    seen = set(starts)
    for idx, v, op, a, b in nodes:
        is_dup = v in seen
        seen.add(v)
        tag = (" [TARGET]" if v in targets else "") + (" [DUP!]" if is_dup else "")
        if idx < 25 or idx >= len(nodes) - 25 or is_dup:
            print(f"  {idx:3d}: {v:20d} = {a} {op} {b}  (bits={v.bit_length():2d}, use={users[v]}){tag}")
