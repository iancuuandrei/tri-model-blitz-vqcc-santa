import csv, json, collections, math

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ZIKUAN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"

def load_puzzles():
    out = {}
    with open(PUZZLES_CSV, newline="") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = {
                "id": r["id"],
                "starts": json.loads(r["starting_values"]),
                "targets": json.loads(r["targets"]),
                "limit": int(r["value_limit"]),
            }
    return out

def load_sub(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = json.loads(r["program"])
    return out

def eval_prog(p, prog):
    reg = [0] * 48
    for i, v in enumerate(p["starts"]): reg[i] = v
    nodes = []
    for idx, (op, i, j, k) in enumerate(prog):
        a, b = reg[i], reg[j]
        v = a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a//b
        reg[k] = v
        nodes.append((idx, v, op, a, b))
    return nodes

puzzles = load_puzzles()
z = load_sub(ZIKUAN_CSV)

# Inspect 4 diverse puzzles in detail:
# - scored_0003 (close_targets, len=180?)
# - scored_0006 (close_targets, len=105?)
# - scored_0024 (small_L)
# - scored_0051 (hard_indep, 259 ops)
for pid in ["scored_0024", "scored_0006", "scored_0003", "scored_0051"]:
    p = puzzles[pid]
    nodes = eval_prog(p, z[pid])
    starts = set(p["starts"])
    targets = set(p["targets"])
    users = collections.defaultdict(int)
    for _, v, op, a, b in nodes:
        users[a] += 1
        if b != a: users[b] += 1
    # Check register liveness profile of the EXISTING program
    # Simulate exact last-use register usage of the given program
    reg_live = set(range(len(p["starts"])))
    max_used_reg = max(max(i, j, k) for _, i, j, k in z[pid]) + 1
    # Count how many targets are used by other instructions!
    t_used = sum(1 for t in targets if users[t] > 0)
    # Count how many nodes have use==1, use==2, use>=3
    u_hist = collections.Counter(users[v] for _, v, _, _, _ in nodes if v not in targets)
    print(f"\n=== {pid}: starts={p['starts']}, #T={len(targets)}, L_bits={p['limit'].bit_length()}, len={len(nodes)}, max_reg={max_used_reg}, targets_reused={t_used} ===")
    print(f"  non-target use counts: u1={u_hist[1]}, u2={u_hist[2]}, u3={u_hist[3]}, u4+={sum(c for k,c in u_hist.items() if k>=4)}")
    # Check pairwise target ratios & differences & GCDs
    ts = p["targets"]
    small_diffs = [(ts[j]-ts[i], i, j) for i in range(len(ts)) for j in range(i+1, len(ts)) if (ts[j]-ts[i]).bit_length() <= 20]
    exact_mults = [(ts[j]//ts[i], i, j) for i in range(len(ts)) for j in range(i+1, len(ts)) if ts[j] % ts[i] == 0]
    big_gcds = [(math.gcd(ts[i], ts[j]), i, j) for i in range(len(ts)) for j in range(i+1, len(ts)) if math.gcd(ts[i], ts[j]).bit_length() >= 15]
    print(f"  target structure: small_diffs(<=20b)={len(small_diffs)}, exact_mults={len(exact_mults)}, big_gcds(>=15b)={len(big_gcds)}")
    if pid in ("scored_0024", "scored_0006"):
        for idx, v, op, a, b in nodes[:40]:
            tag = " [T]" if v in targets else ""
            print(f"    {idx:3d}: {v:18d} = {a} {op} {b} (u={users[v]}){tag}")
    if pid == "scored_0051":
        # Check which targets share which >=20-bit nodes!
        # Reachability from each node to targets
        reach = collections.defaultdict(set)
        for _, v, op, a, b in reversed(nodes):
            if v in targets: reach[v].add(v)
            if a not in starts: reach[a] |= reach[v]
            if b not in starts: reach[b] |= reach[v]
        # Print nodes in bits 25-60 with reach >= 2
        mid_shared = [(v, len(reach[v]), users[v], op, a, b) for _, v, op, a, b in nodes if v.bit_length() >= 25 and len(reach[v]) >= 2]
        print(f"  nodes >=25b reaching >=2 targets: {len(mid_shared)}")
        for v, nr, u, op, a, b in mid_shared[:20]:
            print(f"    v={v:15d} ({v.bit_length():2d}b) reaches {nr:2d} targets (u={u}) = {a} {op} {b}")
