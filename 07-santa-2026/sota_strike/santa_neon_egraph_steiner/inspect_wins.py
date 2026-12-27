import csv, json, collections

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ZIKUAN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
YESHEN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\best_verified.csv"
ASTRA_CSV   = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_astra_gpu_sniper\submission_gpu_sniper.csv"

puzzles = {}
with open(PUZZLES_CSV, newline="") as f:
    for r in csv.DictReader(f):
        puzzles[r["id"]] = {"starts": json.loads(r["starting_values"]), "targets": json.loads(r["targets"]), "limit": int(r["value_limit"])}

def load_sub(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f): out[r["id"]] = json.loads(r["program"])
    return out

def eval_prog(p, prog):
    reg = [0] * 48
    for i, v in enumerate(p["starts"]): reg[i] = v
    out = []
    for idx, (op, i, j, k) in enumerate(prog):
        a, b = reg[i], reg[j]
        v = a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a//b
        reg[k] = v
        out.append((idx, v, op, a, b))
    return out

z = load_sub(ZIKUAN_CSV)
y = load_sub(YESHEN_CSV)
a = load_sub(ASTRA_CSV)

for pid, name1, p1, name2, p2 in [
    ("scored_0179", "Z", z["scored_0179"], "ASTRA", a["scored_0179"]),
    ("scored_0224", "Z", z["scored_0224"], "Y", y["scored_0224"]),
]:
    p = puzzles[pid]
    v1 = eval_prog(p, p1)
    v2 = eval_prog(p, p2)
    s1 = {v: (op, x, y_) for _, v, op, x, y_ in v1}
    s2 = {v: (op, x, y_) for _, v, op, x, y_ in v2}
    only1 = [x for x in v1 if x[1] not in s2]
    only2 = [x for x in v2 if x[1] not in s1]
    tset = set(p["targets"])
    print(f"\n=== {pid}: {name1}={len(v1)} vs {name2}={len(v2)} | shared={len(set(s1)&set(s2))}, only_{name1}={len(only1)}, only_{name2}={len(only2)} ===")
    if len(only1) <= 40:
        print(f"  ONLY IN {name1} ({len(only1)}):")
        for _, v, op, x, y_ in only1[:15]:
            print(f"    {v:18d} ({v.bit_length():2d}b) = {x} {op} {y_}")
        print(f"  ONLY IN {name2} ({len(only2)}):")
        for _, v, op, x, y_ in only2[:15]:
            print(f"    {v:18d} ({v.bit_length():2d}b) = {x} {op} {y_}")

# Check c_priv distribution of scored_0183, scored_0069, scored_0051, scored_0258, scored_0001
print("\n=== Private cone sizes of top fat puzzles ===")
for pid in ["scored_0183", "scored_0069", "scored_0051", "scored_0258", "scored_0001", "scored_0010"]:
    p = puzzles[pid]
    nodes = eval_prog(p, z[pid])
    starts = set(p["starts"])
    tset = set(p["targets"])
    users = collections.defaultdict(list)
    def_of = {}
    for _, v, op, x, y_ in nodes:
        def_of[v] = (op, x, y_)
        users[x].append(v)
        if y_ != x: users[y_].append(v)
    cprivs = []
    for _, v, _, _, _ in nodes:
        rem = {u: len(users[u]) for u in users}
        cone = []
        q = []
        def dec(u):
            if u in starts or u in tset: return
            rem[u] -= 1
            if rem[u] == 0:
                cone.append(u); q.append(u)
        op, x, y_ = def_of[v]
        dec(x)
        if y_ != x: dec(y_)
        for u in q:
            _, ux, uy = def_of[u]
            dec(ux)
            if uy != ux: dec(uy)
        if cone:
            cprivs.append((len(cone), v in tset, v.bit_length()))
    cprivs.sort(reverse=True)
    print(f"  {pid} (len={len(nodes)}): top priv_cones (size, isT, bits) = {cprivs[:12]}")
