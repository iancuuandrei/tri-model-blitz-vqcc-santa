import csv, json

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ZIKUAN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
YESHEN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\best_verified.csv"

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

pid = "scored_0258"
p = puzzles[pid]
vz = eval_prog(p, z[pid])
vy = eval_prog(p, y[pid])
sz = {v: (idx, op, a, b) for idx, v, op, a, b in vz}
sy = {v: (idx, op, a, b) for idx, v, op, a, b in vy}
tset = set(p["targets"])

# Find all targets whose recipe CHANGED between Z and Y!
print(f"=== {pid}: targets whose recipe changed between Z and Y ===")
for t in p["targets"]:
    rz = sz[t][1:]
    ry = sy[t][1:]
    if rz != ry:
        print(f"  TARGET {t}:")
        print(f"    Z: {rz[1]} {rz[0]} {rz[2]}")
        print(f"    Y: {ry[1]} {ry[0]} {ry[2]}")

# Also check WHICH shared nodes changed recipes!
print(f"\n=== {pid}: non-target shared nodes whose recipe changed ===")
for v in sorted(set(sz) & set(sy)):
    if v in tset: continue
    rz = sz[v][1:]
    ry = sy[v][1:]
    if rz != ry:
        print(f"  NODE {v}: Z=({rz[1]} {rz[0]} {rz[2]}) vs Y=({ry[1]} {ry[0]} {ry[2]})")
