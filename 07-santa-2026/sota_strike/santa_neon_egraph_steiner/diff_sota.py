import csv, json, collections

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ZIKUAN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
YESHEN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\best_verified.csv"

def load_puzzles():
    out = {}
    with open(PUZZLES_CSV, newline="") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = {"starts": json.loads(r["starting_values"]), "targets": json.loads(r["targets"]), "limit": int(r["value_limit"])}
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
    vals = []
    for op, i, j, k in prog:
        a, b = reg[i], reg[j]
        v = a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a//b
        reg[k] = v
        vals.append((v, op, a, b))
    return vals

puzzles = load_puzzles()
z = load_sub(ZIKUAN_CSV)
y = load_sub(YESHEN_CSV)

print("=== DIFF BETWEEN ZIKUAN (123788) AND YESHEN (123790) ON ALL 56 DIFFERING PUZZLES ===")
diffs = []
for pid, p in puzzles.items():
    vz = eval_prog(p, z[pid])
    vy = eval_prog(p, y[pid])
    sz = set(v for v,_,_,_ in vz)
    sy = set(v for v,_,_,_ in vy)
    if sz != sy:
        inter = len(sz & sy)
        only_z = len(sz - sy)
        only_y = len(sy - sz)
        diffs.append((abs(len(vz)-len(vy)), len(vz), len(vy), inter, only_z, only_y, pid, p["limit"].bit_length()))

diffs.sort(key=lambda x: (-x[0], x[4]+x[5]))
for d in diffs[:30]:
    print(f"  {d[6]}: Z={d[1]:3d}, Y={d[2]:3d} (diff={d[2]-d[1]:+2d}) | shared={d[3]:3d}, only_Z={d[4]:3d}, only_Y={d[5]:3d} | L_bits={d[7]}")

# Print exact node diff for the SMALLEST strict improvement between Z and Y!
print("\n=== DETAILED DIFF OF STRICT IMPROVEMENTS ===")
for _, lz, ly, inter, oz, oy, pid, lb in diffs:
    if lz != ly and oz + oy <= 30:
        p = puzzles[pid]
        vz = eval_prog(p, z[pid])
        vy = eval_prog(p, y[pid])
        sz = {v: (op, a, b) for v, op, a, b in vz}
        sy = {v: (op, a, b) for v, op, a, b in vy}
        tset = set(p["targets"])
        print(f"\n--- {pid}: Z={lz}, Y={ly} (only_Z={oz}, only_Y={oy}) ---")
        print("  ONLY IN Z:")
        for v, op, a, b in vz:
            if v not in sy:
                print(f"    {v:18d} = {a} {op} {b} {'[T]' if v in tset else ''}")
        print("  ONLY IN Y:")
        for v, op, a, b in vy:
            if v not in sz:
                print(f"    {v:18d} = {a} {op} {b} {'[T]' if v in tset else ''}")
