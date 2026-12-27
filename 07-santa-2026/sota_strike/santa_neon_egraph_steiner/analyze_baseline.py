import csv, json, collections, math, sys
from pathlib import Path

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
    vals = []
    op_counts = collections.Counter()
    peak_reg = len(p["starts"])
    max_reg_idx = len(p["starts"]) - 1
    seen = set(p["starts"])
    dups = 0
    for op, i, j, k in prog:
        a, b = reg[i], reg[j]
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        elif op == "/": v = a // b
        else: raise ValueError(op)
        reg[k] = v
        vals.append((v, op, a, b))
        op_counts[op] += 1
        if k > max_reg_idx: max_reg_idx = k
        if v in seen: dups += 1
        seen.add(v)
    return vals, op_counts, max_reg_idx + 1, dups, seen

puzzles = load_puzzles()
z = load_sub(ZIKUAN_CSV)
y = load_sub(YESHEN_CSV)
m = load_sub(MERGED_CSV)
s = load_starts(STARTS_CSV)

print(f"Loaded {len(puzzles)} puzzles")
print(f"Zikuan total: {sum(len(v) for v in z.values())}")
print(f"Yeshen total: {sum(len(v) for v in y.values())}")
print(f"Merged total: {sum(len(v) for v in m.values())}")
print(f"Starts puzzles: {len(s)}, total programs: {sum(len(v) for v in s.values())}")

z_better = 0; y_better = 0; same_len = 0; diff_vset_same_len = 0
best_min = 0
y_wins = []
m_wins = []
s_wins = []
diff_vsets = 0
op_tot = collections.Counter()
dup_puzzles = []
len_hist = collections.Counter()
max_reg_48 = 0
outdeg_hist = collections.Counter()
private_counts = []

for pid, p in puzzles.items():
    lz, ly, lm = len(z[pid]), len(y[pid]), len(m[pid])
    best_min += min(lz, ly, lm)
    if ly < lz:
        y_better += 1
        y_wins.append((pid, lz, ly, lz - ly))
    elif lz < ly:
        z_better += 1
    else:
        same_len += 1
    if lm < min(lz, ly):
        m_wins.append((pid, min(lz, ly), lm))
    for sp in s.get(pid, []):
        if len(sp) < min(lz, ly, lm):
            s_wins.append((pid, min(lz, ly, lm), len(sp)))

    vz, opz, mrz, dupz, seenz = eval_prog(p, z[pid])
    vy, opy, mry, dupy, seeny = eval_prog(p, y[pid])
    op_tot += opz
    if mrz == 48: max_reg_48 += 1
    if dupz > 0: dup_puzzles.append((pid, dupz, lz))
    if seenz != seeny:
        diff_vsets += 1
        if lz == ly: diff_vset_same_len += 1
    len_hist[lz // 50 * 50] += 1

    # Compute out-degree in DAG (value-level)
    targets_set = set(p["targets"])
    starts_set = set(p["starts"])
    users = collections.defaultdict(int)
    for v, op, a, b in vz:
        users[a] += 1
        if b != a: users[b] += 1
    non_target_computed = [v for v, _, _, _ in vz if v not in targets_set]
    deg1 = sum(1 for v in non_target_computed if users[v] == 1)
    deg2 = sum(1 for v in non_target_computed if users[v] == 2)
    deg3p = sum(1 for v in non_target_computed if users[v] >= 3)
    deg0 = sum(1 for v in non_target_computed if users[v] == 0)
    outdeg_hist[0] += deg0
    outdeg_hist[1] += deg1
    outdeg_hist[2] += deg2
    outdeg_hist[3] += deg3p

print(f"\nComparison Zikuan vs Yeshen:")
print(f"  Zikuan strictly better: {z_better}")
print(f"  Yeshen strictly better: {y_better} (total gain over Zikuan: {sum(x[3] for x in y_wins)})")
print(f"  Same len: {same_len} (of which DIFFERENT value sets: {diff_vset_same_len})")
print(f"  Total puzzles with DIFFERENT value sets Z vs Y: {diff_vsets}")
print(f"  Merged strictly better than min(Z,Y): {len(m_wins)}")
print(f"  Starts strictly better than min(Z,Y,M): {len(s_wins)}")
print(f"  Simple min(Z,Y,M) total: {best_min}")
if y_wins:
    print(f"  Sample Yeshen wins: {y_wins[:20]}")

print(f"\nZikuan DAG stats:")
print(f"  Op counts: {dict(op_tot)}")
print(f"  Puzzles hitting reg 47 (48 regs): {max_reg_48}")
print(f"  Puzzles with duplicate computed values: {dup_puzzles}")
print(f"  Non-target computed node out-degrees: deg0(dead)={outdeg_hist[0]}, deg1(chain/private)={outdeg_hist[1]}, deg2={outdeg_hist[2]}, deg3+={outdeg_hist[3]}")
print(f"  Length buckets (50s): {sorted(len_hist.items())}")
