import csv, json, os, collections

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ARENA_DIR = r"D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena"
V8_CSV = os.path.join(ARENA_DIR, "sub_official_superfusion_v8.csv")

puzzles = {}
with open(PUZZLES_CSV, newline="") as f:
    for r in csv.DictReader(f):
        puzzles[r["id"]] = {"starts": json.loads(r["starting_values"]), "targets": json.loads(r["targets"]), "limit": int(r["value_limit"])}

def load_sub(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f): out[r["id"]] = json.loads(r["program"])
    return out

v8 = load_sub(V8_CSV)

# Check best CSV per top-level subdir of official_arena!
print("=== Top clean-room donor per solver family in official_arena ===")
for d in sorted(os.listdir(ARENA_DIR)):
    dp = os.path.join(ARENA_DIR, d)
    if not os.path.isdir(dp): continue
    best = None
    for root, dirs, files in os.walk(dp):
        for fn in files:
            if not fn.endswith(".csv") or "metrics" in fn or "practice" in fn or "per_puzzle" in fn: continue
            p = os.path.join(root, fn)
            if os.path.getsize(p) < 500000: continue
            try:
                with open(p, newline="") as f:
                    rd = csv.DictReader(f)
                    if not rd.fieldnames or rd.fieldnames[:2] != ["id", "program"]: continue
                    cnt = 0; tot = 0
                    for r in rd:
                        cnt += 1
                        tot += r["program"].count('["')
                    if cnt == 1000:
                        if best is None or tot < best[0]:
                            best = (tot, p)
            except Exception:
                pass
    if best:
        print(f"  {best[0]:7d}  {os.path.relpath(best[1], ARENA_DIR)}")

# Inspect scored_0369 and scored_0051 in superfusion_v8!
for pid in ["scored_0369", "scored_0671", "scored_0051"]:
    p = puzzles[pid]
    prog = v8[pid]
    reg = [0] * 48
    for i, v in enumerate(p["starts"]): reg[i] = v
    nodes = []
    users = collections.defaultdict(int)
    for idx, (op, i, j, k) in enumerate(prog):
        a, b = reg[i], reg[j]
        v = a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a//b
        reg[k] = v
        nodes.append((idx, v, op, a, b))
        users[a] += 1
        if b != a: users[b] += 1
    tset = set(p["targets"])
    bits_hist = collections.Counter()
    for _, v, op, a, b in nodes:
        bkt = (v.bit_length() // 10) * 10
        bits_hist[(bkt, "T" if v in tset else ("S" if users[v] >= 2 else "P"))] += 1
    print(f"\n=== v8 {pid}: len={len(nodes)}, #T={len(tset)}, L_bits={p['limit'].bit_length()}, starts={p['starts']} ===")
    for bkt in sorted(set(k[0] for k in bits_hist)):
        print(f"  bits {bkt:2d}-{bkt+9:2d}: shared(u>=2)={bits_hist[(bkt,'S')]:3d}, priv(u=1)={bits_hist[(bkt,'P')]:3d}, target={bits_hist[(bkt,'T')]:3d}")
    # Print 20 ops from end
    print("  Last 18 ops:")
    for idx, v, op, a, b in nodes[-18:]:
        print(f"    {idx:3d}: {v:20d} ({v.bit_length():2d}b) = {a} {op} {b} (u={users[v]}){' [T]' if v in tset else ''}")
