import csv, json, collections, sys
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\scripts")
import base_lib

P = {r["id"]: (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]))
     for r in csv.DictReader(open(r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"))}
S = {r["id"]: json.loads(r["program"])
     for r in csv.DictReader(open(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"))}
forensic = json.load(open(r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\forensic_1000.json"))

by_fam = collections.defaultdict(list)
for r in forensic:
    by_fam[r["fam_est"]].append(r)

for fam in ["independent_like", "mixed_like", "shared_or_mixed", "multiplicative_or_shared"]:
    items = sorted(by_fam[fam], key=lambda x: -x["excess"])
    print(f"=== {fam} (n={len(items)}) top 8 ===")
    for r in items[:8]:
        pid = r["id"]
        s, t, L = P[pid]
        bases = base_lib.detect(s, t, L)
        bstr = ", ".join(f"({b.bit_length()}b,cov={len(sp)})" for b, sp in bases[:3])
        print(f"  {pid}: len={r['n']:3d} lb={r['lb']:2d} maxB={r['max_b']:2d} minB={r['min_b']:2d} peak={r['peak_live']:2d} nBases={len(bases)} {bstr}")

# Also inspect scored_0129 from starts.csv vs submission.csv to see how starts.csv was constructed!
st = []
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\vendor\slow_cooling\starts.csv") as f:
    for r in csv.DictReader(f):
        if r["id"] == "scored_0129":
            st.append(json.loads(r["program"]))
print("\n=== scored_0129 starts.csv[0] first 35 steps ===")
s, t, L = P["scored_0129"]
tset = set(t)
reg = list(s) + [None]*48
for idx, (op, i, j, d) in enumerate(st[0][:35]):
    a, b = reg[i], reg[j]
    v = a+b if op=="+" else a-b if op=="-" else a*b if op=="*" else a//b
    reg[d] = v
    print(f"  {idx:3d}: r{d:2d} = {a} {op} {b} = {v} ({v.bit_length()}b){' T' if v in tset else ''}")
