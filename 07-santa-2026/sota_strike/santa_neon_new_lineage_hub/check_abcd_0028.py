import csv, json, math

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

init, targ, vlim = puzzles['scored_0028']
t = sorted(targ)
# Wait: check ALL pairwise products of {A, B, C, D}!
base = {'A': 31741, 'B': 473240, 'C': 513059, 'D': 641103}
prods = {}
names = list(base.keys())
for i in range(len(names)):
    for j in range(i, len(names)):
        ni, nj = names[i], names[j]
        prods[f"{ni}*{nj}"] = base[ni] * base[nj]
# Also cubes/triples!
for i in range(len(names)):
    for j in range(i, len(names)):
        for k in range(j, len(names)):
            ni, nj, nk = names[i], names[j], names[k]
            prods[f"{ni}*{nj}*{nk}"] = base[ni] * base[nj] * base[nk]

print("=== Checking ALL 32 targets of scored_0028 against products of {A=31741, B=473240, C=513059, D=641103} ===")
for idx, x in enumerate(t):
    hits = []
    for pname, pv in prods.items():
        if x < pv // 2: continue
        q, r = divmod(x, pv)
        if r > pv // 2: q += 1; r -= pv
        if q >= 1 and abs(r) <= 100000:
            hits.append((abs(r), pname, q, r))
    hits.sort()
    if hits:
        _, pname, q, r = hits[0]
        print(f"T[{idx:2d}] ({x.bit_length():2d}b) = {q:10d} * ({pname:7s}) {r:+8d}  | alt={[(p,qq,rr) for _,p,qq,rr in hits[1:3]]}")
    else:
        print(f"T[{idx:2d}] ({x.bit_length():2d}b) = {x}  [UNEXPLAINED by A,B,C,D]")
