import csv, json, os

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
P = {}
with open(PUZ_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))

def parse_r(path):
    cur = None; pid = None
    with open(path) as f:
        for line in f:
            w = line.split()
            if not w: continue
            if w[0] == "R":
                if cur is not None: yield pid, cur
                pid = w[1]; cur = []
            elif cur is not None and w[0] in "+-*/":
                cur.append((w[0], int(w[1]), int(w[2]), int(w[3])))
    if cur is not None: yield pid, cur

for pid, prog in parse_r(os.path.join(BASE, "clean9_v5_out.txt")):
    sv, tg, lim, regs = P[pid]
    tset = set(tg)
    R = list(sv) + [None]*(regs - len(sv))
    vals = []
    hist_bits = [0]*13 # 5-bit buckets
    uses = {}
    for step, (op, a, b, d) in enumerate(prog):
        x, y = R[a], R[b]
        if op == '+': v = x + y
        elif op == '-': v = x - y
        elif op == '*': v = x * y
        else: v = x // y
        uses[x] = uses.get(x, 0) + 1
        uses[y] = uses.get(y, 0) + 1
        R[d] = v
        vals.append((step, op, x, y, v, v in tset))
        hist_bits[min(12, v.bit_length()//5)] += 1
    print(f"\n=== OWN clean_v5: {pid} len={len(prog)} nT={len(tg)} ===")
    print("  bit-len hist (0..4, 5..9, ..., 60+):", hist_bits)
    # Count how many intermediate values have >=2 uses vs ==1 use
    u1 = sum(1 for _,_,_,_,v,ist in vals if not ist and uses.get(v,0) <= 1)
    u2 = sum(1 for _,_,_,_,v,ist in vals if not ist and uses.get(v,0) == 2)
    u3 = sum(1 for _,_,_,_,v,ist in vals if not ist and uses.get(v,0) >= 3)
    print(f"  non-target out-degree: use<=1: {u1}, use==2: {u2}, use>=3: {u3}")
    if pid in ("scored_0797", "scored_0055"):
        for step, op, x, y, v, ist in vals:
            tag = " [TARGET]" if ist else f" (u={uses.get(v,0)})"
            print(f"  {step:2d}: {x:13d} {op} {y:13d} = {v:13d} ({v.bit_length():2d}b){tag}")
