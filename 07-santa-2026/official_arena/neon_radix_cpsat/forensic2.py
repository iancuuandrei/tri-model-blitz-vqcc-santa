import csv, json, math
from collections import Counter, defaultdict

OFFICIAL_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PRACTICE_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv"
BASELINE_SUB = r"D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_official_fused_v1.csv"

def load_puzzles(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["starts"] = json.loads(row["starting_values"])
            row["targets"] = json.loads(row["targets"])
            row["limit"] = int(row["value_limit"])
            rows.append(row)
    return rows

def load_subs(path):
    subs = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            subs[row["id"]] = json.loads(row["program"])
    return subs

def factor_small(n, limit=10000):
    f = {}
    d = 2
    while d * d <= n and d <= limit:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f

def inspect_puzzle_deep(p, label=""):
    print(f"\n================ {p['id']} ({label}) ================")
    print(f"starts={p['starts']}  n_targets={len(p['targets'])}  limit={p['limit']} ({p['limit'].bit_length()} bits, ratio={p['limit']/max(p['targets']):.3f})")
    ts = p["targets"]
    for idx, t in enumerate(ts):
        # Check relations to previous targets
        rels = []
        # diff to previous
        for j in range(max(0, idx-5), idx):
            d = t - ts[j]
            if d < 100000:
                rels.append(f"t[{j}]+{d}")
        # ratio to any previous target
        for j in range(idx):
            q, rem = divmod(t, ts[j])
            if rem == 0 and q <= 10000:
                rels.append(f"t[{j}]*{q}")
            elif min(rem, ts[j]-rem) <= 10000 and q <= 10000:
                if rem <= ts[j]-rem:
                    rels.append(f"t[{j}]*{q}+{rem}")
                else:
                    rels.append(f"t[{j}]*{q+1}-{ts[j]-rem}")
            # also check t * m ~= ts[j] * n for small m in 2..12
            for m in range(2, 13):
                tm = t * m
                q2, rem2 = divmod(tm, ts[j])
                if rem2 == 0 and q2 <= 200 and math.gcd(m, q2) == 1:
                    rels.append(f"t[{j}]*{q2}/{m}")
                elif min(rem2, ts[j]-rem2) <= 1000 and q2 <= 200 and math.gcd(m, q2) == 1:
                    r_signed = rem2 if rem2 <= ts[j]-rem2 else -(ts[j]-rem2)
                    q_use = q2 if rem2 <= ts[j]-rem2 else q2+1
                    rels.append(f"(t[{j}]*{q_use}{r_signed:+d})/{m}")
        # Check product of two previous targets
        for j in range(idx):
            for k in range(j, idx):
                prod = ts[j] * ts[k]
                if prod > t + 10000:
                    break
                if abs(prod - t) <= 10000:
                    rels.append(f"t[{j}]*t[{k}]{t-prod:+d}")
        # Check sum of two previous targets
        tset = set(ts[:idx])
        for j in range(idx):
            if (t - ts[j]) in tset:
                rels.append(f"t[{j}]+t[?]")
                break
        # Check small factorization
        fac = factor_small(t, 1000)
        rem_big = max(fac.keys())
        fac_str = ""
        if rem_big <= 100000:
            fac_str = f"SMOOTH:{fac}"
        else:
            # check t +- d for d in 1..30
            for d in range(1, 31):
                for sgn in (1, -1):
                    f2 = factor_small(t + sgn*d, 500)
                    if max(f2.keys()) <= 10000:
                        fac_str = f"t{sgn*d:+d}={f2}"
                        break
                if fac_str:
                    break
        rel_str = ", ".join(rels[:3])
        print(f"  t[{idx:2d}] = {t:19d} ({t.bit_length():2d}b) | {rel_str:38s} | {fac_str}")

practice = load_puzzles(PRACTICE_PUZZLES)
for fam in ["multiplicative", "shared", "mixed", "independent"]:
    cands = [p for p in practice if p["family"] == fam]
    inspect_puzzle_deep(cands[0], fam)
    inspect_puzzle_deep(cands[1], fam)

# Also check baseline ops per family on official using a classifier, and inspect 2 official baseline solutions!
official = load_puzzles(OFFICIAL_PUZZLES)
subs = load_subs(BASELINE_SUB)

print("\n=== INSPECTING BASELINE PROGRAMS ===")
for pid in ["scored_0001", "scored_0006", "scored_0269"]:
    p = next(x for x in official if x["id"] == pid)
    prog = subs[pid]
    # Simulate to see what values are computed!
    regs = [0]*48
    for i, v in enumerate(p["starts"]):
        regs[i] = v
    vals = []
    op_counts = Counter()
    for op, a, b, c in prog:
        op_counts[op] += 1
        va, vb = regs[a], regs[b]
        if op == "+": v = va + vb
        elif op == "-": v = va - vb
        elif op == "*": v = va * vb
        elif op == "/": v = va // vb
        regs[c] = v
        vals.append((op, va, vb, v))
    print(f"\n{pid}: len={len(prog)} ops={dict(op_counts)} starts={p['starts']} n_tgts={len(p['targets'])}")
    print("  first 40 ops:")
    for idx, (op, va, vb, v) in enumerate(vals[:40]):
        mark = " *TGT*" if v in p["targets"] else ""
        print(f"    {idx:3d}: {va} {op} {vb} = {v}{mark}")
