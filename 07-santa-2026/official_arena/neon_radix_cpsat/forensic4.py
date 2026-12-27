import csv, json, math

OFFICIAL_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PRACTICE_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv"
BASELINE_SUB = r"D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_official_fused_v1.csv"

def factor(n):
    f = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f

print("=== scored_0006 hidden basis ===")
for x in [261389, 327190, 571027, 835418]:
    print(f"  {x} = {factor(x)}, x-1={factor(x-1)}, x+1={factor(x+1)}, sqrt={math.isqrt(x)}^2+{x-math.isqrt(x)**2}")

print("\n=== scored_0008 hidden basis ===")
for x in [8044704, 9186048, 8286407, 8294904, 256630455, 51159971952, 61041289184, 73249549874]:
    print(f"  {x} = {factor(x) if x < 10**9 else 'big'}, gcd with 8044704={math.gcd(x, 8044704)}, with 9186048={math.gcd(x, 9186048)}")

print("gcd(8044704, 9186048) =", math.gcd(8044704, 9186048), "factor:", factor(math.gcd(8044704, 9186048)))
print("8044704 / gcd =", 8044704 // math.gcd(8044704, 9186048), "9186048 / gcd =", 9186048 // math.gcd(8044704, 9186048))

# Check ALL 32 targets of scored_0006 against A=261389, B=327190, C=571027, D=835418
with open(OFFICIAL_PUZZLES) as f:
    official = {r["id"]: (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"])) for r in csv.DictReader(f)}

starts, ts, lim = official["scored_0006"]
print("\n=== ALL 32 targets of scored_0006 ===")
basis = [("A", 261389), ("B", 327190), ("C", 571027), ("D", 835418)]
for i, t in enumerate(ts):
    hits = []
    for name, b in basis:
        q = round(t / b)
        r = t - q * b
        if abs(r) <= 10000:
            hits.append(f"{name}*{q}{r:+d}")
    print(f"  t[{i:2d}] = {t:17d} | {', '.join(hits)}")

# Check what baseline program for scored_0269 does (all 461 ops summary)
with open(BASELINE_SUB) as f:
    subs = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}

prog = subs["scored_0269"]
starts, ts, lim = official["scored_0269"]
regs = [0]*48
for i, v in enumerate(starts): regs[i] = v
tset = set(ts)
t_steps = []
mul_counts = {}
for idx, (op, a, b, c) in enumerate(prog):
    va, vb = regs[a], regs[b]
    if op == "+": v = va + vb
    elif op == "-": v = va - vb
    elif op == "*": v = va * vb; mul_counts[vb] = mul_counts.get(vb, 0) + 1; mul_counts[va] = mul_counts.get(va, 0) + 1
    elif op == "/": v = va // vb
    regs[c] = v
    if v in tset:
        t_steps.append((idx, v))
print(f"\n=== scored_0269 baseline (len={len(prog)}) ===")
print("Top multiplied values:", sorted(mul_counts.items(), key=lambda x: -x[1])[:10])
print("Target arrival steps:", [x[0] for x in t_steps])
print("Step gaps between targets:", [t_steps[i+1][0] - t_steps[i][0] for i in range(len(t_steps)-1)])

# Also check baseline winners breakdown across all 1000 puzzles!
with open(r"D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_official_fused_v1.csv.report.json") as f:
    rep = json.load(f)
from collections import Counter
wc = Counter(rep["winners"].values())
print("\nBaseline report winners:", wc)
# Check per-winner total ops
w_ops = Counter()
for pid, w in rep["winners"].items():
    w_ops[w] += len(subs[pid])
for w, cnt in wc.most_common():
    print(f"  {w:20s}: {cnt:4d} puzzles, {w_ops[w]:7d} ops, avg={w_ops[w]/cnt:.1f}")
