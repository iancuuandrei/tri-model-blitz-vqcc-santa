import csv, json, math, random, collections
from elflib import *
PZ = load_puzzles()
rows = json.load(open("puzzle_table.json"))
ind = [r["id"] for r in rows if r["span"] <= 1.3 and r["maxstart"] >= 100]
def is_prime(n):
    if n < 2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n % p == 0: return n == p
    d = n - 1; s = 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):
        x = pow(a, d, n)
        if x in (1, n-1): continue
        for _ in range(s-1):
            x = x * x % n
            if x == n-1: break
        else: return False
    return True
# 1. prime fraction vs 1/ln T
obs = 0; exp = 0.0; n = 0
resid_small = collections.Counter(); tot_pairs = 0; exp_small = 0.0
ratioL = []
umin = []
for pid in ind:
    P = PZ[pid]; S = P["starts"]; L = P["limit"]
    ratioL.append(L / P["targets"][-1])
    for T in P["targets"]:
        n += 1; obs += is_prime(T); exp += 1 / math.log(T)
        umin.append(T / L)
        for s in S:
            r = T % s
            tot_pairs += 1
            # is residue 0 or a start or < 8 ?
            if r == 0 or r in S or r < 4 or s - r < 4: resid_small["hit"] += 1
            exp_small += min(1.0, (1 + len([x for x in S if x < s]) + 3 + 3) / s)
print("independent targets", n, "primes observed", obs, "expected (uniform)", round(exp, 1))
print("residue-vs-start hits", resid_small["hit"], "expected", round(exp_small, 1), "of", tot_pairs)
print("L/maxT: min %.3f med %.3f max %.3f" % (min(ratioL), sorted(ratioL)[len(ratioL)//2], max(ratioL)))
print("T/L: min %.4f; deciles" % min(umin), [round(sorted(umin)[int(len(umin)*q/10)], 3) for q in range(1, 10)])
# practice families
with open(os.path.join(ROOT, "data", "official", "practice_puzzles.csv"), newline="", encoding="utf-8-sig") as f:
    pr = list(csv.DictReader(f))
c = collections.Counter((r["family"], r["design_tier"]) for r in pr)
print(sorted(c.items()))
for r in pr:
    if r["family"] == "independent":
        T = json.loads(r["targets"]); L = int(r["value_limit"])
        print(r["id"], r["design_tier"], json.loads(r["starting_values"]), len(T), "Lbits %.1f" % math.log2(L), "minT/L %.3f maxT/L %.3f" % (T[0]/L, T[-1]/L))
