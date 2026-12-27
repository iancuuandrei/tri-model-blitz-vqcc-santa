"""Counting lower bounds (unbounded DAG and 48-live window) and efficiency of the reference by size."""
import json, math, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub()
rows = json.load(open("puzzle_table.json"))
ind = [r for r in rows if r["span"] <= 1.3 and r["maxstart"] >= 100]
def H_targets(P):
    """entropy (bits) of an unordered m-subset of the observed range [Tmin, Tmax] -- tight version;
       raw version uses m*log2(L)."""
    T = P["targets"]; m = len(T); span = T[-1] - T[0] + 1
    tight = sum(math.log2(span - i) for i in range(m)) - math.lgamma(m + 1) / math.log(2)
    raw = m * math.log2(P["limit"])
    return tight, raw
def lb(H, s, K=None):
    """smallest n with sum_{j=1..n} log2(1.5 * c_j^2) >= H, c_j = #values available to op j."""
    tot = 0.0; n = 0
    while tot < H:
        n += 1; c = s + n - 1
        if K: c = min(c, K)
        tot += math.log2(1.5 * c * c)
    return n
out = []
for r in ind:
    P = PZ[r["id"]]; Ht, Hr = H_targets(P); s = len(P["starts"])
    out.append(dict(id=r["id"], m=r["m"], Lbits=r["Lbits"], len=r["len"], peak=r["peak"], Ht=Ht, Hr=Hr,
                    lb_unb=lb(Ht, s), lb_cap=lb(Ht, s, 48)))
def show(name, g):
    n = len(g)
    if not n: return
    L = sum(x["len"] for x in g)
    print(f"{name:28s} n={n:3d} avg m={sum(x['m'] for x in g)/n:5.1f} avg len={L/n:6.1f} "
          f"LB_unb={sum(x['lb_unb'] for x in g)/n:6.1f} LB_48={sum(x['lb_cap'] for x in g)/n:6.1f} "
          f"len/LB_unb={L/sum(x['lb_unb'] for x in g):.3f} len/LB_48={L/sum(x['lb_cap'] for x in g):.3f} "
          f"tight b/op={sum(x['Ht'] for x in g)/L:.2f} raw b/op={sum(x['Hr'] for x in g)/L:.2f} wall={sum(x['peak']>=48 for x in g)}")
show("20-bit", [x for x in out if x["Lbits"] < 25])
show("30-bit", [x for x in out if 25 <= x["Lbits"] < 35])
show("40-bit m<=16", [x for x in out if 35 <= x["Lbits"] < 45 and x["m"] <= 16])
show("40-bit m 17-27", [x for x in out if 35 <= x["Lbits"] < 45 and 17 <= x["m"] <= 27])
show("40-bit m>=28 no wall", [x for x in out if 35 <= x["Lbits"] < 45 and x["m"] >= 28 and x["peak"] < 48])
show("40-bit m>=28 wall", [x for x in out if 35 <= x["Lbits"] < 45 and x["m"] >= 28 and x["peak"] >= 48])
show("50-bit", [x for x in out if 45 <= x["Lbits"] < 55])
show("60-bit", [x for x in out if 55 <= x["Lbits"]])
show("ALL independent", out)
json.dump(out, open("bounds_independent.json", "w"))
# m distribution in 40-bit bin
print(collections.Counter(x["m"] for x in out if 35 <= x["Lbits"] < 45))
print(collections.Counter(x["m"] for x in out if 45 <= x["Lbits"] < 55))
print(collections.Counter(x["m"] for x in out if 55 <= x["Lbits"]))
