import sys, math, json, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub()
def classify(P):
    T = P["targets"]; L = P["limit"]; S = P["starts"]
    span = math.log10(T[-1] / T[0]) if T[0] > 0 else 99
    return dict(m=len(T), ns=len(S), maxstart=max(S), Lbits=math.log2(L), span=span, minT_over_L=T[0] / L)
rows = []
for pid, P in PZ.items():
    c = classify(P); c["id"] = pid; c["len"] = len(SUB[pid]); c["peak"] = peak_live(SUB[pid])
    rows.append(c)
# independent proxy: span <= 1.05 decades and maxstart >= 100
ind = [r for r in rows if r["span"] <= 1.3 and r["maxstart"] >= 100]
print("independent-proxy count", len(ind), "ops", sum(r["len"] for r in ind))
for lo, hi in [(15, 25), (25, 35), (35, 45), (45, 55), (55, 65)]:
    g = [r for r in ind if lo <= r["Lbits"] < hi]
    if not g: continue
    n = len(g)
    print(f"L bits {lo}-{hi}: n={n} avg m={sum(r['m'] for r in g)/n:.1f} avg len={sum(r['len'] for r in g)/n:.1f} "
          f"ops/target={sum(r['len'] for r in g)/sum(r['m'] for r in g):.2f} wall={sum(r['peak']>=48 for r in g)} avg ns={sum(r['ns'] for r in g)/n:.1f}")
json.dump(rows, open("puzzle_table.json", "w"))
