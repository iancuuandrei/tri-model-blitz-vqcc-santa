"""Derived tables for the dossier: structural (2-op-top) first-moment bound, rho targets, priority list, leaf-entropy bound."""
import json, math, csv
from elflib import *
PZ = load_puzzles(); SUB = load_sub(); fam = json.load(open("family.json"))
B = json.load(open("bounds_independent.json"))
K = 48
def lb_class(H, m, s):
    """every target pays a 2-op top (mul with 2 free operands + add with 1 free operand and a sign);
       the remaining entropy must be carried by fully free shared ops (2 operands out of <=K live)."""
    btop = math.log2(1.5 * K * K) + math.log2(2 * K)
    need = H - m * btop; tot = 0.0; n = 0
    while tot < need:
        n += 1; c = min(s + n - 1, K); tot += math.log2(1.5 * c * c)
    return 2 * m + n
rows = []
for x in B:
    P = PZ[x["id"]]
    x["lb_class"] = lb_class(x["Ht"], x["m"], len(P["starts"]))
    x["rho"] = x["len"] / x["lb_cap"]
    rows.append(x)
def agg(name, g):
    n = len(g); L = sum(x["len"] for x in g); LB = sum(x["lb_cap"] for x in g); LC = sum(x["lb_class"] for x in g)
    r = dict(bin=name, n=n, ops=L, avg_len=round(L / n, 1), LB48=round(LB / n, 1), LBclass=round(LC / n, 1), rho=round(L / LB, 3), rho_class=round(LC / LB, 3),
             len_at_rho150=round(1.50 * LB / n, 1), save_at_150=round(L - 1.50 * LB), len_at_rho145=round(1.45 * LB / n, 1), save_at_145=round(L - 1.45 * LB),
             tight_bpo=round(sum(x["Ht"] for x in g) / L, 2), tight_bpo_at_145=round(sum(x["Ht"] for x in g) / (1.45 * LB), 2),
             raw_bpo=round(sum(x["Hr"] for x in g) / L, 2), raw_bpo_at_145=round(sum(x["Hr"] for x in g) / (1.45 * LB), 2))
    print(r); return r
T = [agg("20b", [x for x in rows if x["Lbits"] < 25]), agg("30b", [x for x in rows if 25 <= x["Lbits"] < 35]),
     agg("40b m<=16", [x for x in rows if 35 <= x["Lbits"] < 45 and x["m"] <= 16]),
     agg("40b m>=28", [x for x in rows if 35 <= x["Lbits"] < 45 and x["m"] >= 28]),
     agg("50b", [x for x in rows if 45 <= x["Lbits"] < 55]), agg("60b", [x for x in rows if x["Lbits"] >= 55]), agg("ALL", rows)]
json.dump(T, open("theory_tables.json", "w"), indent=1)
# priority list
rows.sort(key=lambda x: -(x["len"] - 1.50 * x["lb_cap"]))
with open("priority_independent.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "m", "Lbits", "len_ref", "peak", "LB48", "rho", "expected_saving_at_rho_1.50", "expected_saving_at_rho_1.45"])
    for x in rows: w.writerow([x["id"], x["m"], round(x["Lbits"], 1), x["len"], x["peak"], x["lb_cap"], round(x["rho"], 3), round(x["len"] - 1.5 * x["lb_cap"], 1), round(x["len"] - 1.45 * x["lb_cap"], 1)])
print("top priority:", [(x["id"], x["len"], round(x["rho"], 3)) for x in rows[:12]])
print("rho distribution (large puzzles): min %.3f p10 %.3f med %.3f p90 %.3f max %.3f" % tuple(sorted(x["rho"] for x in rows if x["len"] >= 120)[int(q * (len([x for x in rows if x['len'] >= 120]) - 1))] for q in (0, .1, .5, .9, 1)))
# leaf-entropy bound for private trees over K leaves
def catalan(d): return math.comb(2 * d, d) // (d + 1)
print("leaf-entropy bound, K=48:")
for d in range(1, 10):
    bitsb = (d + 1) * math.log2(K) + d * math.log2(3) + math.log2(catalan(d)) - d
    print(f"  d={d}: <= {bitsb:.1f} bits  ({bitsb/d:.2f} bits/op)")
# mixed family wall/ops
mx = [p for p in PZ if fam[p] == "mixed"]
print("mixed: n", len(mx), "ops", sum(len(SUB[p]) for p in mx), "wall", sum(1 for p in mx if peak_live(SUB[p]) >= 48), "ops at wall puzzles", sum(len(SUB[p]) for p in mx if peak_live(SUB[p]) >= 48))
for f_ in ("shared", "multiplicative", "tiny", "independent"):
    g = [p for p in PZ if fam[p] == f_]; print(f_, len(g), sum(len(SUB[p]) for p in g))
