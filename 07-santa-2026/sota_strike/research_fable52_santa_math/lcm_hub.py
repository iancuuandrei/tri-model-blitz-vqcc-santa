"""Exact-division LCM hub economics on the reference programs (question 1c)."""
import sys, math, json, collections, itertools
from elflib import *
PZ = load_puzzles(); SUB = load_sub()
def hubs(P, kmin=3):
    T = [t for t in P["targets"]]; L = P["limit"]; best = []
    # greedy clusters: grow sets with lcm <= L
    for i, t in enumerate(T):
        cl = [t]; l = t
        for u in T:
            if u == t: continue
            l2 = l * u // math.gcd(l, u)
            if l2 <= L: cl.append(u); l = l2
        if len(cl) >= kmin: best.append((len(cl), l, tuple(sorted(cl))))
    best = sorted(set(best), reverse=True)
    return best
def analyse(pid):
    P = PZ[pid]; prog = SUB[pid]; der, order = ssa(P, prog); S = set(P["starts"]); T = set(P["targets"])
    vals = set(der) | S
    fan = collections.Counter()
    for v, (op, a, b) in der.items(): fan[a] += 1; fan[b] += 1
    def priv(t):
        st = [t]; cnt = 0
        while st:
            v = st.pop(); cnt += 1; op, a, b = der[v]
            for x in (a, b):
                if x in der and fan[x] == 1 and x not in T: st.append(x)
        return cnt
    hs = hubs(P)
    out = []
    for k, l, cl in hs[:3]:
        cof = [l // t for t in cl]
        cof_in = sum(1 for q in cof if q in vals or q == 1)
        # cost of the hub route: hub (>=1 op, optimistic) + per target 1 division + cofactor (0 if present else >=1)
        hub_cost_opt = 1 + sum(1 + (0 if (q in vals) else 1) for q in cof if q != 1)
        cur = sum(priv(t) for t in cl if t in der)
        out.append(dict(k=k, hub_bits=round(math.log2(l), 1), hub_in_ref=l in vals, cofactors_in_ref=cof_in, cofactors=cof[:6],
                        current_private_ops=cur, hub_route_ops_optimistic=hub_cost_opt))
    return dict(id=pid, len=len(prog), div_ops=sum(1 for v in der.values() if v[0] == "/"), hubs=out)
if __name__ == "__main__":
    ids = sys.argv[1:] or ["scored_0532", "scored_0951", "scored_0913", "scored_0831", "scored_0522", "scored_0500", "scored_0472"]
    R = [analyse(p) for p in ids]
    for r in R: print(json.dumps(r))
    json.dump(R, open("lcm_hub.json", "w"), indent=1)
