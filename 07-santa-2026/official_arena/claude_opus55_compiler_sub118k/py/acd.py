"""General ACD hub hints (Theorem 1A stage 1): CF clustering of target ratios -> hidden hubs."""
import sys, os, json, math
from fractions import Fraction
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
from common import *
P = load_puzzles(); C = json.load(open(WS + r"\out\cats.json"))
H2 = json.load(open(WS + r"\out\hints2.json"))
def acd(T, qmax=300):
    n = len(T); adj = defaultdict(list)
    for i in range(n):
        ti = T[i]
        if ti < 5000: continue
        for j in range(i + 1, n):
            tj = T[j]; x, y = tj, ti
            p0, q0, p1, q1 = 0, 1, 1, 0; best = None
            while y:
                a = x // y; x, y = y, x % y
                p2, q2 = a * p1 + p0, a * q1 + q0
                if q2 > qmax: break
                if p2 > 0 and q2 > 0:
                    err = abs(q2 * tj - p2 * ti); pv = (err / ti) * q2
                    if pv < 5e-4:
                        Hh = round((ti / q2 + tj / p2) / 2)
                        if Hh > 50 and max(abs(ti - q2 * Hh), abs(tj - p2 * Hh)) < max(50000, Hh * 5e-4):
                            if best is None or pv < best[0]: best = (pv, q2, p2)
                p0, q0, p1, q1 = p1, q1, p2, q2
            if best:
                adj[i].append((j, best[1], best[2], best[0])); adj[j].append((i, best[2], best[1], best[0]))
    vis = set(); hubs = []
    for i in range(n):
        if i in vis or not adj[i]: continue
        comp = {i: Fraction(1)}; q = [i]; vis.add(i)
        while q:
            u = q.pop(0)
            for v, qu, pm, _ in sorted(adj[u], key=lambda e: e[3]):
                if v not in vis: vis.add(v); comp[v] = comp[u] * Fraction(pm, qu); q.append(v)
        if len(comp) < 2: continue
        l = 1
        for fr in comp.values(): l = math.lcm(l, fr.denominator)
        sc = {k: int(fr * l) for k, fr in comp.items()}
        g = 0
        for s in sc.values(): g = math.gcd(g, s)
        sc = {k: s // g for k, s in sc.items()}
        bi = max(sc, key=lambda k: sc[k])
        Hh = round(T[bi] / sc[bi])
        # members whose residual is small relative to hub
        mem = [k for k in sc if abs(T[k] - sc[k] * Hh) < max(5000, Hh // 1000)]
        if len(mem) >= 2 and Hh >= 1000 and Hh not in T:
            hubs.append([Hh, len(mem)])
    return hubs
out = {}
for pid, (s, t, L) in P.items():
    if not (C[pid].startswith('dag') or C[pid].startswith('mixed')): 
        if pid in H2: out[pid] = H2[pid]
        continue
    e = H2.get(pid, {"U": [], "hubs": [], "assign": {}, "consts": [], "cov": 0, "n": len(t)})
    e["acd"] = sorted(acd(t), key=lambda x: -x[1])[:10]
    out[pid] = e
json.dump(out, open(WS + r"\out\hints3.json", "w"))
print(len(out), "entries;", sum(1 for e in out.values() if e.get("acd")), "with acd hubs")
print("example multiplicative-like:", [(k, out[k]["acd"][:3]) for k in list(out)[:400] if not out[k]["U"] and out[k].get("acd")][:3])
