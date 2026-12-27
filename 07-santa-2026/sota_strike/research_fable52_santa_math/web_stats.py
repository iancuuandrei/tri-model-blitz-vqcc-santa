"""Top/web decomposition of the reference: R = shared values read directly by target private cones, aux = other shared values.
   Also: infrastructure prefix (ops before the first target) and op mix of the shared layer."""
import json, math, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub()
rows = json.load(open("puzzle_table.json"))
indset = {r["id"] for r in rows if r["span"] <= 1.3 and r["maxstart"] >= 100}
out = []
for pid in indset:
    P = PZ[pid]; prog = SUB[pid]; der, order = ssa(P, prog); S = set(P["starts"]); T = set(P["targets"]); B = math.log2(P["limit"])
    fan = collections.Counter()
    for v, (op, a, b) in der.items(): fan[a] += 1; fan[b] += 1
    privset = set(); leaves = set()
    for t in T:
        if t not in der: continue
        st = [t]
        while st:
            v = st.pop(); privset.add(v); op, a, b = der[v]
            for x in (a, b):
                if x in der and fan[x] == 1 and x not in T: st.append(x)
                elif x not in S: leaves.add(x)
    shared = [v for v in der if v not in privset]
    R = [v for v in shared if v in leaves]
    first_t = next(i for i, v in enumerate(order) if v in T)
    sh_ops = collections.Counter(der[v][0] for v in shared)
    out.append(dict(id=pid, B=B, m=len(T), n=len(prog), priv=len(privset), shared=len(shared), R=len(R), aux=len(shared) - len(R), prefix=first_t,
                    Rbits=sum(bits(v) for v in R) / max(1, len(R)), sh_mul=sh_ops["*"], sh_addsub=sh_ops["+"] + sh_ops["-"]))
def show(name, g):
    n = len(g); M = sum(x["m"] for x in g)
    print(f"{name:8s} n={n:3d} ops/target={sum(x['n'] for x in g)/M:5.2f} private={sum(x['priv'] for x in g)/M:5.2f} R(direct shared leaves)={sum(x['R'] for x in g)/M:5.2f} aux={sum(x['aux'] for x in g)/M:5.2f} "
          f"| per puzzle: R={sum(x['R'] for x in g)/n:5.1f} aux={sum(x['aux'] for x in g)/n:5.1f} prefix(ops before 1st target)={sum(x['prefix'] for x in g)/n:5.1f} "
          f"avg bits(R)/B={sum(x['Rbits']/x['B'] for x in g)/n:.2f} shared-layer mul share={sum(x['sh_mul'] for x in g)/max(1,sum(x['sh_mul']+x['sh_addsub'] for x in g)):.2f}")
show("20b", [x for x in out if x["B"] < 25]); show("30b", [x for x in out if 25 <= x["B"] < 35]); show("40b", [x for x in out if 35 <= x["B"] < 45])
show("50b", [x for x in out if 45 <= x["B"] < 55]); show("60b", [x for x in out if x["B"] >= 55])
json.dump(out, open("web_stats.json", "w"))
