"""Layer anatomy of the reference programs over the whole independent family (and all puzzles by '/' share)."""
import json, math, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub()
rows = json.load(open("puzzle_table.json"))
indset = {r["id"] for r in rows if r["span"] <= 1.3 and r["maxstart"] >= 100}
def anat(pid):
    P = PZ[pid]; prog = SUB[pid]; der, order = ssa(P, prog)
    S = set(P["starts"]); T = set(P["targets"]); B = math.log2(P["limit"])
    fan = collections.Counter()
    for v, (op, a, b) in der.items():
        fan[a] += 1; fan[b] += 1
    priv = 0; psz = []
    for t in T:
        if t not in der: continue
        st = [t]; cnt = 0
        while st:
            v = st.pop(); cnt += 1
            op, a, b = der[v]
            for x in (a, b):
                if x in der and fan[x] == 1 and x not in T: st.append(x)
        priv += cnt; psz.append(cnt)
    sh = [v for v in der if v not in T and not (fan[v] == 1)]
    # layers relative to B: low < B/3 , mid B/3..2B/3 , high > 2B/3
    lay = collections.Counter()
    for v in der:
        if v in T: lay["target"] += 1; continue
        b = bits(v)
        lay["low" if b < B / 3 else "mid" if b < 2 * B / 3 else "high"] += 1
    slots = 2 * len(der); forced = sum(1 for v in der if fan[v] == 1 and v not in T)
    ops = collections.Counter(op for op, a, b in der.values())
    return dict(id=pid, n=len(prog), m=len(T), B=B, priv=priv, shared=len(der) - priv, low=lay["low"], mid=lay["mid"], high=lay["high"],
                forced=forced, div=ops["/"], mul=ops["*"], add=ops["+"], sub=ops["-"], fan2=sum(1 for v in der if fan[v] >= 2),
                tfan=sum(1 for t in T if fan[t] > 0), maxpriv=max(psz) if psz else 0)
A = [anat(pid) for pid in PZ]
json.dump(A, open("anatomy_all.json", "w"))
def show(name, g):
    n = len(g); N = sum(x["n"] for x in g); M = sum(x["m"] for x in g)
    print(f"{name:14s} n={n:4d} ops={N:6d} ops/target={N/M:5.2f} private/target={sum(x['priv'] for x in g)/M:5.2f} shared/target={sum(x['shared'] for x in g)/M:5.2f} "
          f"low={sum(x['low'] for x in g)/n:5.1f} mid={sum(x['mid'] for x in g)/n:5.1f} high(non-target)={sum(x['high'] for x in g)/n:5.1f} "
          f"forced-operand ops={100*sum(x['forced'] for x in g)/N:4.1f}% fan>=2 vals={100*sum(x['fan2'] for x in g)/N:4.1f}% "
          f"ops%: +{100*sum(x['add'] for x in g)/N:.1f} -{100*sum(x['sub'] for x in g)/N:.1f} *{100*sum(x['mul'] for x in g)/N:.1f} /{100*sum(x['div'] for x in g)/N:.2f}  targets used as operand={100*sum(x['tfan'] for x in g)/M:.1f}%")
ind = [x for x in A if x["id"] in indset]
show("ind 20b", [x for x in ind if x["B"] < 25]); show("ind 30b", [x for x in ind if 25 <= x["B"] < 35])
show("ind 40b", [x for x in ind if 35 <= x["B"] < 45]); show("ind 50b", [x for x in ind if 45 <= x["B"] < 55]); show("ind 60b", [x for x in ind if x["B"] >= 55])
show("non-indep", [x for x in A if x["id"] not in indset]); show("ALL", A)
