"""Measured borrowing rate: operand slots of each target's private cone, and how many targets read each shared value directly."""
import json, math, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub(); fam = json.load(open("family.json"))
out = []
for pid, P in PZ.items():
    if fam[pid] != "independent": continue
    prog = SUB[pid]; der, order = ssa(P, prog); S = set(P["starts"]); T = set(P["targets"]); B = math.log2(P["limit"])
    fan = collections.Counter()
    for v, (op, a, b) in der.items(): fan[a] += 1; fan[b] += 1
    readers = collections.Counter(); slots = 0; slot_start = 0; nt = 0
    for t in T:
        if t not in der: continue
        nt += 1; st = [t]; lv = []
        while st:
            v = st.pop(); op, a, b = der[v]
            for x in (a, b):
                if x in der and fan[x] == 1 and x not in T: st.append(x)
                else: lv.append(x)
        slots += len(lv); slot_start += sum(1 for x in lv if x in S)
        for x in set(lv):
            if x not in S: readers[x] += 1
    R = len(readers); rd = collections.Counter(min(c, 4) for c in readers.values())
    out.append(dict(id=pid, B=B, m=nt, slots=slots, slot_start=slot_start, R=R, r1=rd[1], r2=rd[2], r3=rd[3], r4=rd[4],
                    reads=sum(readers.values())))
def show(name, g):
    M = sum(x["m"] for x in g); R = sum(x["R"] for x in g)
    print(f"{name}: slots/target={sum(x['slots'] for x in g)/M:.2f} (start leaves {sum(x['slot_start'] for x in g)/M:.2f}) distinct shared leaves read/target={sum(x['reads'] for x in g)/M:.2f} "
          f"R/target={R/M:.2f} => borrowed slots/target={(sum(x['reads'] for x in g)-R)/M:.2f}  readers per R-value={sum(x['reads'] for x in g)/R:.2f} "
          f"R read by 1/2/3/4+ targets: {100*sum(x['r1'] for x in g)/R:.0f}/{100*sum(x['r2'] for x in g)/R:.0f}/{100*sum(x['r3'] for x in g)/R:.0f}/{100*sum(x['r4'] for x in g)/R:.0f} %")
    return dict(bin=name, slots_per_target=round(sum(x['slots'] for x in g)/M, 2), shared_reads_per_target=round(sum(x['reads'] for x in g)/M, 2), R_per_target=round(R/M, 2),
                borrowed_per_target=round((sum(x['reads'] for x in g)-R)/M, 2), readers_per_R=round(sum(x['reads'] for x in g)/R, 2))
res = [show("20b", [x for x in out if x["B"] < 25]), show("30b", [x for x in out if 25 <= x["B"] < 35]), show("40b", [x for x in out if 35 <= x["B"] < 45]),
       show("50b", [x for x in out if 45 <= x["B"] < 55]), show("60b", [x for x in out if x["B"] >= 55])]
json.dump(res, open("borrow_stats.json", "w"), indent=1)
