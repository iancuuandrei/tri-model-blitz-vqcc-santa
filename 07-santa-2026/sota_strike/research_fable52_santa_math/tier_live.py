"""Empirical register allocation by tier in the reference: time-average of live low/mid/high values."""
import json, math, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub(); fam = json.load(open("family.json"))
def live_profile(P, prog):
    K = P["registers"]; R = list(P["starts"]) + [None] * (K - len(P["starts"])); B = math.log2(P["limit"])
    n = len(prog)
    # last read position of each register write
    nxt_read = [None] * n   # for the value written at step i: index of last read before overwrite
    vals = []
    lastw = {i: -1 for i in range(K)}   # -1 = start
    reads = collections.defaultdict(int)  # writer index -> last read step
    for t, (op, i, j, d) in enumerate(prog):
        for r in (i, j): reads[(r, lastw[r])] = t
        lastw[d] = t
    lastw = {i: -1 for i in range(K)}
    comp = []
    for t, (op, i, j, d) in enumerate(prog):
        a, b = R[i], R[j]
        c = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        R[d] = c; lastw[d] = t
        lo = mi = hi = 0
        for r in range(K):
            if R[r] is None: continue
            if reads.get((r, lastw[r]), -1) > t:
                bb = bits(R[r])
                if bb < B / 3: lo += 1
                elif bb < 2 * B / 3: mi += 1
                else: hi += 1
        comp.append((lo, mi, hi))
    return comp
out = {}
for name, ids in [("ind40", [p for p in PZ if fam[p] == "independent" and 35 <= math.log2(PZ[p]["limit"]) < 45 and len(PZ[p]["targets"]) >= 28]),
                  ("ind50", [p for p in PZ if fam[p] == "independent" and 45 <= math.log2(PZ[p]["limit"]) < 55]),
                  ("ind60", [p for p in PZ if fam[p] == "independent" and 55 <= math.log2(PZ[p]["limit"])])]:
    tot = [0, 0, 0]; cnt = 0; full = [0, 0, 0]; fc = 0
    for p in ids:
        comp = live_profile(PZ[p], SUB[p])
        for lo, mi, hi in comp:
            tot[0] += lo; tot[1] += mi; tot[2] += hi; cnt += 1
            if lo + mi + hi >= 44: full[0] += lo; full[1] += mi; full[2] += hi; fc += 1
    out[name] = dict(n=len(ids), avg_live=[round(x / cnt, 1) for x in tot], avg_live_when_ge44=[round(x / max(1, fc), 1) for x in full], frac_steps_ge44=round(fc / cnt, 3))
    print(name, out[name])
json.dump(out, open("tier_live.json", "w"), indent=1)
