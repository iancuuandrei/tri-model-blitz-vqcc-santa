"""Which operand roles do shared leaves play in target cones (factor of a product vs additive term), by number of reading targets."""
import json, math, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub(); fam = json.load(open("family.json"))
tot = collections.Counter(); byread = collections.defaultdict(collections.Counter); pairs = collections.Counter(); bitrel = collections.defaultdict(list)
for pid, P in PZ.items():
    if fam[pid] != "independent" or math.log2(P["limit"]) < 35: continue
    prog = SUB[pid]; der, order = ssa(P, prog); S = set(P["starts"]); T = set(P["targets"]); B = math.log2(P["limit"])
    fan = collections.Counter()
    for v, (op, a, b) in der.items(): fan[a] += 1; fan[b] += 1
    roles = collections.defaultdict(list)     # shared leaf -> list of (target, role)
    for t in T:
        if t not in der: continue
        st = [t]
        while st:
            v = st.pop(); op, a, b = der[v]
            for x in (a, b):
                if x in der and fan[x] == 1 and x not in T: st.append(x)
                elif x not in S:
                    role = "factor" if op in "*/" else "addend"
                    roles[x].append((t, role))
    for x, lst in roles.items():
        nt = len({t for t, r in lst})
        for t, r in lst:
            tot[r] += 1; byread[min(nt, 3)][r] += 1
        bitrel[min(nt, 3)].append(bits(x) / B)
        if nt == 2:
            rs = sorted({(t, r) for t, r in lst}, key=lambda z: z[0]); rr = tuple(sorted(r for t, r in rs))
            pairs[rr] += 1
print("all shared-leaf reads by role:", dict(tot))
for k in sorted(byread): print(f"  leaves read by {k}{'+' if k == 3 else ''} target(s): roles {dict(byread[k])}  mean bits/B {sum(bitrel[k])/len(bitrel[k]):.2f}  n={len(bitrel[k])}")
print("role pairs for leaves read by exactly two targets:", dict(pairs))
json.dump(dict(reads_by_role=dict(tot), by_readers={str(k): dict(v) for k, v in byread.items()}, two_reader_role_pairs={"+".join(k): v for k, v in pairs.items()},
               mean_bits_over_B={str(k): round(sum(v) / len(v), 3) for k, v in bitrel.items()}), open("role_stats.json", "w"), indent=1)
