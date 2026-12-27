import json, math, collections, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from common import *
H = json.load(open(WS + r"\out\hints.json"))
def divisors(n):
    ds = set()
    i = 1
    while i * i <= n:
        if n % i == 0: ds.add(i); ds.add(n // i)
        i += 1
    return ds
for pid, e in H.items():
    qs = [abs(v[2]) for v in e["assign"].values() if v[2] > 1]
    rs = [abs(v[3]) for v in e["assign"].values()]
    cnt = collections.Counter()
    for q in qs:
        if q > 10**7: continue
        for d in divisors(q):
            if d >= 3: cnt[d] += 1
    cand = [(c * math.log2(d), d) for d, c in cnt.items() if c >= 2]
    cand.sort(reverse=True)
    chosen = []
    for sc, d in cand:
        if any(d % x == 0 or x % d == 0 for x in chosen) and len(chosen) >= 2: continue
        chosen.append(d)
        if len(chosen) >= 6: break
    e["consts"] = sorted(chosen)
json.dump(H, open(WS + r"\out\hints2.json", "w"))
print("example", H.get("scored_0006", {}).get("consts"), H.get("scored_0416", {}).get("consts"))
