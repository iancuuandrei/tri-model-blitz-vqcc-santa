import sys, os, collections, statistics, json
sys.path.insert(0, os.path.dirname(__file__))
from common import *
P = load_puzzles()
def cat(p):
    s, t, L = p
    n = len(t)
    if n <= 5 and max(t).bit_length() <= 12: return 'tiny'
    hi_frac = sum(1 for x in t if x >= 0.1*max(t))/n
    lb = L.bit_length()
    if max(s) > 40 and hi_frac >= 0.99:
        return 'indep_%d' % (60 if lb >= 57 else 50 if lb >= 47 else 40 if lb >= 37 else 0)
    decs = collections.Counter(len(str(x)) for x in t)
    top_dec, top_cnt = decs.most_common(1)[0]
    if top_cnt >= 12 and top_dec >= 11 and n >= 20:
        return 'mixed_%d' % (60 if lb >= 57 else 50 if lb >= 47 else 40)
    return 'dag_big' if max(t).bit_length() >= 45 else 'dag_med'
C = {i: cat(P[i]) for i in P}
json.dump(C, open(WS + r"\out\cats.json", "w"))
if __name__ == "__main__":
    S = load_sub(sys.argv[1])
    agg = collections.defaultdict(lambda: [0,0,0])
    for i in P:
        a = agg[C[i]]; a[0]+=1; a[1]+=len(P[i][1]); a[2]+=len(S[i])
    tot=[0,0,0]
    for k in sorted(agg):
        a=agg[k]; print(f"{k:10s} puz={a[0]:4d} T={a[1]:6d} ops={a[2]:7d} ops/T={a[2]/a[1]:.2f}")
        for z in range(3): tot[z]+=a[z]
    print("TOTAL", tot)
