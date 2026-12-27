import json,sys
d=json.load(open(sys.argv[1]))
def cum(h,K):
    return sum(v for l,v in h.items() if int(l)>K)
Ks=list(range(864,889))
print("global: ops>K / tof>K / runs reaching K+1")
for K in Ks:
    print(K, cum(d['hist_ops'],K), cum(d['hist_tof'],K), d['runs_at'].get(str(K+1),0))
print()
print("per stage: tof with live>K for K in", [865,870,875,877,880,883,885,887,888])
for s in d['stages']:
    if not s['hist_ops']: continue
    row=[cum(s['hist_tof'],K) for K in [865,870,875,877,880,883,885,887,888]]
    runs=[s['runs_at'].get(str(K+1),0) for K in [865,870,875,877,880,883,885,887,888]]
    print(f"{s['name'][7:]:18s} max={s['max_live']} tof={sum(s['hist_tof'].values()):6d} tof>K={row} runs>K={runs}")
