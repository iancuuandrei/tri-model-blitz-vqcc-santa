# SPDX-License-Identifier: Apache-2.0
"""Certify a common legal optimal split order at five-slot boundaries."""
import json,sys,ctypes as ct,math
from pathlib import Path
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(1048576),ct.c_size_t(16000000),ct.c_ulong(4))
W=Path(__file__).resolve().parent
T=W/'waterfilling_trees'
def prefix(r):
    E=r['joint']['E']
    last={0:-1}
    children=[[] for _ in E]
    for j,(p,c) in enumerate(r['original']):
        if j:children[last[p]].append(j)
        last[p]=last[c]=j
    def best(i):
        d={1:(E[i],1<<i)}
        for j in children[i]:
            branch=best(j)
            nd={}
            for n,(x,a) in d.items():
                for m,(y,b) in branch.items():
                    nd[n+m]=max(nd.get(n+m,(-1,0)),(x+y,a|b))
            d=nd
        d[0]=(0.,0)
        return d
    dp=best(0)
    picks=[dp[5*i][1] for i in range(16)]
    weights=[dp[5*i][0] for i in range(16)]
    nested=all((a&b)==a for a,b in zip(picks,picks[1:]))
    old=r['order']
    gain={}
    if nested:
        order=[]
        for a,b in zip(picks,picks[1:]):
            order.extend(i for i in old if (b^a)>>i&1)
        assert sorted(order)==list(range(75))
        live={0}
        for j in order:
            p,c=r['original'][j]
            assert p in live and c not in live
            live.add(c)
        assert all(abs(weights[i]-sum(E[j] for j in order[:5*i]))<1e-8 for i in range(16))
    else:order=old
    # Maximum-energy ideal of each size is a bound for any linear extension.
    # DP with differences of these bounds equals the optimum if nested.
    d={(0,0):(0.,'')}
    for x,y in zip(weights,weights[1:]):
        nd={}
        for (prev,n),(value,width) in d.items():
            for i in range(1,(prev or 6)+1):
                key=i,n+5*max(i,prev)
                cand=value+(y-x)*4**(6-i)
                if key not in nd or cand<nd[key][0]:nd[key]=cand,width+str(i+1)
        d=nd
    for m in r['batch']:
        bound,b=min(v for (last,n),v in d.items() if n<=int(m))
        var=bound*(math.pi/64)**2/12
        val=sum(E[order[j]]*4**(7-int(b[j//5])) for j in range(75))*(math.pi/64)**2/12
        gain[m]=dict(variance=val,lower_bound=var,widths=b,certified=abs(val-var)<1.e-10,previous=r['batch'][m]['var'])
    return dict(order=order,edges=[r['original'][i] for i in order],nested=nested,prefix_max=weights,optimal=gain)
out={}
for k in ('11','15','22','24','26'):
    out[k]={}
    for name,r in json.loads((T/f'{k}.json').read_text()).items():
        a=prefix(r)
        out[k][name]=a
        print(k,name,a['nested'],sum(g['certified'] for g in a['optimal'].values()),a['optimal']['200']['widths'],round(max(g['previous']/g['variance'] for g in a['optimal'].values()),6))
v=(ct.c_size_t*11)()
assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),v,ct.sizeof(v))
print(v[1])
(T/'prefix.json').write_text(json.dumps(out,indent=2))
(W/'targets.json').write_text(json.dumps({'water200':out['22']['T212']['optimal']['200']['widths']}))

