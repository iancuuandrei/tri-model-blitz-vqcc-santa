# SPDX-License-Identifier: Apache-2.0
"""Re-solve the endpoint search for the subset of steps used after the prefix."""
import json
from pathlib import Path
from functools import cache
import numpy as np

def census():
    from aligned_wronskian import F,M,kap,cj,tr
    logs=np.array(M.LOG)
    exp=np.array([M.EXP[i%4095] for i in range(8191)])
    def mul(a,b):return np.where((a!=0)&(b!=0),exp[logs[a]+logs[b]],0)
    def inv(a):return np.where(a!=0,exp[4095-logs[a]],0)
    trace=np.array([tr(i) for i in range(4096)])
    units=[F.kmul((i,1),F.kinv(cj((i,1)))) for i in range(4096)]+[(1,0)]
    assert len(set(units))==4097
    u,w=(np.array(t) for t in zip(*units))
    u^=1
    profiles={}
    for a in range(6,17):
        ok=np.ones(len(u),dtype=bool)
        counts=[]
        # Old nodes 0 and 1 use only the separately hoisted ordinary queries.
        for beta in [0,*[M.inv(F.sqrt(kap(j)^kap(a))) for j in range(2,a)]]:
            t=u^beta
            n=mul(t,t)^mul(t,w)^mul(2048,mul(w,w))
            x=n^w
            y=mul(2048,n)^t^mul(2049,w)
            ok&=(n!=0)&(trace[mul(mul(x,y),mul(inv(n),inv(n)))]==0)
            counts.append(int(ok.sum()))
        sol=np.flatnonzero(ok)
        profiles[a]=dict(counts=counts,sites=list(range(2,a)),c=units[int(sol[0])] if len(sol) else None)
    return profiles

def install(out):
    import aligned_native as al, rank_one_endpoint as end
    from aligned_wronskian import F,M,kap,geometry
    profiles=census()
    data=end.data()
    for a,p in profiles.items():
        p['parent']=bool(data[a]['fully_split'])
        if p['parent'] or p['c'] is None:continue
        x,y=p['c']
        data[a]=dict(c=(x,y),t=(x^1,y),fully_split=p['counts'][-1])
        new=end.chart(a)
        assert not al.native_terms.cache_info().currsize
        assert not end.endpoint_terms.cache_info().currsize
        for j in [0,*range(3,a+1)]: geometry(new['t'][j])
        p['enabled']=True
    (out/'chart_choices.json').write_text(json.dumps(profiles,indent=2))
    print('new rank-one endpoints',[a for a,p in profiles.items() if p.get('enabled')],flush=True)

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(Path('fusion/fixed_input/runs/20261119T020200Z-return-payments').resolve()))
    print(json.dumps(census(),indent=1))

