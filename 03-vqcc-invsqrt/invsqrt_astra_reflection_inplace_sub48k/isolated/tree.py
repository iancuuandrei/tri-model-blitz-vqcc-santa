# SPDX-License-Identifier: Apache-2.0
"""Decision tree with affine leaves, only for the necessary rows."""
from synth import cases,solve,makebasis
from functools import lru_cache
import itertools,json
from pathlib import Path
def make(kind,i,p,w):
    rows,names=cases(kind,i,p,w)
    if len(dict(rows))!=len(rows):return
    keys=[x for x,v in rows]; n=len(names)
    V=[(1<<len(rows))-1]+[sum((v>>j&1)<<i for i,v in enumerate(keys)) for j in range(n)]
    y=sum(t<<i for i,(v,t) in enumerate(rows))
    @lru_cache(None)
    def rec(m,level):
        lin=solve(makebasis((v&m,1<<i) for i,v in enumerate(V)),y&m)
        if lin!=None:return 0 if lin<2 else 1,0,lin
        best=None
        for j in range(1,len(V)):
            b=m&V[j]
            if not b or b==m:continue
            u,s,n0=rec(m^b,level+1)
            v,t,n1=rec(b,level+1)
            co=u+v+int(level!=0)
            dep=1+max(s,t)
            if not best or (co,dep)<best[:2]:best=(co,dep,(j,n0,n1))
        return best
    price,depth,tree=rec(V[0],0)
    return dict(inputs=names,tree=tree,price=price,depth=depth,rows=len(rows))
if __name__=='__main__':
    data=json.loads(Path('net2.json').read_text())
    for k,i,p,w in [('y',2,6,4),('y',3,7,5),('y',4,8,6),('r',3,6,6),('r',4,7,7),('s',3,6,6)]:
        a=make(k,i,p,w)
        if a is None:continue
        print(k,i,a['price'],a['depth'],a['rows'],flush=True)
        data[k+str(i)]=a
        Path('net3.json').write_text(json.dumps(data,indent=2))
