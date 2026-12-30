# SPDX-License-Identifier: Apache-2.0
"""Check dimensional obstructions to a 61-term program in each product extension."""
from rank63 import *
from collections import Counter
import itertools
def rows(cols):return [sum(((c>>j)&1)<<i for i,c in enumerate(cols)) for j in range(62)]
def indices(m):return [i for i in range(62)if m>>i&1]
def main():
    ts=terms();V=[w for a,b,w in ts];base=basis([outer(a,b) for a,b,_ in ts]);assert len(V)==len(base)==62
    cnt=Counter();miss=[];examples=[]
    for line in (src/'tmp/neighbor63.out').read_text().splitlines():
        if line.startswith("core"):
            deps=list(map(int,line.split()[1:]));assert len(deps)==5
            print("base arms",[indices(x) for x in deps])
            continue
        if not line.startswith("extension "):continue
        vs=list(map(int,line.split()[1:]))
        m=vs[::2];sel=vs[1::2]
        terms_z=[outer(x>>12,x&4095)for x in m]
        for x,w in zip(terms_z,sel):
            assert reduce(base,x^terms_z[0])==(0,w)
        k=len(m)
        freed=len(deps)+k-1
        q=rows(deps+sel[1:])
        v0=[i for i,x in enumerate(q) if x]
        r=len(basis([V[i]for i in v0]))
        if r==len(v0):cnt['simple rank']+=1;continue
        cs=[(q[i],V[i])for i in v0]+[(1<<j,0)for j in range(freed)]+[(((1<<(k-1))-1)<<len(deps),0)]
        qr=[a|(b<<freed) for a,b in cs]
        dim=len(cs)-len(basis(qr))
        if dim<=1:cnt['joint rank']+=1;continue
        active=collections.defaultdict(list)
        for a,b in cs:active[a].append(b)
        if sum(1 for _ in active)<freed+2:cnt['repeated masks']+=1;continue
        miss.append(dict(m=m,k=k,columns=sel[1:],dim=dim,size=len(v0),terms=cs))
        cnt[(k,len(v0),dim)]+=1
    print(cnt)
    (src/'tmp/grow63.json').write_text(json.dumps(miss))
if __name__=="__main__":main()
