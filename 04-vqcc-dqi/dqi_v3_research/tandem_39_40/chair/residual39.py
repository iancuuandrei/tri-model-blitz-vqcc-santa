# SPDX-License-Identifier: Apache-2.0
from paired39 import *
def verify(i,doc):
    a,b,c=tensor(i);n=el(a)[0]
    fixed=doc['forced'];D=doc['tail']
    residual=[];h=0
    for perm,out,dim in doc['survive']:
        assert dim==16+len(fixed)
        rows=[reduce(xor,(product(u,v,n) for u,v,w in list(zip(a,b,c))+list(zip(fixed,perm,out)) if w>>j&1),0)for j in range(el(c)[0])]
        raw=[reduce(xor,(product(u,v,n) for u,v,w in zip(a,b,c) if w>>j&1 and u not in fixed),0)for j in range(el(c)[0])]
        h+=int(rows==raw)
        rr=el_basis(rows)
        rank=Counter(el([(v>>(j*n))&((1<<n)-1)for j in range(n)])[0]for v in span(rr)[1:])
        residual.append((len(rr),tuple(rank.items())))
    print(i,h,Counter(residual),flush=True)
    return dict(equal=h,histogram=Counter(str(x) for x in residual))
if __name__=='__main__':
    save(res/'resid39.json',{k:verify(int(k),doc)for k,doc in json.loads((res/'paired39.json').read_bytes()).items()})
