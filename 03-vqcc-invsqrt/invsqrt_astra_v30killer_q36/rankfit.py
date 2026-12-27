# SPDX-License-Identifier: Apache-2.0
"""Search quadratic interpolation column orders and select by binary rank."""
from core import *
from rare import synth,cols
from logic import factors
from prefix import compact,solve
from itertools import combinations
import json

def pick(inputs,goal,perm):
    p=[inputs[j] for j in perm]
    xx,y,one=compact(p,goal)
    keys=[()]+[(i,) for i in perm]+list(combinations(perm,2))
    ans=solve([one]+xx+[v&w for v,w in combinations(xx,2)],y)
    if ans is None:return None
    return [[],[sorted(t) for i,t in enumerate(keys) if ans>>i&1]]

def search(name,inputs,goal,count):
    rng=np.random.default_rng(16)
    best=(99,9999)
    for i in range(-1,count):
        perm=list(range(len(inputs))) if i<0 else rng.permutation(len(inputs)).tolist()
        u=pick(inputs,goal,perm)
        if u is None:continue
        L,P=factors(u[1])
        price=len(P),len(L)+sum(len(a)+len(b) for a,b in P)
        if price<best:
            if price[0]<best[0]:print(name,i,price,flush=True)
            best=price;out=perm
            if price[0]<=8: break
    return out

def run(count):
    from oracle import words
    k,q,p,u,y,r=words(np.arange(1,256,dtype=np.int64),'root')
    pre=cols(p,19)+cols(q-128,7)
    post=cols(y,25)+cols(q-128,3)+cols(r,2)
    result=[]
    for nm,xx,z in [('i',pre,(k>=8)&(k!=9)),('j',pre,(k>=8)&(k!=10)),('h',post,k>=8)]:
        result.append(search(nm,xx,z.astype(int),count))
    (ROOT/'tmp/orders.json').write_text(json.dumps(result)+'\n')
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 1200)
