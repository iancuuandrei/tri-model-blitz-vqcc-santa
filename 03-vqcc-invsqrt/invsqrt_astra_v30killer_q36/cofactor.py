# SPDX-License-Identifier: Apache-2.0
"""Synthesise small partial functions by recursively selecting low-rank quadratic extensions."""
from synthesis import *
from quot import carries
from functools import reduce
from operator import xor

def cut(problem):
 w,z,one=problem
 cols=mat(w,one);terms=products(w)
 sig=allxor(w)
 @lru_cache(None)
 def q(m):
    v=solve([m&u for u in cols],z&m)
    if v is not None:return [terms[i] for i in bits(v)]
 def pieces(m,d,active):
    if q(m) is not None:return [([],q(m))]
    if d==0:return
    seen={m,0}
    best=None
    for j in range(1,len(sig)):
        a=m&sig[j];b=m^a
        if a in seen:continue
        seen.update((a,b))
        if q(a)==None and q(b)==None:continue
        for inv,M in enumerate([a,b]):
            if q(m^M) is None:continue
            base=q(m^M)
            rest=pieces(M,d-1,active+[j])
            if rest is None:continue
            f=[([],base)]+[([(bits(j),inv)]+li,t) for li,t in rest]
            f[1]=(f[1][0],sorted(set(f[1][1])^set(base)))
            price=sum(len(li)+quad_cost(t) for li,t in f)
            if best is None or price<best[0]:best=price,f
    return best and best[1]
 def both(depth):
    order=list(range(1,len(sig)))
    order.sort(key=lambda i:(i.bit_count(),i))
    for j in order:
        aa=sig[j];bb=aa^one
        p=pieces(aa,depth,[j])
        if p is None:continue
        r=pieces(bb,depth,[j])
        if r is not None:return [([(bits(j),i)]+l,t) for i,a in enumerate((p,r)) for l,t in a]
 for d in [1,2]:
    r=both(d)
    if r:return r

def problem(name):
 if name=='c1':return carries()[name]
 s=patterns()
 for nm,ns,y,_,_,_ in work():
    if nm==name:return chart([s[o] for o in ns],y)

if __name__=='__main__':
 for name in ['y6','c1']:
    r=cut(problem(name))
    print(name,r,flush=True)
    (ROOT/'tmp'/(name+'_cut.json')).write_text(json.dumps(r))

