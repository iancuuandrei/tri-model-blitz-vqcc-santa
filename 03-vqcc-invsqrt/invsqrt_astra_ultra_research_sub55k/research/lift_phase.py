# SPDX-License-Identifier: Apache-2.0
"""Chronological phase cost lower bounds for the lift rollback. The model
retains a fixed set of relevant live columns at the instant after c3 HMR."""
from cube_base import variant
from words import *
from high import pack
from prefix import solve
from itertools import combinations
def lift_vars(h):
    p=np.unique(get()['P']).astype(I)
    t=p>>7;u=2*p+h[t+2048]
    k=(u>>8)-t
    z=((t^(t>>15))>>6)&31
    code=(k&3)|(z<<2)|((t&7)<<7)|(((u>>7)&1)<<10)|(((-k>>3)&1)<<11)
    idx,at,inv=np.unique(code,return_index=True,return_inverse=True)
    assert np.all(k==k[at][inv])
    q=[(idx>>j)&1 for j in range(12)]
    c0,c1,z0,z1,z2,L0,L1,t0,t1,t2,r7,h1=q
    a=h1^c0^c1^L1
    assert np.array_equal(a,(c0^c1)&L1)
    b=(c0^a)&(z2^L1^a)
    f=c0^c1^L1^((c0^c1^L0)&(z2^a^b))
    assert np.all(f==((-k[at]>>2)&1))
    w1=c0&(t0^1);d=c1^c0
    w2=w1^((w1^d)&(t1^d))
    w3=w2^((w2^f)&(t2^f))
    assert np.all(w3==(((u[at]>>8)&7)+((-k[at])&7)>>3))
    return q,idx,k[at],[b,f,w1,w2],[f,w3,w3^f]
def test(v,y,deg):
    col=[];term=[]
    b=[pack(x) for x in v];targets=[pack(x) for x in y]
    ans={}
    for d in range(deg+1):
        for ss in combinations(range(len(b)),d):
            w=(1<<len(y[0]))-1
            for j in ss:w&=b[j]
            col.append(w);term.append(ss)
        for t,z in enumerate(targets):
            if t not in ans:
                q=solve(col,z)
                if q is not None:ans[t]=(d,[r for j,r in enumerate(term) if q>>j&1])
        if len(ans)==len(y):break
    return ans
def explore(h):
    q,idx,k,hid,tar=lift_vars(h)
    result={}
    for name,Ix in [('minimal',[0,1,4,5,6,7,8,9,11]),('extra',list(range(12)))]:
        basis=[q[j] for j in Ix]
        z=test(basis,tar,6)
        print(name,len(idx),'degrees',{kk:vv[0] for kk,vv in z.items()})
        cases=[]
        for sub in [(),(0,),(2,),(0,1),(2,3),(0,2),(0,1,2),(0,2,3),(0,1,2,3)]:
            sol=test(basis+[hid[j] for j in sub],tar,2)
            cases.append([sub,sol])
            print(sub,list(sol))
        result[name]=dict(degrees=z,placed=cases,ids=Ix)
    return dict(n=len(idx),case_digest=digest(idx.tobytes()),results=result)
if __name__=='__main__':write('lift_phase',dict(old=explore(correction()),cube=explore(variant(6))))
