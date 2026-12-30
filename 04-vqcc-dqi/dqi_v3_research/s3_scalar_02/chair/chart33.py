# SPDX-License-Identifier: Apache-2.0
"""Congruence preconditioner on the two short systems, not on the input moments.
Choose t=2 (the field generator), independently of any circuit input.
"""
from port33 import *
from collections import Counter
import math
T=2
@cache
def shift(n):
    w=[1]
    for _ in range(n):w.append(int(mul(w[-1],T)))
    M=np.array([[w[j-i] if i<=j and i&~j==0 else 0 for j in range(n+1)] for i in range(n+1)],dtype=F.Z)
    eq(F.lin(M,M),np.eye(n+1,dtype=F.Z))
    return M
def flip(a,b):
    return np.where(b,a[::-1],a)
def transaction(D,N,ref,ct):
    A,B,C,t,J=prepare(D,N)
    S=shift(17);P=shift(16)
    a=F.lin(S,A);b=F.lin(S,B)
    z=b[0]!=0
    a,b=flip(a,z),flip(b,z)
    assert b[-1].all() and np.array_equal(b[0]!=0,z)
    c=a[:-1]^mul(b[:-1],mul(a[-1],iv[b[-1]]))
    U=np.stack([flip(F.lin(P,row),z) for row in J])
    Y=kernel(b,c,U,ct)
    actual=np.stack([F.lin(P.T,flip(y,z)) for y in Y])
    eq(actual,ref)
    restored=kernel(b,c,np.stack([flip(F.lin(P.T,y),z) for y in ref]),Counter(),True)
    eq(F.lin(S,flip(a,z)),A);eq(F.lin(S,flip(b,z)),B)
    eq(np.stack([F.lin(P,flip(row,z)) for row in restored]),J)
    return z
def main():
    fast='--fast' in sys.argv
    res={}
    for name,i,x in chunks(fast):
        q=res.setdefault(name,dict(loaded=0,passed=0,fixed_chart=0,before=Counter(),after=Counter()))
        p,d,u,_,_=P.run_76_batch(x.T.astype(np.int32))
        rows=[i for i,j in enumerate(p) if not j]
        d=d[:,rows].astype(F.Z);u=u[:,rows].astype(F.Z)
        q['loaded']+=len(p);q['passed']+=len(rows)
        if not rows:continue
        K,ref,t=solve(d,u,q['before'])
        z=transaction(d,u,ref,q['after'])
        q['fixed_chart']+=int((~z).sum())
        if i%20480==0:print('VERIFIED',name,i,q['fixed_chart'],max(v for n,v in q['after']),flush=True)
    for name,q in res.items():
        for key in ['before','after']:
            ct=q[key]
            q[key]={k:sum(v for (n,h),v in ct.items() if h==k) for k in sorted(set(h for n,h in ct))}
            assert sum(k*r for k,r in q[key].items())==17*q['passed']
    print('VERIFIED shifted',res,flush=True)
    write_result('chart',dict(shift=T,groups=res,failed_words=0,failed_return=0),
      scope='Word inversion of the two systems after public translation and reversible pivot test. Not a general bound on degree drops.')
if __name__=='__main__':main()
