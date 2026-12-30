# SPDX-License-Identifier: Apache-2.0
"""Extend monomial stops with zero quotients. The two sides of the form
are represented by one 34-word row. No external weight is needed on wires.
"""
from fold import *
from split17 import four
from functools import cache
def permutation(s):
    # The low s coordinates of a true RHS are zero. Put the remaining
    # low coordinates on the alternating repeats of the last real remainder.
    return [(j,2*(j-s)+(j&1)) for j in range(s,2*s-1)]
@cache
def schedule():
    r=[np.ones((k+1,1),np.int32) for k in range(17,-1,-1)]
    q=[np.ones((2,1),np.int32) for _ in range(17)]
    ops,x,y,split,cut=program(r,q,8)
    wings=[(op.name,op.source,op.dest,next(16-i for i,t in enumerate(q) if op.multiplier is t)) for op in ops[cut:]]
    return x,y,wings

def ghost(r,q,W,back=False):
    s=len(r[-1])-1;n=W.shape[1];t=W.copy()
    assert len(r)+s==18 and len(q)+s==17
    # The padded monomials act only on the triangular part. The central
    # transfer zeros continue R_s,0,R_s,0,... as genuine cofactors.
    rows=r+[np.vstack((blank(i,n),r[-1][-1:])) for i in range(s-1,-1,-1)]
    qs=q+[blank(2,n) for i in range(s)]
    ops,x,y,split,cut=program(rows,qs,8)
    def swap(indices):
        for i,j in indices:t[[i,j]]=t[[j,i]]
    apply_ops(t,ops[:cut],back,back)
    swap(permutation(s))
    apply_ops(t,ops[cut:],back,back)
    t[x+y]=t[y[::-1]+x[::-1]]
    apply_ops(t,ops[cut:],not back,back)
    swap(reversed(permutation(s)))
    apply_ops(t,ops[:cut],not back,back)
    return t

def oracle(d,P,counts):
    x=ref.sqrt_table[d];a=x[::2];b=x[1::2]
    p=ref.sqrt_table[P];T=mul(p[-1],I[b[-1]]);U=p[:34:2]^mul(b[:17],T);V=p[1:34:2]
    src=np.vstack((x,p));src[36:70:2]=U;src[-1]=T
    dst=src.copy()
    ok=np.zeros(len(T),bool)
    for ix,r,q in sectors(a,b):
        if any(len(z)!=2 for z in q):continue
        s=len(r[-1])-1
        counts[s]+=len(ix);ok[ix]=True
        W=np.vstack((U[:,ix],V[:,ix]))
        z=ghost(r,q,W)
        eq(ghost(r,q,z,True),W)
        V1,U1=z[:17],z[17:]
        eq(nf.bezout_apply_words(b[:,ix],a[:,ix],U1),W[:17])
        eq(nf.bezout_apply_words(b[:,ix],a[:,ix],V1),W[17:])
        dst[36:70:2,ix]=V1;dst[37:70:2,ix]=U1
    return src[:,ok].T.astype(np.uint16),dst[:,ok].T.astype(np.uint16),ok

def fixtures(fast):
    rows,p=dw.data()
    start=0;report={};X=[];Y=[]
    for name,length in (('historical',14),('directed',664),('weighted',102400)):
        take=512 if fast and name=='weighted' else length
        stat=Counter();hh=Hs('folded','L','canonical')
        for pos in range(start,start+take,4096):
            sl=slice(pos,min(pos+4096,start+take))
            d=rows[sl,:36].T.astype(np.int32);P=p[sl].T.astype(np.int32)
            x,y,ok=oracle(d,P,stat)
            if not len(x):continue
            X.append(x);Y.append(y)
            want=rows[sl,71:].T.astype(np.int32)[:,ok]
            L=y[:,36:].T.astype(np.int32);d=d[:,ok]
            K=dw.apply(d,L)
            for h,idx in groups(first(d)):
                eq(rem(K[:,idx]^want[:,idx],d[h:,idx]),blank(35-h,len(d[0,idx])))
            for t,z in zip(hh.values(),(np.vstack((d,K)),L,np.vstack((d,want)))):t.update(canonical_bytes(z))
        start+=length;hs=hexes(hh)
        report[name]=dict(rows=take,linked=sum(stat.values()),excluded=take-sum(stat.values()),stops=dict(stat),hashes=hs,failed=0)
        print('VERIFIED',name,take,sum(stat.values()),flush=True)
    # Independent generator for every possible monomial stop, including
    # lambda arbitrary and gamma zero, on the full RHS space at that stop.
    from all_patterns import histories
    xx,yy,info=histories()
    x=xx.T.astype(np.int32);D=sq(x[:36]);p=x[36:].copy()
    p[:34:2]^=mul(x[1:34:2],x[-1])
    p[-1]=mul(x[35],x[-1])
    stat=Counter();xs,ys,ok=oracle(D,sq(p),stat)
    eq(xs,xx[ok]);assert len(xs)==54 and len(stat)==18
    X.append(xs);Y.append(ys)
    report['synthetic']=dict(used=len(xs),stops=dict(stat))
    if not fast:assert [report[k]['linked'] for k in ('weighted','directed','historical')]==[102044,54,14]
    return np.vstack(X),np.vstack(Y),report
def main():
    check7();x,y,report=fixtures('--fast' in sys.argv)
    print('SHAPES',x.shape,y.shape,'wings',len(schedule()[2]),flush=True)
    finish11('ghost',dict(cohorts=report,rows=len(x),src=sha(x),dst=sha(y),scope='Fixed schedule using alternating dummy remainders for all stops. No degree gaps above one.'),
          dict(build=False,new_score=None,net_saving=None,full_Q=None,full_T=None,
               missing=['physical controls, all longer gaps and integrated tests']))
if __name__=='__main__':main()
