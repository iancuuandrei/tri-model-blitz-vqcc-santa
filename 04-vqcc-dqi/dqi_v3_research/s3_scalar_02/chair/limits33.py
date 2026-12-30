# SPDX-License-Identifier: Apache-2.0
"""Isolated algebraic regularity checks, real singularity and synthetic limit."""
from triple33 import *
from chart33 import flip
def order_counts(a,b):
    # Polynomial Euclid without the RHS terms. Record *first* gap of
    # length >=3 and the remaining degree. Exact pivot test, not a control.
    c=a[:-1]^mul(b[:-1],mul(a[-1],iv[b[-1]]))
    loc={}
    def step(A,C,rows):
        n=len(C)
        if not n:return
        idx=C[::-1]!=0
        assert np.all(idx.any(0))
        for gap,h in split(1+np.argmax(idx,axis=0)):
            if gap>=3:
                for i in rows[h]:loc[int(i)]=(n,gap)
            elif gap<n:
                p=C[:n-gap+1,h];r=rem(A[:,h],p)[0];step(p,r,rows[h])
    step(b,c,np.arange(b.shape[1]))
    return loc
def fails(D,N,want,solver):
    # Require the old procedure to actually fail. Distinguish an observer
    # catching an HMR violation from a final output mismatch.
    wires=[list(range(i,i+12)) for i in range(0,852,12)]
    s=g.ExactGateSim(list(model.pack(np.vstack([D,N])))+[0]*13,1,24,865)
    fast30.enter(s)
    try:solver(s,wires,False)
    except AssertionError as e:
        assert 'HMR sign mismatch' in str(e),e
        return str(e)
    try:model.equal(s,wires[:36]+model.order(wires)[36:][::-1],np.vstack([D,want]))
    except AssertionError:return 'wrong output'
    raise AssertionError('negative control not detected')
def example():
    # A,B in the translated, reversed coordinates have degrees 13,17.
    # B=X^17+1. A=X^13. Their gcd is one. N=B^2 mod D implies K=1.
    a=zeros(18,1);a[13]=1;b=zeros(18,1);b[0]=b[17]=1
    assert order_counts(a,b)=={0:(17,4)}
    A=F.lin(shift(17),a[::-1]);B=F.lin(shift(17),b[::-1])
    D=zeros(36,1);D[::2]=sq[A];D[1::2]=sq[B]
    N=zeros(35,1);N[::2]=D[1::2]
    want=solve(D,N,Counter())[0]
    assert want[0,0]==1 and not want[1:].any()
    return dict(first_gap=4,D=list(map(int,D[:,0])),N=list(map(int,N[:,0])),
                scalar_identity=True,limited_solver=fails(D,N,want,program))
def actual():
    failures=[];saved=[]
    for name,i,x in chunks(False):
        if name!='weighted':continue
        reasons,d,p,_,_=P.run_76_batch(x.T.astype(np.int32))
        assert not any(reasons)
        D,N=d.astype(F.Z),p.astype(F.Z)
        a,b=[F.lin(shift(17),rt[D[h::2]]) for h in range(2)]
        z=b[0]!=0
        loc=order_counts(flip(a,z),flip(b,z))
        for r,(k,t) in loc.items():
            failures.append(dict(index=i+r,remaining=k,gap=t))
            saved.append(np.vstack([D[:,r:r+1],N[:,r:r+1]]))
    assert len(failures)==1 and failures[0]['gap']==3
    x=saved[0];d=x[:36];p=x[36:]
    want=solve(d,p,Counter())[0]
    y=np.vstack([d,want])
    def old(s,w,rev):
        # Same chart, intentionally insufficient degree-one/two logic.
        import joint33
        assert not rev
        model.df.inlet(s,w,False)
        chart(s,w,False,False)
        model.four.initial(s,w[:36:2],w[1:36:2],False)
        steps=model.arrange(w);Y=[w[36:70:2],w[37:70:2]]
        price=Counter()
        for a,c,prior in steps:joint33.clock(s,a,c,prior,Y,False,False,price)
        joint33.center(s,steps,Y,False)
        for a,c,prior in reversed(steps):joint33.clock(s,a,c,prior,Y,True,False,price)
        model.four.initial(s,w[:36:2],w[1:36:2],True)
        chart(s,w,True,True)
        model.df.outlet(s,model.order(w),False)
    info=failures[0];info['diag2']=fails(d,p,want,old)
    info.update(source_sha=sha(x.T),target_sha=sha(y.T))
    return info
if __name__=='__main__':
    artificial=example()
    real=actual()
    print('VERIFIED',artificial['limited_solver'],real)
    write_result('limits',dict(shifted_weighted=real,synthetic_gap4=artificial),
      scope='Only the original weighted set has this measured frequency. The order-four input is algebraic, not asserted to occur in the sample distribution.')
