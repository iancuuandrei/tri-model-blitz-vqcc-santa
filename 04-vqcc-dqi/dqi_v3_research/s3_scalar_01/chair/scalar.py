# SPDX-License-Identifier: Apache-2.0
"""An in-place scalar half-degree solver with a real 24-wire scratch limit.
Euclidean steps of size 1 or 2. At a double gap, the last coordinate of
the rotated divisor is zero. Exchange it with the inactive scalar during
a scale. This preserves the gap in the zero of the unused scalar.
"""
from engine_s17 import *
from pivot import add,inv_into,payprod,xorprod,zero
from pivot_scale import norm_on,norm_off,conjugate
from pair import cadd,cswap
from unit import mask
from astra_pivot import check as pa
sys.path.insert(0,str(old(30)/'chair'))
import fast30
g=model.g
def make18(s,x):
    n=norm_on(s,x,12)
    z=norm_on(s,n,6)
    r,drop=inv_into(s,z)
    w=conjugate(s,n,r)
    drop();norm_off(s,n,z);norm_off(s,x,n)
    v=conjugate(s,x,w);norm_off(s,v,w)
    return v
def scale_hold(s,mult,x):
    y=s.alloc(12);xorprod(s,mult,x,y);s.swap(y,x)
    return (s.hmr(y),x)
def erase(s,div,book):
    for m,x in book:
        payprod(s,div,x,m);s.settle(m)
def mark(s,row):
    q=s.alloc(1);zero(s,row,q);return q
def drop(s,row,q):
    zero(s,row,q);s.release(q)
def clock(s,a,c,prior,Y,up,rev,price,join=None):
    k=len(c)
    def watch(key,t):
        price[key]+=s.t_count()-t
        return s.t_count()
    def second():
        # No monomial stops on a squarefree #76 pair. After a jump the
        # outgoing leading coefficient is zero only at its second step.
        if prior is not None:
            ctrl=mark(s,prior[0] if up else a[0])
            cswap(s,ctrl,a[0],prior[0])
            drop(s,a[0] if up else prior[0],ctrl)
    def switch(j):
        if j is not None:
            for a0,b0 in zip(c[:-1],a[2:],strict=True):cswap(s,j,a0,b0)
    def tail():model.four.add_product(s,a[:2][::-1],c[1:][::-1],a[2:][::-1])
    def rows():
        if join is not None:return join(s,a,c,Y,up!=rev)
        for v in Y:
            for x,y in zip(c[1:][::-1],v[:k-1],strict=True):
                if up!=rev:xorprod(s,x,y,v[k-1])
                else:xorprod(s,x,v[k-1],y)
    old=s.t_count()
    if up:second()
    j=mark(s,c[0]) if k>1 else None
    if j is not None:model.rotate_one(s,j,c,False)
    if up:switch(j)
    old=watch('control',old)
    if up:tail();old=watch('den_products',old)
    if up:rows();old=watch('row_products',old)
    u=make18(s,c[0]);old=watch('inverse',old)
    def group(xs,divide,cross_inside=False):
        nonlocal j
        if not xs:return
        m,p=(u,c[0]) if divide else (c[0],u)
        t=s.t_count()
        if j is not None:
            cswap(s,j,p,c[-1]);drop(s,p,j)
        t=watch('flag_transfer',t)
        debts=[]
        for i,x in enumerate(xs):
            # For a divisor of length two, c[1] temporarily contains
            # the parked divisor on the exceptional branch.
            if i==1 and cross_inside:xorprod(s,a[0],c[1],a[1])
            debts.append(scale_hold(s,m,x))
        t=watch('scale',t)
        if j is not None:
            j=mark(s,p);cswap(s,j,p,c[-1])
        erase(s,p,debts)
        if cross_inside and k==2:cadd(s,j,a[0],a[1])
        watch('flag_transfer',t)
    heads=[v[k-1] for v in Y]
    if not up:
        group(a[:2]+([] if rev else heads),True,k>1)
        if rev:group(heads,False)
    else:
        group([a[1]]+(heads if rev else []),False)
        if k>1:
            t=s.t_count();xorprod(s,a[0],c[1],a[1]);watch('scale',t)
        group([a[0]],False)
        if not rev:group(heads,True)
    t=s.t_count();pa.unrcpt(s,c[0],u,False);t=watch('inverse',t)
    if not up:rows();t=watch('row_products',t)
    if not up:tail();t=watch('den_products',t)
    if not up:switch(j)
    if j is not None:
        model.rotate_one(s,j,c,True);drop(s,c[0],j)
    if not up:second()
    watch('control',t)
    assert s.live==865
def center(s,steps,Y,rev):
    for i in (reversed(range(17)) if rev else range(17)):
        a,c,prior=steps[i];q=a[0];k=len(c)
        def adjacent():
            if prior is None:return
            j=mark(s,prior[0])
            h,remove=mask(s,j,prior[1])
            for r in Y:xorprod(s,h,r[k],r[k-1])
            remove();drop(s,prior[0],j)
        def exchange():
            if prior is None:return
            j=mark(s,prior[0])
            for r in Y:cswap(s,j,r[k-1],r[k])
            drop(s,prior[0],j)
        if rev:exchange()
        else:adjacent()
        def choose():
            if i==16:return None
            b=mark(s,q);cadd(s,b,steps[i+1][0][0],q);return b
        def close(b):
            if b is not None:
                cadd(s,b,steps[i+1][0][0],q);drop(s,q,b)
        b=choose()
        if rev:debt=[scale_hold(s,q,r[k-1]) for r in Y]
        v=make18(s,q)
        if rev:erase(s,v,debt)
        else:
            close(b)
            debt=[scale_hold(s,v,r[k-1]) for r in Y]
            b=choose();erase(s,q,debt)
        pa.unrcpt(s,q,v,False);close(b)
        if rev:
            if prior is not None:
                j=mark(s,prior[0]);h,remove=mask(s,j,prior[1])
                for r in Y:xorprod(s,h,r[k],r[k-1])
                remove();drop(s,prior[0],j)
        else:exchange()
def program(s,w,rev,join=None):
    steps=model.arrange(w);Y=[w[36:70:2],w[37:70:2]]
    price=Counter();t=s.t_count()
    def pay(key,f,*args):
        start=s.t_count();f(s,*args);price[key]+=s.t_count()-start
    if rev:pay('triangle',model.df.outlet,model.order(w),True)
    else:pay('inlet',model.df.inlet,w,False)
    pay('inlet',model.four.initial,w[:36:2],w[1:36:2],False)
    for a,c,pr in steps:clock(s,a,c,pr,Y,False,rev,price,join)
    pay('center',center,steps,Y,rev)
    for a,c,pr in reversed(steps):clock(s,a,c,pr,Y,True,rev,price,join)
    pay('inlet',model.four.initial,w[:36:2],w[1:36:2],True)
    if rev:pay('inlet',model.df.inlet,w,True)
    else:pay('triangle',model.df.outlet,model.order(w),False)
    assert s.t_count()-t==sum(price.values()),(s.t_count()-t,price)
    return dict(price)
def run(src,want,solver=program):
    n=len(src);w=[list(range(i,i+12)) for i in range(0,852,12)]
    bits=model.pack(src.T)
    ext=[bits[(13*j+7)%852]^bits[731-j] for j in range(13)]
    s=g.ExactGateSim(list(bits)+ext,n,24,865)
    fast30.enter(s)
    before=s.v.copy()
    f=solver(s,w,False)
    s.check_clean()
    model.equal(s,w[:36]+model.order(w)[36:][::-1],want.T)
    assert s.v[852:865]==ext and not s.hmr_targets
    ops=s.ops.copy();mid=s.next_mid;left=s.t_count()
    phase=model.ag.phase_probe(s,852);after=s.ops.copy()
    b=solver(s,w,True)
    fast30.leave(s)
    if s.v!=before:
        print('diff',[(i,(a^b).bit_count(),(a^b).bit_length()) for i,(a,b) in enumerate(zip(s.v,before)) if a!=b][:16],flush=True)
        model.equal(s,w,src.T)
    rec=model.ag.measurement(s,before,phase,ops,mid,n,left,s.t_count()-left,after)
    rec.update(forward=f,backward=b,total_T=s.t_count(),source_sha=sha(src),result_sha=sha(want))
    print('VERIFIED scalar',n,s.peak,s.t_count(),f,b,flush=True)
    return rec
def inputs(fast):
    q=read(ROOT/'receipts'/'front.json')['VERIFIED']['groups']['weighted']
    arr=np.load(old(6)/'tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    subset=arr[:102400,:70]
    if fast:subset=np.vstack([subset[:28],subset[[k for k,_ in q['examples']]]])
    x=np.empty((len(subset),71),F.Z);y=np.empty_like(x)
    stats=Counter()
    for i in range(0,len(subset),2048):
        ix=slice(i,i+2048)
        reasons,d,p,_,_=P.run_76_batch(subset[ix].T.astype(np.int32))
        assert not any(reasons)
        D,N=d.astype(F.Z),p.astype(F.Z)
        K,_,_=solve(D,N,stats)
        x[ix]=np.vstack([D,N]).T;y[ix]=np.vstack([D,K]).T
    if not fast:
        for name,obj in [('D',x[:,:36]),('N',x[:,36:]),('K',y[:,36:])]:assert sha(obj)==q['digests'][name]
        assert stats and max(j for i,j in stats)==2
        print('VERIFIED inputs',len(x),sum(v for (i,j),v in stats.items() if j==2),flush=True)
    return x,y
if __name__=='__main__':
    quick='--fast' in sys.argv
    x,y=inputs(quick)
    v=run(x,y)
    save('scalar',v,dict(scope='Complete scalar S3 from original D,N. Degree drops 1 or 2. Phase probe, no claim of a full contest run.'))
