# SPDX-License-Identifier: Apache-2.0
"""R32 clock modified to distribute leading coefficient at both crossings.
Issue the first scale before its inverse. Pay before overwriting any target.
"""
from lift33 import *
from fused_s17 import joint_rows,validate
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
    pair=(up!=rev and k>=12 and k%2==0)
    combine=(up==rev and k>=5)
    def tail():
        if combine:common(s,a,c,Y)
        elif pair:model.four.add_product(s,a[:2][::-1],c[1:][::-1],a[2:][::-1])
        else:trunc(s,a,c)
    def spill():
        if pair:xorprod(s,a[0],c[1],a[1])
        else:correction(s,a,c)
    def rows():
        if up!=rev and k>=12:return joint_rows(s,a,c,Y,True)
        if combine:return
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
    if up:tail();old=watch('joint' if combine else 'den_products',old)
    if up:rows();old=watch('row_products',old)
    heads=[v[k-1] for v in Y]
    # At most one collection of targets can be changed before forming
    # their reciprocal. In particular a[1] must still hold c[0]*q0.
    pending=[]
    if up:pending.append(scale_hold(s,c[0],a[1]))
    if rev:pending.extend(scale_hold(s,c[0],h) for h in heads)
    old=watch('scale',old)
    u=make18(s,c[0]);old=watch('inverse',old)
    erase(s,u,pending)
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
            if i==1 and cross_inside:spill()
            debts.append(scale_hold(s,m,x))
        t=watch('scale',t)
        if j is not None:
            j=mark(s,p);cswap(s,j,p,c[-1])
        erase(s,p,debts)
        if cross_inside and k==2:cadd(s,j,a[0],a[1])
        watch('flag_transfer',t)
    if not up:
        group(a[:2]+([] if rev else heads),True,k>1)
    else:
        if k>1:
            t=s.t_count();spill();watch('scale',t)
        group([a[0]],False)
        if not rev:group(heads,True)
    t=s.t_count();pa.unrcpt(s,c[0],u,False);t=watch('inverse',t)
    if not up:rows();t=watch('row_products',t)
    if not up:tail();t=watch('joint' if combine else 'den_products',t)
    if not up:switch(j)
    if j is not None:
        model.rotate_one(s,j,c,True);drop(s,c[0],j)
    if not up:second()
    watch('control',t)
    assert s.live==865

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

def prices():
    return dict(high_product=4*42*15,three_rows=2*sum(31*m-120 for m in range(4,17)),paired_transpose=2*sum(16*h-22-42 for h in range(5,8)),marker=3*16*(24+22))
def verify(v):
    ref=read(PARENT/'receipts/scalar.json')['VERIFIED']
    v['delta_from_scalar']=ref['total_T']-v['total_T']
    v['decomposition']=prices()
    assert v['delta_from_scalar']==sum(prices().values()),v['delta_from_scalar']
    for k in ('peak_Q',):assert v[k]==ref[k]
    if v['rows']==102400:
        for k in ('source_sha','result_sha'):assert v[k]==ref[k]
    print('VERIFIED',v['total_T'],prices(),v['peak_Q'])
    return v
if __name__=='__main__':
    validate();quick='--fast' in sys.argv
    v=verify(run(*inputs(quick),program))
    write_result('delay',v,scope='Physical S3 with independent original-order inputs from #76. Covers degree drops one and two only.')
