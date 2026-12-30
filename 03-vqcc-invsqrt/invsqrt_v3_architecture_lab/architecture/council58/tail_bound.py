# SPDX-License-Identifier: Apache-2.0
"""Test DIV2 j=18 with the carry fixed to v6. No box on the angles.
Use exact integer certificates modulo 1/8 turn if a separation is found.
"""
from round_bound import *
from numeric import M
def changed(x):
    k,q,_,D,_=adjust_pre_div2(x)
    z,V=M.div2(q,D,rows=17)
    v=V-(1-2*z[18])*(1+((q>>6)&1))
    z[19]=(v>>1)&1
    _,p=M.quotient(z)
    u=2*p+correction()[(p>>7)+2048]
    return k,q,u
def states(x,allow):
    k,q,u=changed(x)
    if allow:
        w=observable(main(q,u&~1)[0],k)
        b=observable(main(q,u|1)[0],k)
        ok=(w==b)
    else:
        w=observable(main(q,u^folded_bit(q,u,k))[0],k)
        ok=np.ones(len(x),bool)
    ref,tol=reference(x)
    err=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-ref).view(np.int64)
    return w,err,tol,ok
def separate_tail(x,w,e,t):
    A=features(w,None)
    lp=linprog([0]*34+[-1],A_ub=np.c_[np.r_[A,-A],np.ones(2*len(A))],
       b_ub=np.r_[t-e,t+e]/S,bounds=(None,None),options=dict(threads=1))
    if not lp.success:return
    ix=np.flatnonzero(abs(lp.ineqlin.marginals)>1e-8)
    sgn=1-2*(ix>=len(A)).astype(np.int64)
    ix=ix%len(A)
    try:weights=relation(A[ix],sgn)
    except AssertionError:return
    signed=[r*int(s) for r,s in zip(weights,sgn)]
    distance=abs((sum(r*int(e[i])for i,r in zip(ix,signed))+(1<<60))%(1<<61)-(1<<60))
    num=sum(abs(r)*int(t[i])for i,r in zip(ix,signed))-distance
    if num>=0:return
    return dict(x=x[ix].tolist(),signed=signed,num=num,upper=num/sum(weights))
def run():
    base=config('root')
    ids=np.unique(np.r_[np.arange(1,25000),np.array(WITNESS),np.arange(1,N+1,19)])
    tests={}
    for relaxed in (False,True):
        w,e,t,ok=states(ids,relaxed)
        idx=np.flatnonzero(ok)
        q=t[idx]-np.abs(e[idx]+apply(w[idx],base['delta'])+base['bias'])
        use=idx[np.argsort(q)[:5000]]
        out=separate_tail(ids[use],w[use],e[use],t[use])
        if out:
            x=np.array(out['x'])
            w,e,t,ok=states(x,relaxed)
            assert ok.all() and sum(out['signed'])==0
            assert not any(sum(r*int(a)for r,a in zip(out['signed'],col))for col in features(w,None).T)
            assert out['num']<0
        print(relaxed,None if not out else (len(out['x']),out['upper']))
        tests['free_u0' if relaxed else 'frozen_u0']=out
    save('tail_bound.json',tests)
def full_scan():
    base=config('root');kept=[]
    for sl in batches():
        ids=np.arange(sl.start+1,sl.stop+1,dtype=np.int64)
        w,e,t,ok=states(ids,True)
        idx=np.flatnonzero(ok)
        q=t[idx]-np.abs(e[idx]+apply(w[idx],base['delta'])+base['bias'])
        kept.extend(ids[idx[np.argsort(q)[:500]]])
    ids=np.array(kept)
    w,e,t,ok=states(ids,True)
    assert ok.all()
    out=separate_tail(ids,w,e,t)
    assert out
    save('tail_free.json',out)
def check():
    from check_phase import features as control,distance
    doc=json.loads((HERE/'tail_free.json').read_text())
    x=np.array(doc['x'],dtype=np.int64)
    assert x.min()>=1 and x.max()<=N
    k,q,u=changed(x);a0=main(q,u&~1)[0];a1=main(q,u|1)[0]
    weights=doc['signed']
    assert sum(weights)==0 and len(weights)==len(x)
    sums=[0]*33;budget=0;target=0
    for i,xi in enumerate(x):
        y=control(int(a0[i]),int(k[i]))
        assert y==control(int(a1[i]),int(k[i]))
        root=math.isqrt((1<<130)//int(xi))
        target+=weights[i]*((root+1)//2)
        budget+=abs(weights[i])*(root>>25)
        for b in range(33):sums[b]+=weights[i]*((y>>b)&1)
    assert not any(sums)
    assert budget-distance(target,1<<61)==doc['num']<0
    print('DIV2 fixed v6 excluded even at free U0',len(x),doc['num']/sum(map(abs,weights)),flush=True)
if __name__=='__main__':
    if '--regenerate' in sys.argv:run();full_scan()
    check()
