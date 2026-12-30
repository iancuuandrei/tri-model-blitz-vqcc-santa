# SPDX-License-Identifier: Apache-2.0
"""Grow additional reductions before a passing deep suffix. Reoptimize all
compatible checks against the real, previously fitted grid and its weights."""
from edge111 import *
def grow(p,source,base,name,spec,seed=531,tries=3):
    _,_,_,_,layout0,_,old=opened(p,source)
    layout1=layout(spec)
    assert max(layout1)+1<min(layout0)
    q0,e0,w,o,g0,h0=profile(p,base)
    s={**layout1,**layout0}
    assert [z for z in sorted(s)]==list(sorted(set(s)))
    specmat=np.asarray([[a*5,(b-a)*5,30-m] for a,b,m in groups(layout1)],'i4')
    E=np.ascontiguousarray(e0,'i4')
    z=np.ascontiguousarray(np.log2(np.maximum(1.e-22,h0)),'f8')
    fn=ct.CDLL(str(ROOT/'prefix.dll')).prefix;fn.restype=ct.c_double
    best=1.e30
    for it in range(tries):
        order=np.arange(75,dtype='i4')
        item=fn(5*(min(layout0)-1),len(q0),len(specmat),ptr(specmat),ptr(E),ptr(z),ptr(order),seed+it,4700,ct.c_double(.14),ct.c_double(1.),ct.c_double(.74))
        q=q0[:,order].copy();e=e0[order].copy();g,h=g0[:,order],h0[:,order]
        assert np.max(abs(co.decode(q,e)-co.decode(q0,e0)))<2e-12
        C=cost(q,g,h,.018)*float(4e6*STEP**2);C[:N]*=.07
        parts=[Part(i,j,m,seed+it,C) for i,j,m in groups(layout1)]
        ix=rngs(len(q))
        rng=np.random.default_rng(seed+it)
        for c in parts:
            c.seed(q,ix,rng)
            for _ in range(4):c.retag(ix,rng)
            q[:,c.sl],val=c.trace(ix)
        rank=check(q,s,True)
        grid=Grid(p,q[N:],w,e)
        H=p.chem.base-full(o.ravel()@cpu(grid.Y.view(-1,D)))
        residual=ev1(q[:N],e,H)[0]
        loss=(grid.cost+.017*residual**2)*1e6
        log('grow',name=name,score=loss,rank=rank['M16'],i=it,e1=residual*1e3,e2=math.sqrt(grid.cost)*1e3)
        if loss<best:
            best=loss
            save('runs/'+name+'.json',dict(layout=s,seed=seed,omit=True,permutation=order.tolist(),projection=base,parts=[dict(lo=[cpu(v).tolist() for v in c.lo],hi=[cpu(v).tolist() for v in c.hi],P=c.P.tolist()) for c in parts+old]))
            export(name+'_projection',q,e,w,o)
        del parts,grid
    del old
    flush()
    qualify(p,name,'fit_'+name,6,eta=2.1e-6,st=2)
def run(p):
    for source,base,name,spec in [
        ('trio20_0','fit_trio20_0_1','trio7','2-29+4-29+6-29+8-29'),
        ('one20_2','fit_one20_2_1','dual7','2-29+4-29+6-29+8-29+10-29'),
        ('trio20_0','fit_trio20_0_1','trio4','8-24'),
        ('trio20_0','fit_trio20_0_1','trio7b','3-28+4-28+6-28+8-28'),
        ('trio20_0','fit_trio20_0_1','trio10','2-29+3-29+4-29+5-29+6-29+7-29+8-29')]:
        grow(p,source,base,name,spec)
        flush()
        if Path('halt').exists():return
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    start()
    try:compiled();run(Problem())
    finally:finish()
