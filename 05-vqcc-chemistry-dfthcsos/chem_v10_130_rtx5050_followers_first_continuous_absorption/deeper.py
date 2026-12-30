# SPDX-License-Identifier: Apache-2.0
from absorb import *
def anchor(p,order,r):
    zero=clock()
    name='deep%d_%s'%(r,order)
    if (ROOT/'waves'/f'{name}.npz').exists():return
    x,e,w,o,L,spec=source(p,r,order)
    job=init(p,x,e,w,L)
    n=len(x[N:])*5
    job.eps=6e-5
    for i,target in enumerate(np.unique(np.rint(np.geomspace(5,n,78)).astype(int))):
        guard(t)
        th,w=job.split(job.x)
        u,aux=job.chart.forward(th)
        if i%6==0:
            h=stiffness(th,w,e,u,aux[0])[:,:5]*.25
            prev=aux[0][:,:5].square()
        h0=h*((aux[0][:,:5].square()+1.e-16)/(prev+1.e-16)).clamp(.05,20)
        a=th[:,:5]/STEP
        q=a.round().clamp(-32,31)
        m=job.active[:,:5]
        priority=h0*(1.025-2*(a-q).abs()).clamp_min(.005)**.67
        val,idx=t.topk(priority.masked_fill(~m,-1).flatten(),int(target)-n+int(m.sum()),sorted=False)
        rows,lanes=idx//5,idx%5
        m[rows,lanes]=False
        th[rows,lanes]=q[rows,lanes]*STEP
        k=val.min().clamp_min(1.e-20)
        job.guide[:,:5]=.008*(target/n)**.56*h0*(h0/(h0+.48*k))**2*m
        if target<n:
            job.solve(48)
            if i%13==9:job.polish(2,80)
        if i%15==0:log('interim',name=name,locked=int(target),mha=job.anchor(),**stats())
    x[:N,:5]=snap(x[:N,:5])
    y,w,o,rec=relax(p,job,26,144)
    x[N:]=y
    assert np.max(abs(x[:,:5]-snap(x[:,:5])))<1.e-10
    x[:,:5]=snap(x[:,:5])
    H=hamiltonian(p,decode(y,e).reshape(*w.shape[:2],N),w,o)
    x[:N],rec['e1_partial']=fit_one(H,x[:N],e,locked([0]))
    rec.update(seconds=clock()-zero,warm_lm_attempts=2*sum(i%13==9 for i in range(len(np.unique(np.rint(np.geomspace(5,n,78)).astype(int)))-1)))
    del job
    flush()
    persist(name,(x,e,w,o,[0],{}),rec)
def run():
    p=Problem()
    for order in ['low','natural']:
        for r in [24,15]:
            anchor(p,order,r)
if __name__=='__main__':
    try:run()
    finally:done(t,'deep')
