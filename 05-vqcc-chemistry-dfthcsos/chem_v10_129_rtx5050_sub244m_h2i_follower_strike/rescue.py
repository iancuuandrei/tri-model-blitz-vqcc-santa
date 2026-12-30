# SPDX-License-Identifier: Apache-2.0
from track2 import *
def rescue(p):
    # Reoptimize the second pair, without reopening the passing B14.
    j=12;name='m12retry'
    q,e,w,o=source('m14')
    grid=Grid(p,q[N:],w,e)
    g,h=tr129.costs(grid,q[:N],o)
    del grid
    flush()
    best=(np.inf,None)
    for it in range(14):
        sd=1940+it
        guard(t)
        if it%4:
            # Legal order projected onto the uncommitted prefix.

            order=np.arange(75,dtype='i4')
            tags=np.asarray([[65,10,-14]],'i4')
            H=np.ascontiguousarray(np.log2(np.maximum(1e-22,h)),'f8')
            E=np.ascontiguousarray(e,'i4')
            fn=tr129.LOCAL.arrange;fn.restype=ct.c_double
            fn(len(q),1,tr129.ptr(tags),tr129.ptr(E),tr129.ptr(H),tr129.ptr(order),sd,3200,ct.c_double(.15),ct.c_double(.9),ct.c_double(.68))
            take=np.r_[order[order<65],np.arange(65,75)]
            a,b,c,d=q[:,take].copy(),e[take],g[:,take],h[:,take]
            assert np.max(abs(co.decode(a,b)-co.decode(q,e)))<1.e-10
        else:a,b,c,d=permute(q,e,g,h,j)
        z=tr129.cost(a,c,d)*float(4e6*STEP**2)
        z[:N]*=[.14,.28,.05,.10][it%4]
        part=tr129.Part(j-1,j+1,16,sd,z,True)
        ix=tr129.rngs(len(q))
        part.seed(a,ix,np.random.default_rng(sd))
        part.retag(ix,np.random.default_rng(sd))
        q1=a.copy()
        q1[:,part.sl],v=part.trace(ix,48)
        assert np.array_equal(q1[:,65:],q[:,65:])
        m=metrics(p,q1,b,w,o)
        merit=m['e2_mHa']+.013*m['e1_mHa']
        log('screen',name=name,trial=it,merit=merit,**m)
        if merit<best[0]:best=merit,(q1,b)
        del z,part
        flush()
    q,e=best[1]
    spec={14:16,12:16};l12=set(spec)
    audit(q,spec,l12)
    log('projection',name=name,base='m14',j=12,rank=16,L=12,**metrics(p,q,e,w,o))
    q,w=relock(p,name,q,e,w,spec,steps=62)
    for i in range(2):
        q,w=gridrun(p,q,e,w,spec,name,4)
        flush()
    w=covariance(co.decode(q[N:],e).reshape(*w.shape[:2],N),w,w.shape[-1],p.target,10)
    x=p.chem;x.e=e
    y=co.tensor(co.decode(q[N:],e),w)
    w,o=co.gap_retract(x,y,w,o)
    log('psd',name=name,**metrics(p,q,e,w,o))
    for k in range(2):
        guard(t)
        y=co.tensor(co.decode(q[N:],e),w)
        H=x.base-full(o.ravel()@y)
        q[:N],err=tr129.anneal(q[:N],e,H,mask(spec),146+k,96)
        if err>.020:
            o=co.absorb_one(x,y,w,o,co.decode(q[:N],e),cut=.01986)
            w,o=co.gap_retract(x,y,w,o)
        w,o,st=co.fit(x,q,w,o,300,[3.,14.][k],2.7e-7,.01990)
        log('fit',name=name,**st)
        m=metrics(p,q,e,w,o)
        if m['e2_mHa']>20.7 or green(m):break
    endpoint(p,name,q,e,w,o,spec,l12,6,.005)

