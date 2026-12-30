# SPDX-License-Identifier: Apache-2.0
"""Exact local nearest code per syndrome and coordinate descent over row and bank labels."""
from recovery95 import *
from functools import lru_cache
from coset95 import relax
from columns93 import dbits
@lru_cache(maxsize=24)
def members(C):
    bits=np.arange(1<<15)[:,None]
    bins=(bits>>(3*np.arange(5)))&7
    H=np.array([[m>>j&1 for j in range(30)] for _,m in C])
    tags=(dbits(bins.astype('u1'))@H.T&1)@(1<<np.arange(len(C)))
    cells=bins[np.argsort(tags)].reshape(1<<len(C),-1,5)
    return cells,H
def pick(cost,planted,known,attempts=8):
    n,k,r=cost.shape
    if planted:
        sy=np.argmin(cost.sum((0,1))) if known is None else known[0]
        return np.full((n,k),sy)
    # H(q_ik) = a_i xor b_k. Conditional minimization over one complete
    # row or node label is exact for a fixed choice on the opposite axis.
    data=np.arange(r)
    rng=np.random.default_rng(9541)
    best=np.inf
    for it in range(1 if known is not None else attempts):
        b=known if known is not None else (cost.sum(0).argmin(1) if it==0 else cost[rng.integers(n)].argmin(1))
        for _ in range(1 if known is not None else 7):
            a=cost[:,np.arange(k)[:,None],data^b[:,None]].sum(1).argmin(1)
            if known is None:
                c=cost[np.arange(n)[:,None],:,data^a[:,None]].sum(0).argmin(0)
                if np.array_equal(c,b):break
                b=c
        labels=a[:,None]^b[None,:]
        val=np.take_along_axis(cost,labels[:,:,None],axis=-1).sum()
        if val<best:ans=labels.copy();best=val
    return ans
def projection(h,e,q2,flex,raw=None):
    ev,V=np.linalg.eigh(h);ix=np.argsort(-abs(ev));ev=ev[ix];U=V[:,ix].T
    t=chart(angles(U,e),e,0)[0]/STEP if raw is None else raw.astype(float)
    g=flex.g[:N]
    y=(t-g+64)%128-64
    step=np.arange(8);near=step+8*np.rint((y[:,:,None]-step)/8).clip(-4,3)
    stiffness=(ev*ev)[:,None]*((U*U)@splitmass(e).T)
    cost=(y[:,:,None]-near)**2*stiffness[:,:,None]
    out=np.rint(y).clip(-32,31).astype(int)
    for bank in range(5):
        lo,hi=16*bank,min(76,16*bank+16)
        K=flex.at(lo)
        ix=[j for j in range(15) if max(K.widths[j:j+2])]
        if not ix:continue
        r=max(K.widths)
        assert ix==list(range(ix[0],15)) and all(K.widths[k]==r for k in ix[1:])
        C=tuple(map(tuple,K.checks[:r]));B,H=members(C)
        nr,nk=hi-lo,len(ix)
        loss=np.empty((nr,nk,1<<r))
        ids=np.empty_like(loss,dtype='i2')
        for j,k in enumerate(ix):
            d=sum(cost[lo:hi,5*k+l,B[:,:,l]] for l in range(5))
            ids[:,j]=d.argmin(2);loss[:,j]=d.min(2)
        known=None
        if bank==4:
            known=(dbits(q2[0].reshape(15,5)[ix])@H.T&1)@(1<<np.arange(r))
        labels=pick(loss,K.plant,known)
        select=np.take_along_axis(ids,labels[:,:,None],axis=2)[:,:,0]
        b=B[labels,select].reshape(nr,nk*5)
        out[lo:hi,ix[0]*5:]=np.take_along_axis(near[lo:hi,ix[0]*5:],b[:,:,None],axis=-1)[:,:,0]
    q=((out+g)%128).astype('u1')
    flex.relaxed.check(q[:32],0)
    flex.normal.check(np.vstack([q[32:],q2[:4]]),32)
    return q
def alternate(x,h,q2,cfg,patch,fast=False):
    flex=Flexible(cfg['widths'],cfg['plant'],cfg['checks'],patch)
    e=x.e;ga=flex.g[:76,:5]>>6
    lim=np.r_[np.full(32,prefix(flex.relaxed.widths)),np.full(44,prefix(flex.normal.widths))]
    mask=np.arange(75)[None,:]>=lim[:,None]
    free=32 if lim[0]==75 else 0
    q=projection(h,e,q2,flex)
    out={}
    def merit(q):
        return 1000*np.linalg.norm(matched(h,decode(q,e))[0])
    out['direct']=merit(q)
    if not mask.all():
        candidate,*_=v8.one_grid_solve(h,e,ga,init_q=q,fixed_mask=mask,share=.065,inner=32,polish_rounds=0,free_rows=free,n_pref=lim)
        out['one_grid']=merit(candidate)
        if merit(candidate)<merit(q):q=candidate
    for k in range(2 if fast else 4):
        q,probes=relax(h,q,e,flex,2 if fast else 5)
        if not mask.all():
            q=v8.polish_one_fast(h,q,e,ga,free_rows=free,n_pref=lim,rounds=5 if fast else 10)
        out[str(k)]=merit(q)
    flex.relaxed.check(q[:32],0);flex.normal.check(np.vstack([q[32:],q2[:4]]),32)
    return q,out
def pilot():
    checkenv();x=Raw();x.dual()
    z=states.read(SOURCE);assert states.digest(SOURCE/'state.json')==PIN
    u,w,e0,tie=(z[k] for k in ('u','w','edges','tie'))
    y=tensor(u,w);o,_=x.offsets(y,w)
    h=x.base-unpack(o.ravel()@y)
    out={}
    for name in ('S1_r8_12_fb2','S7_r8_9','S3_r6_14_planted','S2_r8_14_planted','S6_r8_10','S8_r7_11'):
        cfg=json.loads((HERE/'layouts95.json').read_text())[name]
        C=chosen(max(cfg['widths']));cfg['checks']=C
        e=x.e=e0[cfg['perm']]
        th=chart(angles(u[:4],e),e,76)[0]
        lock=Lock(cfg['widths'],cfg['plant'],2041,C)
        h2=(u[:4]*u[:4])@splitmass(e).T
        for ii in np.argsort(-h2.ravel()):
            i,j=divmod(int(ii),75)
            th[i,j]=choose(lock,76+i,j,th[i],h2[i])*STEP
        q2=words(th)
        out[name]={}
        for n in (15,4,0):
            t0=clock();p=ablation(cfg,n)
            q,info=alternate(x,h,q2,cfg,p,fast=True)
            out[name][n]=info
            print(name,n,info,clock()-t0,peak_rss(),flush=True)
            savejson(HERE/'project_pilot.json',dict(note='One-body simulation on continuous #83 Y with first four 2-body rows rounded. No physical two-body table.',records=out,process=cpu_info()))
if __name__=='__main__':pilot()
