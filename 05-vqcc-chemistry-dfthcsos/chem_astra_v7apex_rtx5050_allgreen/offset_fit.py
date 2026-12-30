# SPDX-License-Identifier: Apache-2.0
"""Fit the one-body residual and reduce the normalization floor on an exact grid."""
import numpy as np
from physics import (matched,pack,unpack,proj,Raw,HERE,STEP,savejson,decode,AIM,
                      gap_retract,rotate,summary,digest,layout,Checks,dm)
from grouped import y_of
from scipy.optimize import minimize
import sys,json
from types import SimpleNamespace
from endgame import LogCPU,constrained
from restore import release,priority,admissible
def target(raw,y,w,o,rows,cap,cut=.0196,mu=0.005):
    """Use H=B-Z.Y as the local coordinate and the eigensystem's exact derivative.
    Positive spectral mass controls the attainable lambda at fixed gap.
    The offset-dependent weight retraction is done only after this solve.
    """
    z=o.ravel()
    er,ev,v,vals,perm=matched(raw.base-unpack(z@y),rows)
    tax=dm.lambda_h2(w,o)-.25*(z@z)
    maxpos=cap**2/AIM+raw.g0-2*tax
    Q=y@y.T
    d,R=np.linalg.eigh(Q)
    L=R/np.sqrt(np.maximum(0,d)+mu)
    ly=L.T@y
    base=raw.base-unpack(z@y)
    p=proj(rows)
    def fg(x):
        u=z+L@x
        h=base-unpack(x@ly)
        e,ev,v,vals,perm=matched(h,rows)
        e1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=p@pack(e)
        grad=ly@pack(e-(v*adj)@v.T)/max(e1,1.e-12)
        sign=np.clip(ev*1.e5,-1.,1.)
        pos=2*ev.clip(min=0).sum()
        slope=-ly@pack((v*(1.+sign))@v.T)
        gap=raw.g0+abs(ev).sum()-ev.sum()+.5*(u@u)
        gdiff=L.T@u-ly@pack((v*(sign-1.))@v.T)
        a=max(e1-cut,0.)
        b=max(pos-maxpos,0.)
        c=gap-AIM
        # The true chemistry and the full L1 normalization are recomputed
        # on the integer table independently, outside this surrogate.
        f=.5*(1.e6*a*a+1.e3*b*b+60.*c*c+x@x)
        return f,1.e6*a*grad+1.e3*b*slope+60.*c*gdiff+x
    opt=minimize(fg,np.zeros(len(z)),jac=True,method='L-BFGS-B',
         options=dict(maxiter=340,ftol=1.e-13,gtol=1.e-9,maxcor=14,maxls=40))
    zz=(z+L@opt.x).reshape(o.shape)
    wf,of=gap_retract(raw,y,w,zz)
    return wf,of,dict(n=opt.nit,evals=opt.nfev,merit=opt.fun,delta_o=np.linalg.norm(zz-o),delta_w=np.linalg.norm(wf-w))

def improve(eng,meta,state,trial,cap=46.9327,cut=.01955,mu=.005,redo=True):
    w=state['W'];o=state['H2_I']-w.sum(1)
    q=state['angle_words'];tree=state['tree_edges'];assert np.array_equal(tree,eng.edges)
    y=y_of(decode(q[76:],tree),w)
    rows=decode(q[:76],tree)
    wf,of,info=target(eng.raw,y,w,o,rows,cap,cut,mu)
    wf,of=rotate(wf,of,iters=180)
    one=q[:76].copy()
    if redo:
        from cotrain import row_refine
        from orientation import frame,planted_shift,canonical
        off=planted_shift(len(q))[:76]
        H=eng.raw.base-unpack(of.ravel()@y_of(decode(q[76:],tree),wf))
        x=frame(one,tree,off)[0]^off
        x,rows,_=row_refine(x,H,tree,meta,rounds=8)
        one=canonical(x,tree,off)
    eng.log('offset_fit',phase=trial,cap=cap,cut=cut,mu=mu,**info)
    return eng.checks.trial(eng,trial,q[76:],wf,one,of)

def resume(raw,name,source,candidate,label):
    root=HERE/'runs'/name
    prev=root/source
    info=json.loads((prev/'report.json').read_text())
    state=prev/'candidates'/candidate/'candidate.npz'
    assert digest(state)==json.loads((state.parent/'dfthc_math.json').read_text())['archive_sha256']
    meta=json.loads((root/info['source']/'plans.json').read_text())
    state=dict(np.load(state,allow_pickle=False))
    tie=layout(*state['W'].shape[:2])
    log=LogCPU(root/label)
    recs=[]
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=state['tree_edges'],log=log,checks=reader,keep_words=True)
        for j,(cap,cut,mu) in enumerate(((46.9364,.01933,.005),(46.9371,.01935,.003),(46.9352,.01915,.002))):
            a=improve(eng,meta,state,'shift'+str(j),cap,cut,mu,redo=True)
            recs.append(a)
            if a['gate']:break
            if a['official']['error_1']<.01993 and a['official']['lambda_eff']<46.94:
                recs.extend(constrained(eng,a,cap=46.941,tag='trynull'+str(j)))
                if any(v['gate'] for v in recs): break
        best=min(recs,key=priority)
        if not best['gate'] and best['official']['lambda_eff']<46.93497 and best['official']['error_2']<.02065:
            recs.extend(constrained(eng,best,cap=46.93498))
        best=min(recs,key=priority)
        fn=release(eng,name,meta,best) if admissible(best) else None
        savejson(log.path/'report.json',dict(best=best,source=info['source'],archive=fn,followers=len(meta['plans'])))
        log('done',published=fn,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual()
    resume(raw,*sys.argv[1:])

