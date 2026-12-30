# SPDX-License-Identifier: Apache-2.0
"""One scalar per projector. Jointly adjust all W components parallel to offsets.
Per-group conditioning comes from the actual projector Gram. The final gap
retraction leaves H invariant, then the null-space step leaves H and gap invariant.
"""
from restore import *
from physics import pack,proj,AIM,dm
from scipy.optimize import minimize
from codes import parity
def rederive(path,meta):
    with np.load(path,allow_pickle=False) as z:
        q=z['angle_words'];tree=z['tree_edges']
    x=frame(q,tree,planted_shift(len(q)))[0]
    ch=meta['chains']
    head,m,k=chain.envelope(ch)
    T=np.zeros((len(q),m),'u2')
    for c in ch:
        lo=c['start']
        P=np.array(c['P'],'u2')
        first=parity(x[:,lo*5:lo*5+5],P)
        for j in range(lo+1,c['stop']):
            T[:,j-head]=first^parity(x[:,j*5:j*5+5],P)
    plans=chain.plans_of(ch,T)
    for p,r in zip(plans,meta['plans']):assert p['labels'][64:]==r['labels'][64:]
    meta=dict(meta,plans=plans,labels=T.tolist())
    chain.check(x,plans)
    return meta

def adjust(raw,tree,q,w,o,cap=46.935,cut=.01945,mu=.002,regular=.5):
    rows=decode(q[:76],tree)
    u=decode(q[76:],tree)
    r,b,c=w.shape
    norms=np.linalg.norm(o,axis=1)
    z=proj(u).reshape(r,b,-1)
    v=(w@o[:,:,None]).reshape(-1)
    base=raw.base-unpack(v@z.reshape(r*b,-1))
    # Baseline normalization excess is measured before the W update.
    tax=dm.lambda_h2(w,o)-.25*np.vdot(o,o)
    maxpos=cap**2/AIM+raw.g0-2*tax
    Q=z@z.transpose(0,2,1)
    d,R=np.linalg.eigh(Q)
    L=R/np.sqrt(np.maximum(0,d)[:,None,:]+mu)
    ly=(L.transpose(0,2,1)@z).reshape(r*b,-1)
    del z
    p=proj(rows)
    def fg(x):
        h=base-unpack(x@ly)
        e,ev,U,vals,perm=matched(h,rows)
        e1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=p@pack(e)
        s=np.sign(ev)
        a=max(e1-cut,0.)
        b=max(2*ev.clip(min=0).sum()-maxpos,0.)
        c=raw.g0+abs(ev).sum()-ev.sum()+.5*np.vdot(o,o)-AIM
        f=.5*(250.*a*a+2.*b*b+6.*c*c+regular*(x@x))
        pull=-250.*a*adj/max(e1,1.e-12)-2.*b*(1.+s)-6.*c*(s-1.)
        grad=ly@pack(250.*a*e/max(e1,1.e-12)+(U*pull)@U.T)+regular*x
        return f*1.e6,grad*1.e6
    x=np.zeros(len(v))
    f0,g=fg(x)
    direction=g/max(1.e-18,np.linalg.norm(g))
    eps=1.e-8
    numeric=(fg(x+eps*direction)[0]-fg(x-eps*direction)[0])/(2*eps)
    opt=minimize(fg,x,jac=True,method='L-BFGS-B',
         options=dict(maxiter=120,ftol=1.e-13,gtol=1.e-8,maxcor=14,maxls=15))
    dv=L@opt.x.reshape(r,b,1)
    wf=w+dv*(o/(norms[:,None]**2))[:,None,:]
    yf=y_of(u,wf)
    ww,oo=gap_retract(raw,yf,wf,o)
    assert np.max(abs(ww@oo[:,:,None]-wf@o[:,:,None]))<1.e-10
    return ww,oo,dict(n=opt.nit,evals=opt.nfev,merit=opt.fun,before=f0,dir_grad=g@direction,
                     numeric=numeric,delta_w=np.linalg.norm(ww-w),delta_v=np.linalg.norm(dv))

def solve(eng,meta,state,trial,cap=46.935,cut=.01945,mu=.002,regular=.5):
    w=state['W'];o=state['H2_I']-w.sum(1)
    q=state['angle_words'];tree=state['tree_edges']
    wf,of,info=adjust(eng.raw,tree,q,w,o,cap,cut,mu,regular)
    wf,of=rotate(wf,of,iters=180)
    one=q[:76].copy()
    from cotrain import row_refine
    off=planted_shift(len(q))[:76]
    H=eng.raw.base-unpack(of.ravel()@y_of(decode(q[76:],tree),wf))
    x=frame(one,tree,off)[0]^off
    x,rows,_=row_refine(x,H,tree,meta,rounds=10)
    one=canonical(x,tree,off)
    eng.log('parallel_fit',phase=trial,cap=cap,cut=cut,mu=mu,**info)
    return eng.checks.trial(eng,trial,q[76:],wf,one,of)
def resume(raw,name,source,candidate,label):
    root=HERE/'runs'/name
    prev=root/source
    info=json.loads((prev/'report.json').read_text())
    path=prev/'candidates'/candidate/'candidate.npz'
    assert digest(path)==json.loads((path.parent/'dfthc_math.json').read_text())['archive_sha256']
    meta=rederive(path,json.loads((root/info['source']/'plans.json').read_text()))
    state=dict(np.load(path,allow_pickle=False))
    tie=np.arange(np.prod(state['W'].shape[:2])).reshape(state['W'].shape[:2])
    log=LogCPU(root/label);recs=[]
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=state['tree_edges'],log=log,checks=reader,keep_words=True)
        for j,(cap,cut,mu,reg) in enumerate(((46.9356,.0195,.002,.5),(46.934,.01920,.0003,.35),(46.933,.01942,.0001,.12))):
            a=solve(eng,meta,state,'axis'+str(j),cap,cut,mu,reg)
            recs.append(a);v=a['official']
            if v['error_1']<.019985 and v['lambda_eff']<46.941 and v['error_2']<.0208:
                recs.extend(constrained(eng,a,cap=46.941 if v['lambda_eff']>46.934975 else 46.93498,tag='trynull'+str(j)))
            if any(r['gate'] for r in recs):break
        best=min(recs,key=priority)
        fn=release(eng,name,meta,best) if admissible(best) else None
        savejson(log.path/'plans.json',meta)
        savejson(log.path/'report.json',dict(best=best,source=info['source'],archive=fn,followers=len(meta['plans'])))
        log('done',published=fn,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual()
    resume(raw,*sys.argv[1:])
