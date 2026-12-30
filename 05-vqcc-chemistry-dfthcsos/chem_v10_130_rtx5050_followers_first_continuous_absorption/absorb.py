# SPDX-License-Identifier: Apache-2.0
"""FeMoCo #130. Freeze only the committed angles. All remaining rays and W stay live."""
from device import boot,guard,done
t=boot()
from v9_lock import *
import coupled as co, shared_residue as sr, ranks
from scipy.optimize import minimize
BATCH=5
def cols(j):return slice(j*5,j*5+5)
def decode(x,e):return co.unit(dm.reconstruct_u_vectors(x/64,e))
def snap(x):return np.rint(x).clip(-32,31)
def words(x):return (snap(x).astype(int)%128).astype('u1')
def locked(L):return np.repeat(np.isin(np.arange(15),list(L)),5)
def hamiltonian(p,u,w,o):return p.chem.base-full(o.ravel()@tensor(u,w))
def fit_one(H,x,e,frozen,steps=40):
    # Optimize only free angles of the separate 76 one-body addresses.
    err,ev,V,val,perm=co.matched(H,decode(x,e))
    _,amp=co.chart_gradient(x,e,np.zeros((N,N)))
    scale=np.where(frozen,0.,1/np.maximum(np.abs(amp*val[:,None]),.0003))
    def fun(z):
        a=x+scale*z.reshape(x.shape)
        v=decode(a,e)
        d=(v.T*val)@v-H
        g,_=co.chart_gradient(a,e,2*val[:,None]*(v@d))
        return .5*np.vdot(d,d),(scale*g*STEP).ravel()
    if not frozen.all():
        res=minimize(fun,np.zeros(x.size),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1.e-15,gtol=1.e-10))
        x=x+scale*res.x.reshape(x.shape)
    return x,1000*np.linalg.norm(co.matched(H,decode(x,e))[0])
def source(p,r,order):
    file=ROOT/'inputs'/('push24_4.npz' if r==24 else '15_95_29.npz')
    with np.load(file) as z:u,w,o=z['U'].astype(float),z['W'].astype(float),z['H2_I'].astype(float)
    e=np.array(json.loads((ROOT/'inputs'/f'tree{r}_0.tree.json').read_text())['edges'])
    H=hamiltonian(p,u,w,o)
    ev,V=np.linalg.eigh(H)
    x=sr.chart(np.vstack((V.T,u.reshape(-1,N))),e)[0]
    job=Lock(p,e,u,w)
    th=gpu(x[N:]*STEP)
    U,aux=job.chart.forward(th)
    h=cpu(stiffness(th,gpu(w),e,U,aux[0]))
    assert np.max(abs(abs((cpu(U)*u.reshape(-1,N)).sum(1))-1))<2.e-10
    sens=(h**.5).sum(0)
    perm=list(range(75))
    if order=='low':
        # The last split on each wire must precede its next use.
        prev={};deps=[]
        for i,(a,b) in enumerate(e):
            deps.append(set(prev[z] for z in (a,b) if z in prev))
            prev[a]=prev[b]=i
        perm=[]
        for i in range(75):
            avail=[k for k in range(75) if k not in perm and deps[k]<=set(perm)]
            perm.append(min(avail,key=lambda k:sens[k]))
    e=sr.validate(e[perm])
    x=x[:,perm].copy()
    check=decode(x[N:],e)
    assert np.max(abs(abs((check*u.reshape(-1,N)).sum(1))-1))<2.e-10
    info=dict(shape=list(w.shape),order=order,input=str(file.name),sha256=sha(file),e_c=p.error(gpu(u),gpu(w)),permutation=perm,sensitivity=sens[perm].reshape(15,5).sum(1).tolist(),initial_e1=np.linalg.norm(co.matched(H,decode(x[:N],e))[0])*1000)
    log('source',**info)
    save('receipts/input_%d_%s.json'%(r,order),info)
    return x,e,w,o,[],{}
def init(p,x,e,w,L):
    job=Lock(p,e,decode(x[N:],e),w,beta=2.8e-7)
    job.x=job.join(gpu(x[N:]*STEP),gpu(w))
    job.active[:,gpu(locked(L),t.bool)]=False
    return job
def dense(job,j,stages=20,inner=12):
    # Restrict SHL selection to this leader. The solve includes every free column.
    th,w=job.split(job.x)
    u,aux=job.chart.forward(th)
    h=stiffness(th,w,job.chart.ed,u,aux[0])[:,cols(j)]*.25
    n=len(h)*5
    for target in np.unique(np.rint(np.geomspace(8,n,stages)).astype(int)):
        guard(t)
        th,w=job.split(job.x)
        a=th[:,cols(j)]/STEP
        q=a.round().clamp(-32,31)
        m=job.active[:,cols(j)]
        priority=h*(1.025-2*(a-q).abs()).clamp_min(.005)**.67
        idx=t.topk(priority.masked_fill(~m,-1).flatten(),int(target)-n+int(m.sum()),sorted=False).indices
        rows,lanes=idx//5,idx%5
        m[rows,lanes]=False
        th[rows,lanes+5*j]=q[rows,lanes]*STEP
        if target<n:job.solve(inner)
def relax(p,job,steps=16,cg=68):
    guard(t)
    raw=job.anchor()
    job.solve(100 if steps==32 else 30)
    for it in range(2):
        guard(t)
        job.polish(steps//2,cg)
        job.solve(64 if steps==32 else 24)
    theta,w=job.state()
    u=decode(theta/STEP,job.chart.ed).reshape(*w.shape[:2],N)
    guard(t)
    w=covariance(u,w,w.shape[-1],p.target,6)
    w,o,m=p.chem.correct(u,w,iterations=460,spin=65)
    w,o=co.gap_retract(p.chem,tensor(u,w),w,o)
    m2,_=co.summary(p.chem,tensor(u,w),w,o)
    return theta/STEP,w,o,dict(before_relax=raw,lm=job.lm,attempts=steps,cg=cg,lbfgs=job.it,**m2,e_c=p.error(gpu(u),gpu(w)))
def audit(x,L,spec):
    sel=locked(L)
    assert np.max(abs(x[:,sel]-snap(x[:,sel])),initial=0)<2.e-10
    q=words(x)
    rr=ranks.audit(q)['M16']
    for k,(r,l) in spec.items():
        assert k in L and k-1 in L and rr[k]<=r,(k,r,rr)
        d=q[:,cols(k)]^q[:,cols(k-1)]
        for m in ([9,11,13,14,15] if l==10 else [9,11,13]):
            ix=np.arange(0,len(d)-m,16)[:,None]+[v for v in range(16) if v&m==v]
            assert not np.bitwise_xor.reduce(d[ix],axis=1).any(),(k,m)
    return {str(k):rr[k] for k in L}
def persist(name,state,rec):
    x,e,w,o,L,spec=state
    rec.update(name=name,locked=L,spec=spec,ranks=audit(x,L,spec),free=int((~locked(L)).sum()*(len(x)-76)),**stats())
    f=ROOT/'waves'/f'{name}.npz'
    tmp=f.with_suffix('.tmp.npz')
    np.savez(tmp,x=x,edges=e,W=w,H2_I=o,locked=L,spec=json.dumps(spec),record=json.dumps(rec))
    tmp.replace(f)
    rec['sha256']=sha(f)
    save(f.with_suffix('.json'),rec)
    log('checkpoint',**rec)
    return state
def load(name):
    f=ROOT/'waves'/f'{name}.npz'
    with np.load(f) as z:
        state=z['x'],z['edges'],z['W'],z['H2_I'],z['locked'].tolist(),{int(k):v for k,v in json.loads(z['spec'].item()).items()}
        rec=json.loads(z['record'].item())
    assert audit(state[0],*state[-2:])==rec['ranks']
    return state,rec
def wave(p,name,state,j,follower=None):
    zero=clock()
    guard(t)
    old,e,w,o,L,spec=state
    x=old.copy();L=L.copy();spec=spec.copy()
    job=init(p,x,e,w,L)
    ext={}
    if follower is None:
        dense(job,j)
        y,w=job.state()
        x[N:]=y/STEP
        x[:N,cols(j)]=snap(x[:N,cols(j)])
        L.append(j)
    else:
        import projection
        r,l,pair=follower
        assert (j-1 in L)!=pair
        ext=projection.project(job,x,e,w,o,j,r,l,pair)
        if pair:L.append(j-1)
        L.append(j);spec[j]=(r,l)
        job.x=job.join(gpu(x[N:]*STEP),gpu(w))
        job.active[:,gpu(locked(L),t.bool)]=False
    y,w,o,rec=relax(p,job,32,128) if follower is not None else relax(p,job)
    x[N:]=y
    assert np.max(abs(x[:,locked(state[-2])]-old[:,locked(state[-2])]),initial=0)<1.e-10
    x[:,locked(L)]=snap(x[:,locked(L)])
    u=decode(x[N:],e).reshape(*w.shape[:2],N)
    H=hamiltonian(p,u,w,o)
    x[:N],rec['e1_partial']=fit_one(H,x[:N],e,locked(L))
    rec.update(seconds=clock()-zero,**ext)
    del job
    flush()
    return persist(name,(x,e,w,o,L,spec),rec)
def anchors(p):
    for order in ['low','natural']:
        for r in [24,15]:
            name='anchor%d_%s'%(r,order)
            if (ROOT/'waves'/f'{name}.npz').exists():continue
            state=source(p,r,order)
            flush()
            wave(p,name,state,0)
def main():
    if sys.argv[1]=='anchors':anchors(Problem())
    else:
        from campaign import run
        run(Problem(),sys.argv[1:])
if __name__=='__main__':
    sys.modules['absorb']=sys.modules[__name__]
    try:main()
    finally:done(t,sys.argv[1])


