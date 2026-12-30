# SPDX-License-Identifier: Apache-2.0
"""Rephased free-prefix Schur locking, #106 projected StageLM and #113 fine4."""
from pair132 import *
import fine4,stage_lm,discrete
from snap132 import snap_h2i_manifold
def transport(job,stop):
    th,w=job.split(job.x)
    a=cpu(th)/STEP
    frozen=~cpu(job.active)
    a[frozen]=integer(a[frozen])
    y,info=rephase(a,job.chart.ed,stop)
    assert np.array_equal(y[frozen],np.rint(y[frozen]))
    th.copy_(gpu(y*STEP))
    return y,info
def packet(job,stop,target,remaining,stage,n):
    x,check=transport(job,stop)
    th,w=job.split(job.x)
    u,aux=job.chart.forward(th)
    h=stiffness(th,w,job.chart.ed,u,aux[0])*.25
    assert t.isfinite(h).all()
    active=cpu(job.active)
    frozen=~active
    s=cpu(h)
    if remaining:
        done,q=fine4.lock_batch(x*STEP,frozen,np.zeros_like(x),s,np.zeros(14,int),7,remaining,np.random.default_rng([132,stage]))
        add=done&active
        rounded=(q.astype(int)+64)%128-64
        job.guide.zero_()
    else:
        rounded=np.rint(x)
        priority=s*(1.015-2*abs(x-rounded))**.68
        m=target-(n-int(active.sum()))
        assert m>0
        priority[frozen]=-1
        ix=np.argpartition(priority.ravel(),-m)[-m:]
        add=np.zeros_like(frozen);add.flat[ix]=True
        lam=max(1e-20,float(priority.flat[ix].min()))
        rate=min(.13,max(.00028,.0048*((target/n)/.03)**.83))
        job.guide=rate*h*(h/(h+.48*lam))**2*gpu(active&~add,t.bool)
    assert not (add&frozen).any() and not add[:,stop:].any()
    x[add]=rounded[add]
    count=int((x[add]==32).sum())
    # Transport first, never saturate 32 to 31. Earlier integer ancestors
    # may reverse sign, but all their projectors undergo the same gauge.
    x,post=rephase(x,job.chart.ed,stop)
    active[add]=False
    assert np.all(x[~active]==np.rint(x[~active]))
    th.copy_(gpu(x*STEP));job.active=gpu(active,t.bool)
    return dict(locked=n-int(active.sum()),mode='fine4' if remaining else 'schur',endpoints=count,sign_error=max(check['projector_sign_error'],post['projector_sign_error']),gauges=check['changed_gauges']+post['changed_gauges'])
def carry(p,one,e,stop,u,w,o,Htarget,final=False):
    from joint1 import joint
    Y=tensor(u,w)
    H=hamiltonian(p,u,w,o)
    # Preserve the k3 joint correction in the new factor basis. Orthogonal
    # rotations of W can otherwise silently scramble the offset coordinates.
    A=Y@Y.T+2.e-5*np.eye(len(Y))
    rhs=Y@pack(H-Htarget)
    trial=o+np.linalg.solve(A,rhs).reshape(o.shape)
    two=sr.chart(u.reshape(-1,N),e)[0]
    x=np.vstack((one,two))
    candidates=[]
    for off in [o,trial]:
        wc,oc=co.gap_retract(p.chem,Y,w,off)
        m,H=co.summary(p.chem,tensor(u,wc),wc,oc)
        v,d=refine(H,one,e,stop,180)
        e2=p.error(gpu(u),gpu(wc))
        candidates.append((v,wc,oc,dict(**m,e1=d,e2=e2)))
    base=min(candidates,key=lambda v:v[-1]['e1'])
    x[:N]=base[0]
    wc,oc=base[1:3]
    for mu in ([.0002,.00006,.0005] if final else [.00035]):
        a,off,det=joint(p.chem,x,e,wc,oc,stop,mu,260)
        w1,o1=co.gap_retract(p.chem,tensor(u,wc),wc,off)
        m,H=co.summary(p.chem,tensor(u,w1),w1,o1)
        v,d=refine(H,a,e,stop,150)
        e2=p.error(gpu(u),gpu(w1))
        candidates.append((v,w1,o1,dict(**m,e1=d,e2=e2)))
    def score(v):
        m=v[-1]
        return max(m['e1']/17.5,m['e2']/20)+.003*m['e1']+.001*m['e2']
    best=min(candidates,key=score)
    best[-1].update(trials=[[a[-1]['e1'],a[-1]['e2']] for a in candidates])
    return best
def physical(p,job,one,e,stop,Htarget):
    y,w=job.state()
    u=decode(y/STEP,e).reshape(*w.shape[:2],N)
    wc,o,_=p.chem.correct(u,w,iterations=360,spin=45)
    wc,o=co.gap_retract(p.chem,tensor(u,wc),wc,o)
    v,_,_,measure=carry(p,one,e,stop,u,wc,o,Htarget)
    return v,measure
def solve(p,key,state,stages=180):
    x,e,w,o,L,spec=state
    stop=min(L,default=15)*5
    Htarget=hamiltonian(p,decode(x[N:],e).reshape(*w.shape[:2],N),w,o)
    job=init(p,x,e,w,L)
    n=int(job.active.sum())
    one=x[:N].copy()
    f=ROOT/'runs'/f'{key}_lock.npz'
    tail=10
    counts=np.rint(np.geomspace(12,round(n*.95),stages-tail)).astype(int)
    for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
    assert counts[-1]==round(n*.95) and n==stop*job.n
    history=[];elapsed=0.;start=clock()
    if f.exists():
        with np.load(f) as z:
            assert z['source'].item()==sha(ROOT/'waves'/f'{key}.npz') and z['stages']==stages
            job.x=job.join(gpu(z['th']),gpu(z['w']))
            job.active=gpu(z['active'],t.bool)
            history=json.loads(str(z['history']));one=z['one'];elapsed=history[-1]['elapsed']
    else:
        # Seed the smooth grid objective only on the free prefix.
        for rate in [1.e-5,1.e-4,5.e-4,.001]:
            guard(t);transport(job,stop)
            th,w0=job.split(job.x)
            U,aux=job.chart.forward(th)
            hs=stiffness(th,w0,e,U,aux[0])*.25*job.active
            threshold=t.topk(hs.flatten(),480).values[-1]
            job.guide=rate*hs*hs/(hs+.08*threshold)
            job.solve(65)
        job.guide.zero_()
        log('warm',key=key,n=n,stages=stages)
    for i in range(len(history),stages):
        guard(t)
        stage=i+1
        last=i>=len(counts)
        entry=packet(job,stop,None if last else int(counts[i]),stages-i if last else 0,stage,n)
        budget=86 if entry['locked']<n*.14 else 68
        before=job.it
        job.solve(budget if stage<stages else 280)
        prev=job.lm
        # The exact #106 normalized tangent StageLM, with a projected solve
        # after EVERY lock. Re-run the #113 FP64 angle-space engine at gates.
        job.polish(1 if stage%10 else 2,64 if stage%10 else 96)
        entry.update(stage=stage,lm_accepted=job.lm-prev,lbfgs=job.it-before)
        if stage%20==0 or stage in (1,len(counts),stages):
            guard(t)
            th,w0=job.split(job.x)
            fullmodel=stage_lm.StageLM(p.target,e,th.view(job.r,job.b,75),w0,(~job.active).view(job.r,job.b,75))
            step=fullmodel.step(cg=12)
            job.x=job.join(fullmodel.theta,fullmodel.w)
            del fullmodel
            entry['stage113']=step
            one,metrics=physical(p,job,one,e,stop,Htarget)
            entry.update(metrics)
        entry['elapsed']=elapsed+clock()-start
        history.append(entry)
        if stage%5==0 or stage==1 or stage==stages:
            th,w0=job.state()
            assert np.array_equal(integer(th[:,stop:]/STEP),x[N:,stop:])
            fine4.write_state(f,th=th,w=w0,one=one,active=cpu(job.active),history=json.dumps(history),source=sha(ROOT/'waves'/f'{key}.npz'),stages=stages)
            save(ROOT/'receipts'/f'{key}_trajectory.json',history)
            log('lock',key=key,**entry,**stats())
    assert not job.active.any()
    two,check=transport(job,stop)
    _,w=job.state()
    del job
    flush()
    return np.vstack([one,two]),w
def dense_one(H,v,e,stop):
    mask=np.broadcast_to(np.arange(75)>=stop,v.shape).copy()
    v,d=refine(H,v,e,stop,600)
    hist=[d]
    while not mask.all():
        v,_=rephase(v,e,stop)
        _,_,_,vals,_=co.matched(H,decode(v,e))
        _,amp=co.chart_gradient(v,e,np.zeros((N,N)))
        priority=np.abs(amp*vals[:,None])*(1.025-2*abs(v-np.rint(v)))**.35
        priority[mask]=-1
        m=min(int((~mask).sum()),max(10,int((~mask).sum()*.048)))
        idx=np.argpartition(priority.ravel(),-m)[-m:]
        mask.flat[idx]=True
        v.flat[idx]=np.rint(v.flat[idx])
        v,_=rephase(v,e,stop)
        vv,d=fit_one(H,v,e,mask,steps=44)
        if d<loss(H,v,e):v=vv
        hist.append(loss(H,v,e))
    return grid(v),hist
def finish(p,key,state):
    old,e,w,o,L,spec=state
    stop=5*min(L,default=15)
    Htarget=hamiltonian(p,decode(old[N:],e).reshape(*w.shape[:2],N),w,o)
    x,w=solve(p,key,state)
    guard(t)
    g=discrete.Grid(p,x[N:],w,e)
    g.forbid[:,stop:]=True
    moves=[]
    for j in range(5):
        guard(t);g.refit(5)
        for k in range(5):
            n,dd=g.sweep((j+k)%2==1)
            moves.append([n,dd])
            if k>0 and n==moves[-2][0]==0:break
    g.refit(14)
    x[N:],_=rephase(cpu(g.q),e,stop)
    w=cpu(g.w);del g
    flush()
    u=decode(x[N:],e).reshape(*w.shape[:2],N)
    w,o,_=p.chem.correct(u,w,iterations=1200,spin=180)
    w,o=co.gap_retract(p.chem,tensor(u,w),w,o)
    x[:N],w,o,transported=carry(p,x[:N],e,stop,u,w,o,Htarget,True)
    m,H=co.summary(p.chem,tensor(u,w),w,o)
    q1,hist=dense_one(H,x[:N],e,stop)
    q=np.vstack((q1,grid(x[N:])))
    p.chem.e=e
    q[:N],_,_=co.polish_one(H,q[:N],e,rounds=15,protected=locked(L))
    co.store(p.chem,q,w,o,ROOT/'runs'/f'{key}_pre.npz')
    snaps=[]
    for k in range(3):
        guard(t)
        o,info=snap_h2i_manifold(decode(q[:N].astype(float),e),u,w,o,p.chem.base,p.chem.g0,gap_target=3.91491205,delta_lambda_budget=.005,max_iter=100)
        snaps.append(info)
        H=hamiltonian(p,u,w,o)
        if k==2:break
        alt,_,_=co.polish_one(H,q[:N],e,rounds=8,protected=locked(L))
        if np.array_equal(alt,q[:N]):break
        q[:N]=alt
    assert np.array_equal(q[:,stop:],grid(old[:,stop:]))
    rr=audit((q.astype(int)+64)%128-64,range(15),spec)
    dst=ROOT/'exports'/f'{key}.npz'
    co.store(p.chem,q,w,o,dst)
    report=dict(before_one_lock=transported,moves=moves,one_body=hist,snaps=snaps,ranks=rr,sha256=sha(dst),e1=loss(H,q[:N].astype(float),e),e2=p.error(gpu(u),gpu(w)),**co.summary(p.chem,tensor(u,w),w,o)[0])
    save(ROOT/'receipts'/f'{key}_snap.json',report)
    log('exported',key=key,e1=report['e1'],e2=report['e2'],gap=report['E_gap'],**stats())
def main():
    p=Problem()
    for key in sys.argv[1:]:
        state,rec=load(key)
        assert rec['e1_partial']<=18.5 and rec['e_c']<=(17.5 if key.startswith('T24') else 17.8)
        if not (ROOT/'exports'/f'{key}.npz').exists():finish(p,key,state)
if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
        failed=True
    else:failed=False
    done(t,'end_'+'_'.join(sys.argv[1:]))
    if failed:raise SystemExit(1)

