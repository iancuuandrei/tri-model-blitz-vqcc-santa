# SPDX-License-Identifier: Apache-2.0
"""FeMoCo #133. Adapted from #113 fine4.lock and #132 prefix132."""
import prefix132 as base
from prefix132 import *
SEED=133
def solve133(p,key,state):
    x,e,w,o,L,spec=state
    r,b,c=w.shape
    stages=200 if r==15 else 240
    stop=min(L)*5
    n=r*b*stop
    Htarget=hamiltonian(p,decode(x[N:],e).reshape(r,b,N),w,o)
    path=ROOT/'runs'/f'{key}_lock.npz'
    sourcehash=sha(ROOT/'waves'/f'{key}.npz')
    history=[];elapsed=0.;start=clock()
    one=x[:N].copy()
    a=x[N:].copy()
    frozen=np.broadcast_to(locked(L),a.shape).copy()
    damping=1e-4
    if path.exists():
        with np.load(path) as z:
            assert z['source'].item()==sourcehash and z['stages']==stages and z['seed']==SEED
            a=z['th']/STEP; w=z['w']; frozen=~z['active'];one=z['one']
            a[frozen]=integer(a[frozen])
            damping=float(z['damping'])
            history=json.loads(z['history'].item());elapsed=history[-1]['elapsed']
    shape=(r,b,75)
    model=stage_lm.StageLM(p.target,e,gpu(a*STEP).view(shape),gpu(w),frozen.reshape(shape),damping)
    mid=np.zeros_like(a,dtype=int);levels=np.zeros(14,int)
    for i in range(len(history),stages):
        guard(t)
        j=i+1
        a,check=rephase(a,e,stop)
        assert np.array_equal(a[:,stop:],x[N:,stop:])
        model.theta=gpu(a*STEP).view(shape)
        model.refresh()
        s=fine4.stiffness(model)
        assert np.isfinite(s).all()
        new,q=fine4.lock_batch(a*STEP,frozen,mid,s,levels,7,stages-i,np.random.default_rng([SEED,i]))
        add=new&~frozen
        assert add.sum()==math.ceil((~frozen).sum()/(stages-i)) and not add[:,stop:].any()
        rounded=(q.astype(int)+64)%128-64
        damage=s*(a-rounded)**2
        entry=dict(stage=j,locked=n-int((~new).sum()),added=int(add.sum()),mode='fine4',gauges=check['changed_gauges'],sign_error=check['projector_sign_error'],damage_sum=float(damage[add].sum()),max_added_cost=float(damage[add].max()),min_deferred_cost=float(damage[~new].min()) if not new.all() else None,stiff_added_median=float(np.median(s[add])),stiff_deferred_median=float(np.median(s[~new])) if not new.all() else None)
        assert new.all() or entry['max_added_cost']*.94<=entry['min_deferred_cost']*1.06+1e-16
        a[add]=rounded[add]
        frozen=new
        model.theta=gpu(a*STEP).view(shape)
        model.set_mask(frozen.reshape(shape))
        model.refresh()
        if j==stages or j%10==0:entry['whiten']=model.whiten()
        iters=20 if j<stages else 100
        entry['lbfgs']=fine4.lbfgs(model,iters,False)
        step=model.step(12)
        entry.update(stage113=step,objective_mHa=float(model.E.norm())*1e3)
        a=cpu(model.theta).reshape(-1,75)/STEP
        a[frozen]=integer(a[frozen])
        assert np.array_equal(a[:,stop:],x[N:,stop:])
        w=cpu(model.w)
        if j%20==0 or j in {1,15,stages-10,stages-5,stages-1}:
            guard(t)
            v=decode(a,e).reshape(r,b,N)
            wc,oc,_=p.chem.correct(v,w,iterations=360,spin=45)
            wc,oc=co.gap_retract(p.chem,tensor(v,wc),wc,oc)
            one,_,_,measure=carry(p,one,e,stop,v,wc,oc,Htarget)
            entry.update(measure)
        entry['elapsed']=elapsed+clock()-start
        history.append(entry)
        if j%5==0 or j==1 or j==stages:
            fine4.write_state(path,th=a*STEP,w=w,one=one,active=~frozen,history=json.dumps(history),source=sourcehash,stages=stages,damping=model.damping,seed=SEED)
            save(ROOT/'receipts'/f'{key}_trajectory.json',history)
            log('lock',key=key,**entry,**stats())
    assert frozen.all()
    del model
    flush()
    return np.vstack([one,a]),w

def run(key):
    state,rec=load(key)
    assert not (ROOT/'exports'/f'{key}.npz').exists()
    base.solve=solve133
    base.finish(Problem(),key,state)
if __name__=='__main__':
    key=sys.argv[1]
    try:run(key)
    except Exception:
        import traceback
        traceback.print_exc()
        failed=True
    else:failed=False
    done(t,'end_'+key)
    if failed:raise SystemExit(1)
