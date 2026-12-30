# SPDX-License-Identifier: Apache-2.0
"""Progressive SHL on the remaining leaders and exact #126 offset correction."""
from absorb import *
from exp3b_exact_manifold_h2i import H2ISnapProblem,optimize_on_gap_manifold
def finish_chain(p,key,state,stages=240,inner=112):
    x,e,w,o,L,spec=state
    original=x.copy()
    job=init(p,x,e,w,L)
    n=int(job.active.sum())
    counts=np.unique(np.rint(np.geomspace(8,n,stages)).astype(int))
    base=job.nu-n
    for i,c in enumerate(counts):
        guard(t)
        job.lock(base+int(c),i+1)
        th,_=job.split(job.x)
        th[~job.active]=(th[~job.active]/STEP).round().clamp(-32,31)*STEP
        job.solve(inner)
        if i%10==8:job.polish(3,96)
        if i%20==0:
            job.checkpoint('shl_'+key,i)
            log('shl',key=key,stage=i,mha=job.anchor(),**stats())
    y,w,o,row=relax(p,job,20,104)
    x=x.copy()
    x[N:]=snap(y)
    H=hamiltonian(p,decode(y,e).reshape(*w.shape[:2],N),w,o)
    # Descend on the distinct one-body addresses, protecting all prior words.
    mask=np.tile(locked(L),(N,1))
    for _ in range(60):
        remain=np.flatnonzero(~mask)
        if not len(remain):break
        v=decode(x[:N],e)
        _,_,_,vals,_=co.matched(H,v)
        _,amp=co.chart_gradient(x[:N],e,np.zeros_like(v))
        score=np.abs(vals[:,None]*amp).ravel()
        pick=remain[score[remain].argsort()[::-1][:max(24,int(.12*len(remain)))]]
        mask.flat[pick]=True
        x[:N].flat[pick]=snap(x[:N].flat[pick])
        x[:N],_=fit_one(H,x[:N],e,mask,steps=32)
    assert mask.all() and np.array_equal(x[:,locked(L)],original[:,locked(L)])
    audit(x,range(15),spec)
    q=words(x)
    q[:N],_,_=co.polish_one(H,q[:N],e,rounds=8,protected=locked(L))
    p.chem.e=e
    tmp=ROOT/'runs'/f'{key}_pre.npz'
    co.store(p.chem,q,w,o,tmp)
    problem=H2ISnapProblem(tmp,dict(base=p.chem.base,g0=p.chem.g0))
    val=problem.eval_exact(problem.o0.ravel())
    off,w,info=optimize_on_gap_manifold(problem,val['lambda_eff']+.005,3.91491205,90,False)
    dst=ROOT/'runs'/f'{key}_end.npz'
    co.store(p.chem,q,w,off.reshape(w.shape[0],-1),dst)
    assert np.array_equal(q[:,locked(L)],words(original)[:,locked(L)])
    audit((q.astype(int)+64)%128-64,range(15),spec)
    save(ROOT/'receipts'/f'{key}_snap.json',dict(metrics=row,snap=info,sha256=sha(dst)))
    return dst
def candidates():
    best={}
    for path in (ROOT/'waves').glob('*_k*.json'):
        rec=json.loads(path.read_text())
        if len(rec['spec'])<7 or rec['e_c']>17.5:continue
        chain=path.stem.rsplit('_k',1)[0]
        if chain not in best or len(rec['spec'])>len(best[chain]['spec']):best[chain]=rec
    return [v['name'] for v in best.values()]
def run_final():
    choices=candidates() if len(sys.argv)==1 else sys.argv[1:]
    if not choices:return
    p=Problem()
    for key in choices:
        import shutil
        out=ROOT/'exports'/f'{key}.npz'
        if out.exists():continue
        state,row=load(key)
        assert row['e_c']<=17.5
        control=len(row['spec'])<7
        log('endgame',key=key,control=control)
        if control:dst=finish_chain(p,key,state,92,48)
        else:dst=finish_chain(p,key,state)
        shutil.copyfile(dst,out.with_suffix('.tmp'))
        out.with_suffix('.tmp').replace(out)
        log('exported',key=key,sha256=sha(out),**stats())
        flush()
if __name__=='__main__':
    try:run_final()
    finally:done(t,'final')

