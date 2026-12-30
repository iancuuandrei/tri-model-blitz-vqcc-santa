# SPDX-License-Identifier: Apache-2.0
"""Continue k2 and k3 on free angles only. Save candidate states with immutable pair words."""
from prefix132 import *
def extend(p,k):
    src=f'T24_k{k}'
    state,orig=load(src)
    x,e,w,o,L,spec=state
    stop=min(L)*5
    H0=hamiltonian(p,decode(x[N:],e).reshape(*w.shape[:2],N),w,o)
    job=init(p,x,e,w,L)
    started=clock()
    t1,t2={2:(15.,15.8),3:(17.,17.5)}[k]
    def rank(d1,d2):
        return d2+.15*max(0.,d1-(t1-2))+max(0.,d1-t1)
    best=rank(orig['e1_partial'],orig['e_c'])
    winner=None
    progress=[]
    for i in range(3):
        guard(t)
        job.polish(32,128)
        job.solve(80)
        y,wt=job.state()
        z=x.copy()
        z[N:]=y/STEP
        z[:,stop:]=integer(z[:,stop:])
        z,ck=rephase(z,e,stop)
        assert np.array_equal(z[:,stop:],x[:,stop:])
        u=decode(z[N:],e).reshape(*w.shape[:2],N)
        wt=covariance(u,wt,w.shape[-1],p.target,10)
        wc,oc,_=p.chem.correct(u,wt,iterations=600,spin=65)
        wc,oc=co.gap_retract(p.chem,tensor(u,wc),wc,oc)
        v,wf,of,met=carry(p,x[:N],e,stop,u,wc,oc,H0)
        e20=p.error(gpu(u),gpu(wc))
        _,H=co.summary(p.chem,tensor(u,wc),wc,oc)
        v0,e10=refine(H,v,e,stop,260)
        if rank(e10,e20)<rank(met['e1'],met['e2']):
            v,wf,of=v0,wc,oc
            met.update(e1=e10,e2=e20,**co.summary(p.chem,tensor(u,wc),wc,oc)[0])
        z[:N]=v
        assert np.array_equal(z[:,stop:],x[:,stop:])
        merit=rank(met['e1'],met['e2'])
        row=dict(**met,**ck,key=src,seconds=clock()-started,lm=job.lm,block=i+1,merit=merit,**stats())
        progress.append(row)
        save(f'receipts/{src}_extended.json',progress)
        log('extension',**row)
        f=ROOT/'runs'/f'{src}_extension{i+1}.npz'
        fine4.write_state(f,x=z,edges=e,W=wf,H2_I=of,locked=L,spec=json.dumps(spec),record=json.dumps(row))
        if merit<best:
            best=merit
            winner=(z,e,wf,of,L,spec),row
        if met['e2']<=t2 and met['e1']<=t1:break
    del job
    flush()
    if winner is not None:
        improved,detail=winner
        name=f'D{k}4_k{k}'
        # New branch shares every previous pair of the base wave.
        for j in range(k):
            state,rec=load('T24_k'+str(j))
            persist(f'D{k}4_k{j}',state,dict(rec,shared_anchor=rec['name']))
        row=orig.copy()
        row.update(extended_from=src,additional_lm=detail['lm'],e_c=detail['e2'],e1_partial=detail['e1'],Lambda=detail['Lambda'],E_gap=detail['E_gap'],lambda_eff=detail['lambda_eff'],extension_time=detail['seconds'])
        persist(name,improved,row)
def main():
    p=Problem()
    for k in (2,3):
        if not (ROOT/'waves'/f'D{k}4_k{k}.npz').exists():extend(p,k)
if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
        failed=True
    else:failed=False
    done(t,'extend133')
    if failed:raise SystemExit(1)
