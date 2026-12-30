# SPDX-License-Identifier: Apache-2.0
"""Isolated Windows CPU research driver. Start only from its own directory."""
from structured82 import *
import omega_cotrain85 as om
from pathlib import Path
import gc
def load(c=42):
    z=dict(np.load(f'submission_base_11_127_{c}.npz'))
    x=inputs()
    x.e=z['tree_edges'];x.q=om.replant(z['angle_words'],x.e,GA)
    assert np.array_equal(x.q,plant(z['angle_words'],x.e,GA))
    x.w=z['W'];x.o=z['H2_I']-x.w.sum(1)
    x.u=decode(x.q,x.e)
    vals=matched(h1(x.u[N:],x.w,x.o),x.u[:N])[3]
    x.H=bank.curvature(x.q,x.e,x.w,vals)
    return x
def order(x,c,n,L,seed=85,sweeps=3):
    key=f'order_{c}_{n}_{L}_{seed}_{sweeps}';path=Path('results/'+key+'.json')
    H=weighted(x,.12)
    if path.exists():
        info=json.loads(path.read_text())
        take=np.array(info['order'])
        q,w=om.carry(x.q,x.e,x.w,GA,take)
        return q,w,H[take],info
    t=time.time()
    sol=om.joint_order(x.q,x.e,x.w,H,GA,n,L,sweeps,seed)
    q=sol['q'];w=sol['W'];take=sol['order']
    assert np.array_equal(q,plant(x.q[take],x.e,GA))
    u=decode(q,x.e);v=x.u[take]
    dist=np.max(abs(u-v*np.sign(np.sum(u*v,1))[:,None]))
    assert dist<1e-13
    info=dict(key=key,order=take.tolist(),proxy=sol['history'].tolist(),cross_bank=int(np.sum(take//16!=np.arange(A)//16)),
              moved_one=int(np.sum(take[:N]!=np.arange(N))),symmetry_error=dist,elapsed=time.time()-t,peak=rss())
    save(path,info)
    print(key,info['proxy'],info['cross_bank'],info['elapsed'],flush=True)
    store_table('tables/'+key+'.npz',q,x.e,w,x.o)
    return q,w,sol['H'],info
def projection(x,c,n,L,m,mode='A',trials=5,seed=85,sweeps=3,rankseed=82):
    q,w,H,info=order(x,c,n,L,seed,sweeps)
    d=n+1;head=75-5*d;P=bank.output_basis(m,rankseed)
    shape=(A,d,5)
    src=q[:,head:].reshape(shape);h=H[:,head:].reshape(shape)
    t=time.time()
    raw=om.project_chain(x.q[:,head:].reshape(shape),weighted(x,.12)[:,head:].reshape(shape),P,L,
                         zero=mode=='B',trials=trials,seed=seed)
    res=om.project_chain(src,h,P,L,zero=mode=='B',trials=trials,seed=seed)
    q[:,head:]=res['words'].reshape(A,-1)
    meta=dict(m=m,L=L,n=n,c=c,mode=mode,seed=seed,rankseed=rankseed,trials=trials,order=info['key'],
              H_before=raw['loss'],H_after=res['loss'],H_two=res['cost'][N:].sum(),H_one=res['cost'][:N].sum(),
              time_project=time.time()-t,peak_projection=rss())
    print('project',meta,flush=True)
    return q,w,x.o,meta
def finish(x,q,w,o,meta,name,rounds=9,its=90):
    h=5*(14-meta['n']);m,L=meta['m'],meta['L'];P=bank.output_basis(m,meta['rankseed'])
    t=time.time()
    q,w,o,fit=stable(x,q,w,o,h,its=its,alpha=.065,frac=.015,eta=2.2e-6,rounds=15)
    print(name,'W',time.time()-t,fit,flush=True)
    trace=[]
    for it in range(rounds):
        q,loc,take=propose(x,q,w,o,h//5,P,.10,False,200 if it<4 else 120)
        w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
        q=polish_one_shared(x,q,w,o,h//5)
        trace.append((loc,take))
    verify(x,q,P,L,meta['n'])
    store_table('tables/'+name+'.npz',q,x.e,w,o)
    meta.update(peak=check(),fit=fit,trace=trace,elapsed_recovery=time.time()-t,pid=os.getpid())
    save('results/'+name+'.json',meta)
    print(name,'recovered',time.time()-t,flush=True)
def verify(x,q,P,L,n):
    om.validate_chain(q[:,5*(14-n):].reshape(A,n+1,5),P,L)
    assert np.array_equal((q>>6)^((q>>5)&1),GA[:,np.arange(75)%5])
    for k in range(15-n,15):
        assert modes(q[:,5*k-5:5*k],q[:,5*k:5*k+5])==(len(P),L)
    assert np.array_equal(plant(plant(q,x.e,GA*0),x.e,GA),q)
if __name__=='__main__':
    files=[]
    for spec in sys.argv[1:]:
        mode,c,n,m,L,trials,rounds=spec.split(',')
        c,n,m,L,trials,rounds=map(int,(c,n,m,L,trials,rounds))
        x=load(c);name=f'{mode}_{c}_{n}_{m}_{L}'
        path='tables/'+name+'.npz'
        if not Path(path).exists():
            q,w,o,meta=projection(x,c,n,L,m,mode,trials)
            finish(x,q,w,o,meta,name,rounds)
        if not Path('receipts/'+name+'.json').exists():files.append(path)
        del x
        gc.collect()
    if files:readback(files)
    check()
