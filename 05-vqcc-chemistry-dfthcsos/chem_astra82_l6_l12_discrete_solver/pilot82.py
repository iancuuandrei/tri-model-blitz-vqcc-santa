# SPDX-License-Identifier: Apache-2.0
"""Matched k14. Compare each discrete assignment after identical conditional refit."""
from score82 import *
import bank_solver82 as bank
from refit82 import exact_refit,rotate,target,matched,unpack,gap_retract
from scipy.optimize import linear_sum_assignment
from types import SimpleNamespace
from v7_tools80 import modes
BASELINE=list((m,L) for L,ms in [(15,[24,22,18,16]),(12,[24,22,18,16]),(10,[24,22]),(8,[24,22]),(6,[30,24,22])] for m in ms)
def inputs():
    z=dict(np.load('tables/gauge.npz'))
    w=z['W'];o=z['H2_I']-w.sum(1)
    q=z['angle_words'];e=z['tree_edges'];u=decode(q,e)
    vals=matched(h1(u[N:],w,o),u[:N])[3]
    H=bank.curvature(q,e,w,vals)
    s,b=shifts();meta=np.load('cache/meta.npz')
    return SimpleNamespace(w=w,o=o,q=q,e=e,H=H,base=base_h(),g0=ref.UPPER_ENERGY-meta['ecore'].item()+113*b,
                           M=np.load('cache/M.npy',mmap_mode='r'),u=u)
def assign(price):
    """Minimize each rho's bill for fixed bank labels, including straddling banks."""
    order=np.arange(A)
    for st,n in [(0,N)]+[(N+127*i,127) for i in range(11)]:
        sl=slice(st,st+n)
        order[sl]=st+linear_sum_assignment(price[sl,sl].T)[1]
    return order
def assign_tags(price,labels):
    order=np.arange(A)
    for st,n in [(0,N)]+[(N+127*i,127) for i in range(11)]:
        sl=slice(st,st+n)
        order[sl]=st+linear_sum_assignment(price[sl][:,labels[sl]].T)[1]
    return order

def fit15(x,P,rounds=8):
    """Exact over c, V per bank for fixed F (L=15), P and order.
    Alternate this solve with Hungarian nearest-bank assignment.
    """
    s=1<<(30-len(P))
    p=x.q[:,65:70];q=x.q[:,70:]
    # This tree has 10 terminal rotations with disjoint endpoints.
    assert len(np.unique(x.e[65:]))==20
    h=x.H[:,70:]
    tags=bank.syndrome(p,P)
    price=np.empty((A,s),'f8')
    for st in range(0,A,128):
        sl=slice(st,st+128)
        v,_=bank.prices(bank.angle_costs(bank.signed(q[sl]),h[sl]),P,False)
        price[sl]=np.take_along_axis(v,np.arange(s)^tags[sl,None],axis=1)
    wts=np.ones(A)
    a=np.arange(A);order=a.copy();first=None;bill=[]
    for it in range(rounds+1):
        lab=np.empty(A,'i4')
        for st in range(0,A,16):
            sl=slice(st,st+16)
            lab[sl]=price[order[sl]].sum(0).argmin()
        if first is None:first=price[a,lab].sum()
        bill.append(price[order,lab].sum())
        if it==rounds:break
        take=assign_tags(price,lab)
        if np.array_equal(take,order):break
        order=take
    # Backtrack only the winning syndrome using the same full alphabet.
    v=np.empty(A,'u4')
    for st in range(0,A,128):
        sl=slice(st,st+128);t=order[sl]
        _,d=bank.prices(bank.angle_costs(bank.signed(q[t]),h[t]),P)
        v[sl]=d[np.arange(len(t)),lab[sl]^tags[t]]
    qnew=bank.physical(bank.unpack5(v),p)
    assert np.isclose((h[order]*(bank.signed(qnew)-bank.signed(q[order]))**2).sum(),bill[-1],rtol=1.e-10,atol=1.e-20)
    return dict(order=order,words=qnew,before=first,loss=bill[-1])
def project(x,m,L,steps=256,seed=82):
    P=bank.output_basis(m,seed)
    if L==15:r=fit15(x,P)
    else:r=bank.fit(x.q[:,65:70],x.q[:,70:],x.H[:,70:],P=P,L=L,steps=steps,seed=seed)
    order=r['order']
    assert np.array_equal(np.sort(order),np.arange(A))
    assert np.all(order[:N]<N) and np.all((order[N:]-N)//127==np.arange(A-N)//127)
    q=plant(x.q[order],x.e,GA)
    assert np.array_equal(q[:,65:]&63,x.q[order,65:]&63)
    q[:,70:]=r['words']
    delta=bank.pack5(q[:,65:70]^q[:,70:])
    c,V=bank.materialize(delta,P,L)
    w=x.w.reshape(A-N,-1)[order[N:]-N].reshape(x.w.shape)
    mm,ll=modes(q[:,65:70],q[:,70:])
    assert (mm,ll)==(m,L),(mm,ll,m,L)
    err=x.H[order,70:]*(bank.signed(q[:,70:])-bank.signed(x.q[order,70:]))**2
    assert np.isclose(err.sum(),r['loss'],rtol=1.e-10,atol=1.e-18)
    return q,w,dict(m=m,L=L,seed=seed,steps=steps if L!=15 else 8,before=r['before'],after=r['loss'],
         one_penalty=err[:N].sum(),two_penalty=err[N:].sum(),permuted=(order!=np.arange(A)).sum(),
         perm=order,P=P,c=c,V=V)
def reshape_meta(info):
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in info.items()}
def basic_refit(x,q,w,o,sweeps=5):
    u=decode(q,x.e);rows=u[:N];u=u[N:]
    z=exact_refit(u,w,x.M,sweeps)
    y=tensor(u,z)
    z,o,details=target(x,y,z,o,rows,46.936,cut=.01945)
    z,o=rotate(z,o,iters=110)
    return z,o,details
def run(x,m,L,steps=256):
    t=time.time();name=f's_{m}_{L}'
    q,w,info=project(x,m,L,steps)
    print(name,'project',time.time()-t,info['before'],info['after'],info['two_penalty'],flush=True)
    t0=time.time();wf,o,meta=basic_refit(x,q,w,x.o)
    save('results/'+name+'.json',dict(**reshape_meta(info),fit=meta,project_s=t0-t,refit_s=time.time()-t0,peak=rss()))
    store_table('tables/'+name+'.npz',q,x.e,wf,o)
    print(name,'refit',time.time()-t0,meta,check(),flush=True)
if __name__=='__main__':
    x=inputs()
    for spec in sys.argv[1:]:
        if spec=='all':
            for m,L in BASELINE:
                if not Path(f'tables/s_{m}_{L}.npz').exists():run(x,m,L)
        else:run(x,*map(int,spec.split(',')))
