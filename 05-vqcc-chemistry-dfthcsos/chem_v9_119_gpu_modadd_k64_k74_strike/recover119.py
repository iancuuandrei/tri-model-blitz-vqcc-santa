# SPDX-License-Identifier: Apache-2.0
"""Branch-aware recovery for the #100 carrier frame."""
from fallback import *
def local(p,q,e,w,o,seed,layout=N1):
    # First get the best improvements at fixed W, across all free columns,
    # then accept updates in a true H1 eigenbasis, with a coupled budget.
    x=re.rawmodel(e)
    z=Grid(p,q[N:],w,e)
    z.forbid[:,gpu(mask(layout),t.bool)]=True
    z.canonical=True
    z.carrier119=gpu(carrier(q)[N:])
    y=cpu(z.Y.view(-1,D))
    H=x.base-full(o.ravel()@y)
    locked=mask(layout)
    q=q.copy()
    q[:N],e1=anneal(q[:N],e,H,locked,seed,65)
    sub,score,_=z.propose(False)
    order=np.argsort(cpu(score))
    order=order[cpu(score)[order]<-1e-17]
    proposal=q.copy()
    proposal[N:]=(cpu(sub).round().astype(int)%128).astype('u1')
    pp=co.proj(co.decode(proposal[N:],e))-co.proj(co.decode(q[N:],e))
    z0=pack(H)
    mass=(w@o[:,:,None]).reshape(-1,1)
    effects=pp*mass
    one=co.decode(q[:N],e)
    keep=[]
    base=e1*1e3
    for i in order:
        hp=z0-effects[i]
        val=np.linalg.norm(co.matched(full(hp),one)[0])*1000
        if val<=max(19.88,base+min(.0006,-float(cpu(score[i]))*2e5)):
            z0=hp
            keep.append(i)
            base=val
    q[np.array(keep,dtype=int)+N]=proposal[np.array(keep,dtype=int)+N]
    assert np.array_equal(carrier(q),carrier(proposal))
    log('branch_safe',choices=len(order),kept=len(keep),e1before=e1*1000,e1after=base)
    return q
def main():
    gate()
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    p=Problem()
    q,e,w,o=load_file(Path('checks/fixed100_1.npz'))
    x=re.rawmodel(e)
    # Restore a lower cost on the error at the available normalization margin.
    m,w,o=fit('trade100',x,q,w,o,N1,[(480,14.,2.8e-7,.019901),(520,26.,3.4e-7,.019928)])
    base=(q.copy(),w.copy(),o.copy())
    if green(m):return
    for i in range(3):
        orig=q.copy(),w.copy(),o.copy()
        layout={j:v for j,v in N1.items() if j>=min(4+i,6)}
        q=local(p,q,e,w,o,7119+i,layout)
        record(f'safe{i}_edit',x,q,w,o,layout)
        m1,w1,o1=fit(f'safe{i}',x,q,w,o,layout,[(280,9.,3.5e-7,.01983),(410,22.,6.5e-7,.01991),(380,25.,1.4e-6,.01991)])
        if price(m1)<price(m) or green(m1):
            m,w,o=m1,w1,o1
        else:q,w,o=orig
        if green(m):break
        if i==1:q,w,o=base
    flush()
if __name__=='__main__':
    start()
    try:main()
    finally:finish()


