# SPDX-License-Identifier: Apache-2.0
"""Direct one-bit shared suffix with guarded one-body annealing."""
from followers import *
import shared_residue as sr
import onebody_residue as ob
def shared(p,base,name,count=20):
    with np.load(Path('checks')/base) as z:
        q,w,e=z['angle_words'],z['W'],z['tree_edges']
        o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e)
    before=re.screen(raw,q,e,w,o)
    assert re.strict(len(w),before)
    q=gauge(q,e)
    grid=Grid(p,q[N:],w,e)
    g,h=costs(grid,q[:N],o)
    del grid
    lev=sr.plan(count)
    assert 20<=count<=30 and max(lev)==1
    # Fixed integers vary only if a relation requires a new parity.
    x=((q.astype(int)+64)%128-64)-np.clip(.5*g/h,-.48,.48)
    init=sr.suffix_order(e,(h/(1+(h/1e-6)**.53)).sum(0))
    parent=sr._requirements(e)
    def trial(ix):
        z,res,loss=sr.fit(x[:,ix],h[:,ix],0,lev)
        cost=loss.sum()-(h[:,ix]*(x[:,ix]-np.rint(x[:,ix]))**2).sum()
        return cost,z.astype('u1')
    order=init.copy()
    best,Q=trial(order)
    rng=np.random.default_rng(550+count)
    for it in range(90):
        a,b=rng.choice(np.arange(75-count-10,75),2,replace=False)
        z=order.copy()
        z[a],z[b]=order[b],order[a]
        pos=np.argsort(z)
        if not (pos[parent[parent>=0]]<pos[parent>=0]).all():continue
        loss,out=trial(z)
        if loss<best:order,best,Q=z,loss,out
    e=raw.e=e[order]
    carrier=np.zeros((N,5),int)
    H=raw.base-full(o.ravel()@co.tensor(co.decode(Q[N:],e),w))
    one=Q[:N]
    val=ob.evaluate(one,e,H)[0]
    for j,temp in enumerate((0.,2.8e-7,1.05e-7)):
        z,_,_=ob.anneal(one,e,carrier,lev,H,220 if j else 35,28,temp,.008*temp,360+j)
        z,v,_=ob.anneal(z,e,carrier,lev,H,45,62,seed=40+j)
        if v<val:one,val=z.astype('u1'),v
    Q[:N]=one
    sr.check(Q,lev,np.zeros((len(Q),5),int))
    m=re.screen(raw,Q,e,w,o)
    log('residue_check',tag=name,count=count,**m)
    if m['e1_mHa']>19.95:return
    grid=Grid(p,Q[N:],w,e)
    grid.canonical=True
    grid.forbid[:,75-count-5:]=True
    for j in range(3):
        grid.refit(4,.3)
        for k in range(3):grid.sweep(k%2==0)
    Q[N:]=(np.rint(cpu(grid.q))%128).astype('u1')
    w=cpu(grid.w)
    sr.check(Q,lev,np.zeros((len(Q),5),int))
    y=co.tensor(co.decode(Q[N:],e),w)
    w,o=co.gap_retract(raw,y,w,o)
    w,o=rotate(w,o,120)
    H=raw.base-full(o.ravel()@co.tensor(co.decode(Q[N:],e),w))
    z,l,_=ob.anneal(Q[:N],e,carrier,lev,H,70,80,seed=920)
    if l<ob.evaluate(Q[:N],e,H)[0]:Q[:N]=z.astype('u1')
    log('residue_rank',tag=name,**audit(Q))
    return re.tune(raw,Q,w,o,name,cut=.0196,compressed=True)
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:
        p=Problem()
        for arg in sys.argv[1:]:
            base,name,cnt=arg.split(',')
            shared(p,base,name,int(cnt))
    finally:finish()

