# SPDX-License-Identifier: Apache-2.0
"""Incremental bank and lane labels with frozen earlier Givens pairs.
Run only the best finite projection(s) through the expensive coupled refit.
"""
import guard135
from amber139 import *
from snapfix135 import monotone
from replay135 import check as verify
from project135 import signed,word
from table import audit
import gc
def parameters(q,e,w,o,p):
    grid=Grid(p,signed(q[N:]),w,e)
    g,h=costs(grid,q[:N],o)
    del grid
    flush()
    return g,h
def projection(p,q,e,w,o,g,h,frozen,j,m,seed,one):
    # Reordering uses commuting rotations, never moving earlier endpoints.
    assert not frozen[5*j-5:5*j+5].any()
    prev,ed=q,e
    q,e,g,h=arrange(q,e,g,h,{j:m},seed,4600,one,1.,frozen=frozen)
    assert np.array_equal(e[frozen],ed[frozen])
    C=cost(q,g,h,.05)*float(4e6*STEP**2)
    C[:N]*=one
    c=Part(j-1,j+1,m,seed,C,True)
    if not frozen.any():
        ix=match([c],q,w.shape[1],seed,rounds=6,tries=3)
    else:
        ix=rngs(len(q))
        rng=np.random.default_rng(seed)
        c.seed(q,ix,rng)
        for _ in range(3):c.retag(ix,rng)
    source=cpu(ix)
    out=q[source].copy()
    out[:,c.sl],price=c.trace(ix,40)
    neww=w.reshape(-1,w.shape[-1])[source[N:]-N].reshape(w.shape)
    assert np.array_equal(out[:,frozen],prev[:,frozen])
    assert np.array_equal((source[N:]-N)//w.shape[1],np.arange(len(source)-N)//w.shape[1])
    codec.check(out,{j:m})
    # Screen physical residual changes before spending the full budget.
    raw=re.rawmodel(e)
    r=re.screen(raw,out,e,neww,o)
    log('trellis_project',edge=j,m=m,seed=seed,one=one,two_proxy=float(price[N:].sum()),one_proxy=float(price[:N].sum()/one),**r,**stats())
    score=r['e2_mHa']**2+.023*max(0.,r['e1_mHa']**2-380.)
    return score,seed,out,e,neww,dict(seed=seed,one=one,index=source.tolist(),P=c.P.tolist(),low=cpu(c.lo[0]).tolist(),high=cpu(c.hi[0]).tolist(),projection=r)
def fit(p,tag,q,e,w,o,layout,info):
    locked=mask(layout)
    fixed=q[:,locked].copy()
    raw=re.rawmodel(e)
    grid=Grid(p,signed(q[N:]),w,e)
    grid.canonical=True
    grid.mid=t.zeros_like(grid.q)
    grid.forbid[:,gpu(locked,t.bool)]=True
    history=[]
    # Interleave W updates with discrete angle sweeps and check descent.
    for i,n in enumerate([8,5,5,5]):
        grid.refit(5,.50 if i==0 else .82)
        done=0
        for k in range(n):
            num,gain=grid.sweep(k%2==1)
            history.append([int(num),float(gain)])
            done=0 if num else done+1
            if done==2:break
    grid.refit(8,.95)
    q[N:]=word(np.rint(cpu(grid.q)).astype(int))
    w=cpu(grid.w)
    del grid
    flush()
    codec.check(q,layout,omit=False)
    hist=[]
    start=re.screen(raw,q,e,w,o)
    log('trellis_grid',name=tag,**start,**stats())
    u=co.decode(q[N:],e).reshape(*w.shape[:2],N)
    recs=[]
    def record(label):
        assert np.array_equal(q[:,locked],fixed)
        r=re.screen(raw,q,e,w,o)
        log('trellis_fit',name=tag,step=label,**r,**stats())
        metric=max(r['e2_mHa'],r['e1_mHa'])
        score=(metric>20 or r['E_gap']<=3.914898 or r['Lambda']<=49, max(0.,metric-20.)+r['e2_mHa']+.2*max(0.,r['lambda_eff']-46.94))
        recs.append((score,q.copy(),w.copy(),o.copy(),label))
        hist.append(dict(step=label,**r))
        return r
    for i,(n,alpha,eta,cut) in enumerate([(380,5.,9e-7,.01968),(460,13.,5e-7,.01984),(520,26.,2e-7,.01988),(480,36.,1.4e-6,.01988)]):
        Y=co.tensor(u,w)
        H=raw.base-co.unpack(o.ravel()@Y)
        q[:N],v=anneal(q[:N],e,H,locked,seed=139+i,n=130 if i==0 else 60)
        if i==0 and v>.0197:o=co.absorb_one(raw,Y,w,o,co.decode(q[:N],e),cut=.0196)
        w,o=co.gap_retract(raw,Y,w,o)
        w,o,st=co.fit(raw,q,w,o,n,alpha,eta,cut)
        r=record('joint'+str(i))
        hist[-1].update(solver=st)
        if i>=1 and r['e2_mHa']>21.5:break
        if i>=1 and max(r['e1_mHa'],r['e2_mHa'])<19.97 and r['lambda_eff']<46.985:break
    if r['e2_mHa']<22 and r['e1_mHa']>19.5:
        q,o,details=monotone(raw,q,e,u,w,o,locked,cycles=2)
        record('snap')
    _,q,w,o,label=min(recs,key=lambda v:v[0])
    path=export(tag,q,e,w,o,'exports')
    save('receipts/'+tag+'.fit.json',dict(name=tag,layout=layout,rank=audit(q)['M16'],selected=label,info=info,sweeps=history,grid=start,hist=hist))
    return path
def step(p,src,layout,j,m,tag):
    name=f'{tag}_b{j}_r{m}'
    if not Path('receipts/'+name+'.raw.json').exists():
        with np.load('exports/'+src+'.npz') as z:
            q,e,w=z['angle_words'],z['tree_edges'],z['W']
            o=z['H2_I']-w.sum(1)
        g,h=parameters(q,e,w,o,p)
        options=[]
        for i,one in enumerate([.08,.04,.16,.064]):
            options.append(projection(p,q,e,w,o,g,h,mask(layout),j,m,13900+13*j+7*i,one))
            flush()
        score,seed,q,e,w,info=min(options,key=lambda v:v[0])
        info['source']=src
        out=fit(p,name,q,e,w,o,{**layout,j:m},info)
        flush()
        verify([out])
    r=json.loads(Path('receipts/'+name+'.raw.json').read_text())
    return name if r['chemistry_pass'] else None
def run(p,src,tag,layout=None):
    compiled()
    if layout is None:layout={}
    for j in [14,12,10,8,6,4,2]:
        if j in layout:continue
        if Path('halt').exists():break
        for m in ([16,20,22] if j>=10 else [20,22]):
            alt=step(p,src,layout,j,m,tag)
            if alt:
                src=alt
                layout[j]=m
                log('promotion',name=src,layout=layout)
                break
        if j not in layout:break
    return src,layout
if __name__=='__main__':
    import guard135
    guard135.start135()
    p=Problem()
    for arg in sys.argv[1:]:
        if arg=='three_fit2':run(p,arg,'flex_three',{10:20,12:20,14:18})
        elif arg=='pair111_fit1':run(p,arg,'flex_pair',{12:20,14:16})
        else:run(p,arg,'flex_'+arg)
    del p
    guard135.release135('trellis')


