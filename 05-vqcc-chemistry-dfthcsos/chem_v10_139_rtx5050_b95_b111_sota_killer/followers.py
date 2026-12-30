# Modified for #113 portable execution. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""M16 suffix coding via disjoint signed pair trellises and row assignment.
An address-only syndrome G[h] xor L[l] disappears from mixed rank at M16.
"""
from discrete import *
import coupled as co
import recover as re
import codes
from table import audit,gauge,export
from scipy.optimize import linear_sum_assignment
def costs(grid,one,o):
    q,w=grid.q,grid.w
    u=grid.u
    Y=grid.Y
    r,b,c=w.shape
    gp=w@(Y.view(-1,D)@grid.E).view_as(Y)
    gu=2*((gp*grid.p.s).index_select(-1,grid.p.sym.flatten()).view(-1,N,N)@u[:,:,None])
    g=grid.chart.backward(gu.squeeze(-1),grid.aux)
    s=stiffness(q*STEP,w,grid.ed,u,grid.aux[0])
    h=((w@(Y@Y.mT))*w).sum(-1).view(-1,1)*grid.aux[0].square()
    h=.5*h+.125*s
    H=grid.p.chem.base-full(o.ravel()@cpu(Y.view(-1,D)))
    V=co.decode(one,grid.ed)
    err,ev,v,vals,order=co.matched(H,V)
    g1,amp=co.chart_gradient(one,grid.ed,2*vals[:,None]*(V@err))
    h1=(amp*vals[:,None])**2
    return np.vstack([2*g1,cpu(g)])/STEP,np.maximum(np.vstack([2*h1,cpu(h)]),1.e-24)
def reorder(q,e,g,h):
    # A dependency exists on the most recent use of the parent wire.
    last={}
    par=[]
    for j,(p,c) in enumerate(e):
        par.append(last.get(p,-1))
        last[p]=last[c]=j
    strength=h/(1+(h/1e-6)**.45)
    v=strength[N:].sum(0)
    v=v/v.sum()+.26*strength[:N].sum(0)/strength[:N].sum()
    order=[]
    while len(order)<75:
        eligible=[i for i in range(75) if i not in order and (par[i]<0 or par[i] in order)]
        order.append(max(eligible,key=lambda i:v[i]))
    # Confirm that the reordered disjoint rotations commute.
    assert np.max(abs(co.decode(q,e)-co.decode(q[:,order],e[order])))<1e-12
    return q[:,order].copy(),e[order],g[:,order],h[:,order]
def labels(price,ix,k,rng):
    # Alternating minimization over the common low truth table and
    # per-bank high truth table. The tail has no phantom observations.
    S=1<<k
    z=np.arange(S)
    n=len(ix)
    low=rng.integers(0,S,size=16)
    high=np.zeros((n+15)//16,int)
    for it in range(3):
        part=np.zeros((len(high),S))
        for l in range(16):
            rows=ix[l::16]
            part[:len(rows)]+=price[rows][:,z^low[l]]
        high=part.argmin(1)
        if it==2:break
        part=np.zeros((16,S))
        for j,y in enumerate(high):
            rows=ix[j*16:j*16+16]
            part[:len(rows)]+=price[rows][:,z^y]
        low=part.argmin(1)
        low^=low[0].copy()
    return (np.repeat(high,16)[:n]^np.resize(low,n)).astype('u2')
def plan(q,e,w,g,h,layout,seed):
    rng=np.random.default_rng(seed)
    n=len(q)
    r,b,c=w.shape
    ix=np.arange(n)
    blocks=[slice(0,76)]+[slice(76+i*b,76+(i+1)*b) for i in range(r)]
    assert all(x>0 and x-1 not in layout for x in layout)
    plans=[]
    prices=[]
    for j,m in layout.items():
        k=30-m
        lanes=slice((j-1)*5,(j+1)*5)
        P=codes.masks(k,seed+7*j)
        price=codes.solve(q[:,lanes],g[:,lanes],h[:,lanes],P,k,radius=14,floor=.08)
        if k>=13:price=price.astype('f4')
        prices.append(price)
        plans.append((k,P,lanes))
    best=None
    for it in range(5):
        T=[labels(price,ix,k,rng) for (k,_,_),price in zip(plans,prices)]
        score=0.
        for block in blocks:
            slot=np.arange(n)[block]
            A=sum(price[block][:,y[block]] for price,y in zip(prices,T))
            dest=linear_sum_assignment(A.T)[1]
            ix[block]=slot[dest]
            score+=A[dest,np.arange(len(dest))].sum()
        if best is None or score<best[0]:best=score,ix.copy(),T
    score,ix,T=best
    out=q[ix].copy()
    for (k,P,sl),y in zip(plans,T):
        out[:,sl],cost=codes.solve(q[ix,sl],g[ix,sl],h[ix,sl],P,k,y,radius=14,floor=.08)
    w2=w.reshape(-1,c)[ix[N:]-N].reshape(w.shape)
    ranks=audit(out)
    assert all(ranks['M16'][j]<=m for j,m in layout.items())
    log('trellis',seed=seed,layout=layout,rank=ranks['M16'],proxy=float(score*STEP**2*4e6))
    return out,w2
def encode(p,base,name,layout,seed=5106):
    with np.load(ROOT/'checks'/base) as z:
        q,w,e=z['angle_words'],z['W'],z['tree_edges']
        o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e)
    assert re.strict(len(w),re.screen(raw,q,e,w,o))
    q=gauge(q,e)
    grid=Grid(p,q[N:],w,e)
    g,h=costs(grid,q[:N],o)
    del grid
    q,e,g,h=reorder(q,e,g,h)
    raw.e=e
    q,w=plan(q,e,w,g,h,layout,seed)
    log('projected',tag=name,**re.screen(raw,q,e,w,o))
    grid=Grid(p,q[N:],w,e)
    grid.canonical=True
    grid.forbid.fill_(False)
    for j in layout:grid.forbid[:,5*(j-1):5*(j+1)]=True
    # An edit is legal only if its carrier remains fixed. Reproject
    # free columns by the sign recurrence, and recheck all syndromes.
    for i in range(3):
        grid.refit(3,.3)
        for k in range(4):grid.sweep(k%2==1)
    trial=gauge((np.rint(cpu(grid.q))%128).astype('u1'),e)
    Q=q.copy()
    Q[N:]=trial
    if all(audit(Q)['M16'][j]<=m for j,m in layout.items()):
        q=Q
        w=cpu(grid.w)
    del grid
    y=co.tensor(co.decode(q[N:],e),w)
    w,o=co.gap_retract(raw,y,w,o)
    w,o=rotate(w,o,120)
    mask=np.zeros(75,bool)
    for j in layout:mask[5*(j-1):5*(j+1)]=True
    H=raw.base-full(o.ravel()@co.tensor(co.decode(q[N:],e),w))
    q[:N],rows,err=co.polish_one(H,q[:N],e,rounds=11,protected=mask)
    y=co.tensor(co.decode(q[N:],e),w)
    if err>.01945:
        o=co.absorb_one(raw,y,w,o,rows,cut=.01945)
        w,o=co.gap_retract(raw,y,w,o)
    ranks=audit(q)
    assert all(ranks['M16'][j]<=m for j,m in layout.items())
    log('repair',tag=name,**re.screen(raw,q,e,w,o))
    return re.tune(raw,q,w,o,name,cut=.01965,compressed=True)
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:
        p=Problem()
        for arg in sys.argv[1:]:
            src,name,layout=arg.split(',')
            encode(p,src,name,{int(j):int(m) for j,m in (pair.split('-') for pair in layout.split('+'))})
    finally:finish()


