# SPDX-License-Identifier: Apache-2.0
"""Conditional block moves and a coupled penalty on both tensor residuals."""
from sweep import *
from discrete import exact_score
def coerror(p,q,w,o,e):
    y=co.tensor(co.decode(q[N:],e),w)
    H=p.chem.base-full(o.ravel()@y)
    return H,ev1(q[:N],e,H)[0]
def improve1(q,e,H,parts,layout,seed=1,rounds=8):
    locked=mask(layout)
    # A branch-dependent anneal on the free prefix followed by trellis steps.
    V=co.decode(q[:N],e)
    init=best=np.linalg.norm(co.matched(H,V)[0])
    rows=q[:N].copy()
    for i in range(rounds):
        v=co.decode(rows,e)
        E,ev,U,vals,idx=co.matched(H,v)
        g,a=co.chart_gradient(rows,e,2*vals[:,None]*(v@E))
        h=(a*vals[:,None])**2
        g=g/STEP
        scale=[1.05,.82,1.,.68,.94][i%5]
        base=cost(rows,g,(h+1e-23)*scale,-1)
        options=[]
        for c in parts:
            if c.terminal:continue
            t0=c.T
            c.T=[z[:N] for z in t0];c.init(base)
            alt=rows.copy();alt[:,c.sl],_=c.trace(rngs(N))
            c.T=t0
            options.append(alt)
        if options:
            trials=np.stack(options)
            P=co.proj(co.decode(trials.reshape(-1,75),e)).reshape(len(options),N,D)
            delta=(P-co.proj(v))*vals[None,:,None]
            scores=2*(delta@pack(E))+(delta**2).sum(-1)
            key=np.argmin(scores,0)
            gain=scores[key,np.arange(N)]
            d=delta[key,np.arange(N)]
            # Keep all interactions of independent rank-one replacements.
            G=d@d.T
            y=rows.copy()
            active=np.ones(N,bool)
            for _ in range(N):
                r=np.where(active,gain,np.inf).argmin()
                if gain[r]>=-1.e-16:break
                y[r]=trials[key[r],r];active[r]=False
                gain+=2*G[r]
            error=ev1(y,e,H)[0]
            if error<best:rows,best=y,error
        rows,best=anneal(rows,e,H,locked,seed+7*i,n=55 if i%4==3 else 0)
    q[:N]=rows
    return init,best
def block(p,q,e,w,o,layout,parts,alpha,i):
    V=co.decode(q[:N],e)
    grid=Grid(p,q[N:],w,e)
    H=p.chem.base-full(o.ravel()@cpu(grid.Y.view(-1,D)))
    E,ev,U,vals,idx=co.matched(H,V)
    one=np.linalg.norm(E)**2
    P1=co.proj(V);matching=co.proj(U.T[idx])
    adj=P1@pack(E)
    mass=(w@o[:,:,None]).reshape(-1,1)
    g,h=costs(grid,q[:N],o)
    ex,amp=co.chart_gradient(q[N:],e,mass*(cpu(grid.u)@(E-(U[:,idx]*adj)@U[:,idx].T)))
    g[N:]+=.5*alpha*ex/STEP
    h[N:]+=.5*alpha*(mass*amp)**2
    rate=[1.11,1.,.83,1.035,.74][i%5]
    # Bound coordinate changes in nearly unobservable subtrees. Their
    # actual finite changes are evaluated below before applying them.
    g=np.clip(g,-h*30,h*30)
    z=cost(q,g,h*rate,-1)
    base=grid.cost+alpha*one
    regions=[]
    for c in parts:
        c.init(z)
        out,_=c.trace(rngs(len(q)),24)
        if c.terminal:out[76:78]=q[76:78,c.sl]
        trial=q[N:].copy()
        trial[:,c.sl]=out[N:]
        regions.append((trial,c.terminal))
    free=np.flatnonzero(~mask(layout))
    if len(free):
        qx=q[N:].copy()
        y=(qx[:,free].astype('i4')+64)%128-64
        a=np.rint(-g[N:,free]/(2*h[N:,free]*rate)).clip(-2,2)
        qx[:,free]=((y+a).clip(-32,31)%128).astype('u1')
        regions.append((qx,False))
    IX=gpu(matching);X=gpu(P1);m=gpu(mass)
    choices=q[N:].copy();gain=np.zeros(len(choices))
    # A terminal plan needs joint decisions on 4-row blocks. Try the entire
    # terminal arm in its own sweep, other iterations edit independent rows.
    ix=[j for j,(x,flag) in enumerate(regions) if flag]
    quadstep=bool(ix) and i%2==1
    if quadstep:regions=[regions[ix[(i//2)%len(ix)]]]
    for trial,term in regions:
        if term and not quadstep:continue
        uu=grid.chart.forward(gpu(trial)*STEP)[0];pp=p.project(uu)
        z1=exact_score(grid.E,grid.P,grid.w,grid.Y,pp.view(*w.shape[:2],1,D),None,None,False)
        d=pp-grid.P.view(-1,D)
        d=(d-(d@IX.T)@X)*m
        score=cpu(z1.flatten()+alpha*(2*(d@gpu(pack(E)))+d.square().sum(-1)))
        if term:
            rows=quads(len(q))
            a=rows[rows[:,0]>=N]-N
            score[a]=score[a].mean(1,keepdims=True)
        take=score<gain
        choices[take]=trial[take];gain[take]=score[take]
    order=np.argsort(gain)
    end=int((gain<-1e-17).sum())
    keep=0
    after=base
    while end:
        take=gain<=gain[order[end-1]]
        test=q[N:].copy();test[take]=choices[take]
        grid.q=gpu(test);grid.refresh()
        ht=p.chem.base-full(o.ravel()@cpu(grid.Y.view(-1,D)))
        new=grid.cost+alpha*np.linalg.norm(co.matched(ht,V)[0])**2
        if new<base-1e-16:
            after=new
            q[N:]=test;keep=int(take.sum())
            break
        end//=2
    return q,keep,(base-after)*1e6
def fix(p,tag,suffix,name,count=9,st=4,base=None,first=0):
    q,e,w,o,layout,omit,parts=opened(p,tag,suffix)
    if base:q,e,w,o=read(base)
    x=re.rawmodel(e)
    check(q,layout,omit)
    if first:
        w,o,st0=co.fit(x,q,w,o,280,.001,8e-7,.20)
    for it in range(count):
        H,err=coerror(p,q,w,o,e)
        b,a=improve1(q,e,H,parts,layout,seed=311+it,rounds=4 if it else 8)
        alpha=.12 if a>.028 else .057 if a>.023 else .017 if a>.0203 else .004 if a>.0197 else .0007
        if it%4==2:alpha*=.2
        q,n,d=block(p,q,e,w,o,layout,parts,alpha,it)
        check(q,layout,omit)
        if it in (2,6) and a>.020:
            y=co.tensor(co.decode(q[N:],e),w)
            o=co.absorb_one(x,y,w,o,co.decode(q[:N],e),cut=.0196)
            w,o=co.gap_retract(x,y,w,o)
        log('jedit',name=name,i=it,n=n,d=d,alpha=alpha,prev=b*1000,one=a*1000,**re.screen(x,q,e,w,o))
        if (it>=5 and a<.0193 and n<3) or Path('halt').exists():break
    del parts
    flush()
    return tune(name,q,e,w,o,layout,omit,st)
def main(p,args):
    for arg in args:
        t0=arg.split(',')
        if arg=='base':baseline(p,'four')
        else:fix(p,*t0[:3],*map(int,t0[3:5]),*t0[5:])
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:compiled();main(Problem(),sys.argv[1:])
    finally:finish()
