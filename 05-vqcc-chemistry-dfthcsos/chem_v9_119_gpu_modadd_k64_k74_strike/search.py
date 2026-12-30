# SPDX-License-Identifier: Apache-2.0
# #119 represent the full sign-carrier domain in native moves.
"""Search with coupled updates, constrained annealing, and rank checks."""
from codec import *
from v9_lock import Lock
from onebody_residue import evaluate as ev1
from orientation import frame
import codec
BASE=ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'exports'
def read(tag='margin'):
    path=BASE/('15_95_29_'+tag+'.npz') if tag in ('margin','compressed') else ROOT/'checks'/(tag+'.npz')
    with np.load(path) as a:
        w=a['W']
        return a['angle_words'],a['tree_edges'],w,a['H2_I']-w.sum(1)
def mask(layout):
    v=np.zeros(75,bool)
    for j in layout:v[(j-1)*5:j*5+5]=True
    return v
def anneal(q,e,H,locked,seed=111,n=100):
    def run(q,temp,rounds,moves,seed):
        a=np.ascontiguousarray((q.astype(int)+32)%128-32,'i4')
        b=np.ascontiguousarray(e,'i4')
        d=np.ascontiguousarray(-locked.astype(int),'i4')
        old,ev,_=ev1(q,e,H)
        V=np.ascontiguousarray(ev,'f8');HH=np.ascontiguousarray(H,'f8')
        LOCAL.anneal(ptr(a),ptr(b),ptr(d),ptr(V),ptr(HH),rounds,moves,ct.c_double(temp),ct.c_double(temp*.008),ct.c_uint64(seed),7)
        z=(a%128).astype('u1')
        assert np.array_equal(q[:,locked],z[:,locked])
        loss=ev1(z,e,H)[0]
        if not temp and loss>old:return q,old
        return z,loss
    y,best=run(q,0.,20,150,seed)
    if n:
        for i,temp in enumerate((2.2e-7,5.e-8)):
            z,_=run(y,temp,n,70,seed+i)
            z,v=run(z,0.,32,160,seed+i+23)
            if v<best:y,best=z,v
    return y,best
def audit_trial(name,raw,q,w,o,layout,omit,step='start'):
    e=raw.e
    check(q,layout,omit)
    rec=re.screen(raw,q,e,w,o)
    path=export(name+'_'+step,q,e,w,o)
    log('fit111',name=path.stem,ok=passed(rec),**rec)
    return rec
def passed(rec):
    return max(rec['e1_mHa'],rec['e2_mHa'])<=19.96 and rec['lambda_eff']<=46.94 and rec['E_gap']>3.914898 and rec['Lambda']>49
def tune(name,q,e,w,o,layout,omit=True,limit=4,cold=False):
    x=re.rawmodel(e)
    locked=mask(layout)
    if cold:
        y=co.tensor(co.decode(q[N:],e),w)
        d=density(x.base,lambda z:(y@z)@y,x.d,n=1000)
        o=co.soften(x,y,-(y@d).reshape(len(w),-1),.093)
    best=None
    for j,(count,alpha,eta,cut) in enumerate([(330,4.,8e-7,.01971),(450,14.,8e-7,.019865),(500,30.,1.7e-6,.019886),(530,40.,3.4e-6,.019895),(550,55.,6e-6,.019875)][:limit]):
        y=co.tensor(co.decode(q[N:],e),w)
        H=x.base-full(o.ravel()@y)
        q[:N],err=anneal(q[:N],e,H,locked,j+111,130 if j==0 else 42)
        if j==0 and err>.0196:
            o=co.absorb_one(x,y,w,o,co.decode(q[:N],e),cut=.0196)
        w,o=co.gap_retract(x,y,w,o)
        if j==0:
            w,o=rotate(w,o,100)
            audit_trial(name,x,q,w,o,layout,omit)
        w,o,st=co.fit(x,q,w,o,count,alpha,eta,cut)
        m=audit_trial(name,x,q,w,o,layout,omit,str(j))
        if best is None or loss(m)<loss(best[0]):best=(m,q.copy(),w.copy(),o.copy())
        if passed(m) or (m['e2_mHa']>21.2 and j>=1):break
    return best
def loss(m):return max(0.,m['e1_mHa']-19.96)+max(0.,m['e2_mHa']-19.96)+7*max(0.,m['lambda_eff']-46.94)+m['e2_mHa']*.001
def refresh(p,q,e,w,o,parts,layout,omit=True,gain=.93,first=False,alpha=0):
    grid=Grid(p,q[N:],w,e)
    g,h=costs(grid,q[:N],o)
    # Native costs are for .25 e2^2 and e1^2. Always rescore changes exactly.
    h*=gain
    if alpha:
        V=co.decode(q[:N],e)
        H=p.chem.base-full(o.ravel()@cpu(grid.Y.view(-1,D)))
        E,v,U,vals,idx=co.matched(H,V)
        adj=np.empty_like(v);adj[idx]=co.proj(V)@pack(E)
        mass=(w@o[:,:,None]).reshape(-1,1)
        ex,amp=co.chart_gradient(q[N:],e,mass*(cpu(grid.u)@(E-(U*adj)@U.T)))
        g[N:]+=alpha*ex/STEP
        h[N:]+=.5*alpha*(mass*amp)**2
    z=cost(q,g,h,-1)
    ix=rngs(len(q))
    out=q.copy()
    for c in parts:
        c.init(z)
        out[:,c.sl],val=c.trace(ix,24)
        # Do not split a four-row parity check across independently accepted sectors.
        if c.terminal:out[[68,69,76,77],c.sl]=q[[68,69,76,77],c.sl]
    check(out,layout,omit)
    before=grid.cost
    H=p.chem.base-full(o.ravel()@cpu(grid.Y.view(-1,D)))
    one=ev1(q[:N],e,H)[0]
    best=one,q[:N]
    for v in (out[:N],q[:N]):
        z1,err=anneal(v,e,H,mask(layout),n=0)
        if err<best[0]:best=err,z1
    out[:N]=best[1]
    q[:N]=best[1]
    grid.q=gpu(out[N:]);grid.refresh()
    new=grid.cost
    if alpha:
        H=p.chem.base-full(o.ravel()@cpu(grid.Y.view(-1,D)))
        two=ev1(out[:N],e,H)[0]
        new+=alpha*(two**2-best[0]**2)
    if new<before:q=out
    log('refresh',before=1e6*before,after=1e6*new,one=best[0]*1000,n=int((q[N:]!=out[N:]).sum()),taken=bool(new<before))
    return q
def gridpass(p,name,q,e,w,o,layout,parts,omit=True,rounds=2):
    for j in range(rounds):
        grid=Grid(p,q[N:],w,e)
        grid.canonical=True
        locked=mask(layout)
        grid.forbid[:,gpu(locked,t.bool)]=True
        grid.refit(4,.42 if not j else .65)
        for k in range(4):grid.sweep(k%2==1)
        q[N:]=((cpu(grid.q).round().astype(int))%128).astype('u1')
        w=cpu(grid.w)
        log('grid111',name=name,iteration=j,tilted=1000*math.sqrt(grid.cost))
        del grid
        check(q,layout,omit)
        q=refresh(p,q,e,w,o,parts,layout,omit,gain=[.98,.85,1.04][j%3])
    return q,w
def recover(p,name,q,e,w,o,parts,layout,omit=True,steps=14,full=False):
    sol=Lock(p,e,co.decode(q[N:],e),w,beta=1.1e-6)
    sol.active[:,gpu(mask(layout),t.bool)]=False
    sol.x=sol.join(gpu(((q[N:].astype(int)+64)%128-64)*STEP),gpu(w))
    # Start near the imported grid. Penalize drift in sensitive directions.
    th,w0=sol.split(sol.x)
    u,aux=sol.chart.forward(th)
    h=stiffness(th,w0,e,u,aux[0])*.25
    sol.guide=h*(.055 if not full else 0)*sol.active
    sol.solve(120)
    sol.polish(steps,84)
    log('relaxed',name=name,**sol.measure(),lm=sol.lm)
    sol.checkpoint(name+'_open',0)
    # Re-lock the free leaders in order of conditional stiffness and proximity.
    n=int(sol.active.sum());total=sol.nu-n
    for j,target in enumerate(np.unique(np.rint(np.geomspace(55,n,38 if full else 16)).astype(int))):
        sol.lock(total+int(target),j+1)
        sol.solve(64 if full else 29)
        if j in (5,11,22):sol.polish(2,70)
    sol.solve(180)
    th,w=sol.state()
    v=np.rint(th/STEP).astype(int).clip(-32,31)
    q[N:]=(v%128).astype('u1')
    check(q,layout,omit)
    log('relocked',name=name,**sol.measure())
    return q,w
def run(p,tag,layout,seed=711,base='margin',omit=True,mode=0,steps=8500,one=.21,term=1.,tries=1):
    q,e,w,o=read(base)
    log('begin111',name=tag,base=base,layout=layout,omit=omit,mode=mode,seed=seed,steps=steps,one=one,term=term)
    grid=Grid(p,q[N:],w,e)
    g,h=costs(grid,q[:N],o)
    del grid
    q,e,g,h=arrange(q,e,g,h,layout,seed,steps,one,term,omit=omit)
    z,w,order,parts=generate(q,e,w,g,h,layout,seed,omit,tries=tries,one=one)
    raw=re.rawmodel(e)
    audit_trial(tag,raw,z,w,o,layout,omit,'projection')
    save('runs/'+tag+'.json',dict(layout=layout,seed=seed,omit=omit,take=order.tolist(),parts=[dict(lo=[cpu(v).tolist() for v in c.lo],hi=[cpu(v).tolist() for v in c.hi],P=c.P.tolist()) for c in parts]))
    if mode==0:return
    if mode>1:z,w=recover(p,tag,z,e,w,o,parts,layout,omit,steps=8,full=mode==3)
    z,w=gridpass(p,tag,z,e,w,o,layout,parts,omit,2)
    return tune(tag,z,e,w,o,layout,omit,limit=4)
N1={4:20,5:20,7:20,8:20,10:16,12:16,14:16}
F9={2:20,3:20,4:20,5:20,6:20,8:16,10:16,12:16,14:16}
F10={2:20,3:20,4:20,5:20,6:20,7:20,8:20,10:16,12:16,14:16}
def layout(spec):
    if spec in ('N1','F9','F10'):return globals()[spec]
    return {int(a):int(b) for a,b in (s.split('-') for s in spec.split('+'))}
def batch(p,args):
    for arg in args:
        items=arg.split(',')
        tag,spec=items[:2]
        vals=[fn(v) for fn,v in zip([int,str,int,int,int,float,float,int],items[2:])]
        run(p,tag,layout(spec),*vals)
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:compiled();batch(Problem(),sys.argv[1:])
    finally:finish()



