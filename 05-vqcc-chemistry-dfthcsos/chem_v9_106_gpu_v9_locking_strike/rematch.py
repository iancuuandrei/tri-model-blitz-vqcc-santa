# SPDX-License-Identifier: Apache-2.0
"""Reassign the first 76 rays while holding the M16 low table and
all shared high banks fixed. Only the four one-body-only banks are free.
"""
from smart_code import *
import onebody_residue as ob
def rematch(q,e,H,layout,seed):
    mask=np.zeros(75,bool)
    P=[]
    for j,m in layout.items():
        sl=slice(5*j-5,5*j+5)
        mask[sl]=True
        code=field_masks(seed+7*j,30-m)
        syndrome=codes.parity(q[:,sl],code)
        low=syndrome[:16]^syndrome[0]
        assert np.array_equal(syndrome,syndrome[np.arange(len(q))//16*16]^np.resize(low,len(q)))
        P.append((sl,code,30-m,low,syndrome[:N]))
    gen=np.random.default_rng(seed)
    q0=gauge(co.one_grid(H,e,share=.065,inner=50),e)
    car=np.zeros((N,5),int)
    lev=ob.plan(0)
    q0,_,_=ob.anneal(q0,e,car,lev,H,46,80)
    q0=q0.astype('u1')
    best=ob.evaluate(q[:N],e,H)[0],q[:N].copy()
    for source in (q0,q[:N].copy()):
        u=co.decode(source,e)
        E,ev,R,v,idx=co.matched(H,u)
        g,a=co.chart_gradient(source,e,2*v[:,None]*(u@E))
        g/=STEP
        h=(a*v[:,None])**2
        prices=[]
        for sl,code,k,low,prev in P:
            prices.append(codes.solve(source[:,sl],g[:,sl],h[:,sl],code,k,radius=14,floor=.08))
        trials=[]
        for j in range(7):
            tags=[v[-1].copy() for v in P]
            if j:
                for t0,(_,_,k,low,prev) in zip(tags,P):
                    t0[:64]=(gen.integers(1<<k,size=(4,1))^low).reshape(-1)
            for it in range(6):
                mat=sum(x[:,y] for x,y in zip(prices,tags))
                take=linear_sum_assignment(mat.T)[1]
                val=mat[take,np.arange(N)].sum()
                trials.append((val,take,[z.copy() for z in tags]))
                for x,y,(_,_,k,low,prev) in zip(prices,tags,P):
                    ar=np.arange(1<<k)
                    ix=take[:64].reshape(4,16)
                    # Preserve the last partial bank shared with the two-body sectors.
                    hi=sum(x[ix[:,l,None],ar^int(v)] for l,v in enumerate(low)).argmin(1)
                    y[:64]=(hi[:,None]^low).ravel()
        for _,take,tags in sorted(trials,key=lambda p:p[0])[:2]:
            Q=source[take].copy()
            for (sl,code,k,low,prev),y in zip(P,tags):
                Q[:,sl],_=codes.solve(Q[:,sl],g[take,sl],h[take,sl],code,k,y,radius=14,floor=.08)
            loss=ob.evaluate(Q,e,H)[0]
            if loss<best[0]*1.3:
                Q,_,loss=co.polish_one(H,Q,e,rounds=7,protected=mask)
            if loss<best[0]:best=loss,Q
    out=q.copy()
    out[:N]=best[1]
    assert all(audit(out)['M16'][j]<=m for j,m in layout.items())
    return out,best[0]
def run(arg):
    src,name,spec,seed=arg.split(',')
    layout={int(j):int(m) for j,m in (pair.split('-') for pair in spec.split('+'))}
    with np.load(Path('checks')/src) as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        o=z['H2_I']-w.sum(1)
    x=re.rawmodel(e)
    if os.getenv("COLD_GRID")=="1":
        w,o,st=co.fit(x,q,w,o,260,1.e-5,8.e-7,.20)
        log("refit_before_rematch",src=src,**re.screen(x,q,e,w,o))
    U=co.decode(q[N:],e)
    y=co.tensor(U,w)
    d=density(x.base,lambda z:(y@z)@y,x.d,n=1000)
    o0=-(y@d).reshape(len(w),-1)
    options=[]
    for i,offset in enumerate((o,co.soften(x,y,o0,.13))):
        H=x.base-full(offset.ravel()@y)
        Q,loss=rematch(q,e,H,layout,int(seed))
        if loss>.01945:
            offset=co.absorb_one(x,y,w,offset,co.decode(Q[:N],e),cut=.01945)
        W,O=co.gap_retract(x,y,w,offset)
        W,O=rotate(W,O,130)
        m=re.screen(x,Q,e,W,O)
        log('rematched',name=name,alternative=i,**m)
        options.append((m['e2_mHa']+max(0,m['e1_mHa']-19.75),Q,W,O))
        if m['e1_mHa']<19.7:break
    _,Q,W,O=min(options,key=lambda z:z[0])
    re.tune(x,Q,W,O,name,cut=.0198,compressed=True)
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:
        for arg in sys.argv[1:]:
            run(arg)
            flush()
    finally:finish()

