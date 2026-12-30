# SPDX-License-Identifier: Apache-2.0
"""Joint integer-phase fit and affine mask steering by iterative reweighting.
All LP and GF(2) screens are only proposals until an exact exhaustive pass."""
from mux4lp import *
def slacks(data,mods):
    A,B,E,F,T=data
    return T-np.abs(E+subset_sum(A,mods)),T-np.abs(F+subset_sum(B,mods))
def soft(data,choice,hard,goal,w):
    A,B,E,F,T=data
    n=len(T)
    perm=choice.astype(bool)
    X=np.r_[np.where(perm,B,A),np.where(perm,A,B)]
    Y=np.r_[np.where(perm,F,E),np.where(perm,E,F)]
    t=np.tile(T,2)
    limit=np.r_[np.full(n,hard),np.full(n,goal)]
    ind=np.flatnonzero(A!=B)
    p=len(ind);nn=4*n
    withp=np.r_[np.zeros(n),np.ones(n)]
    raw=((X[:,None]>>np.arange(33,dtype=U))&1).astype(float)
    v=np.r_[raw,-raw];rhs=np.r_[t-Y-limit,t+Y-limit]/SCALE
    rows,cols=np.nonzero(v);ls=rows;vals=v[rows,cols]
    rows=np.r_[rows,n+ind,3*n+ind]
    cols=np.r_[cols,33+np.arange(p),33+np.arange(p)].astype(np.int32)
    vals=np.r_[vals,-np.ones(p*2)]
    jj=np.argsort(rows);rows=rows[jj];cols=cols[jj];vals=vals[jj]
    h=highspy.Highs()
    h.setOptionValue('output_flag',False);h.setOptionValue('threads',1);h.setOptionValue('parallel','off')
    h.setOptionValue('solver','simplex');h.setOptionValue('primal_feasibility_tolerance',1e-8)
    C=33+p
    h.addCols(C,np.r_[np.zeros(33),w[ind]],np.r_[np.full(33,-1.e4),np.zeros(p)],np.full(C,1.e5),0,np.zeros(C+1,np.int32),np.empty(0,np.int32),np.empty(0,float))
    h.addRows(nn,np.full(nn,-highspy.kHighsInf),rhs,len(cols),np.searchsorted(rows,np.arange(nn+1)).astype(np.int32),cols,vals)
    h.run()
    if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal:return None
    return np.rint(np.array(h.getSolution().col_value[:33])*SCALE).astype(I)
def trial(seed=128,extra=0):
    t=table();rd0=read('cube3_basis')['model'];keys=[tuple(k)for k in read("bus_start")["columns"]]
    db=read('mux4lp')
    pri=np.array(rd0['fit']['mods'],I);ideal=np.array(db['iterations']['1']['mods'],I)
    # Large-margin cases stay on the separation oracle rather than entering every LP.
    idx=np.unique(np.r_[np.arange(255),np.flatnonzero(np.minimum(t['s0'],t['s1'])<158000000)])
    data=coords2(t,idx);A,B,E,F,T=data
    bmat=boolmat(t,idx+1,keys)
    print('observations',len(idx),'keys',len(keys),'seed',seed,flush=True)
    rnd=np.random.default_rng(seed)
    scores=[];preds=[]
    xvals=np.flatnonzero(A!=B)
    warm=None;best=-1.e14;report=None;seen=set()
    for it,target in enumerate((55,50,45,43,47,51,48,53,46,49,56,52,54)):
        d=pri.copy() if it%3!=1 else ideal.copy()
        goal=target*1000000;hard=goal+10000
        jitter=np.exp(rnd.normal(0,(it%4)*.35,len(A)))
        bias=[1500000,3200000,6500000,950000][it%4]
        for j in range(7):
            a,b=slacks(data,d);worst=np.minimum(a,b);ideal_bit=b>a
            w=np.maximum(0,(hard+bias-worst)/1.e6)
            weight=jitter/(1+w)**(1.40 if j<3 else 2.0)
            v=soft(data,ideal_bit,hard,hard+bias,weight)
            if v is None:
                if not j and not np.array_equal(d,ideal):d=ideal;continue
                break
            d=v
            a,b=slacks(data,v);flags=b>a;worst=np.minimum(a,b)
            req=np.flatnonzero(worst<goal)
            tests=[]
            for trial in range(4):
                order=xvals[np.argsort(worst[xvals]+rnd.normal(0,trial*.52e6,len(xvals)))]
                sel,R=choices(bmat,order)
                z=linear(R,flags[sel])
                if z in seen:continue
                seen.add(z)
                cb=bmat@mvector(z,len(keys))&1
                risk=np.where(cb,b,a)
                lo=int(risk.min());miss=int(np.sum(risk<goal-20))
                if lo<best-35000000:continue
                if lo<-25000000 and best>0:continue
                small=worst_rows(risk,155)
                part=solve_lp(np.where(cb[small],B[small],A[small]),np.where(cb[small],F[small],E[small]),T[small],33)
                if part['upper']<best:continue
                row=solve_lp(np.where(cb,B,A),np.where(cb,F,E),T,33)
                if row['upper']>best:
                    best=row['upper']
                    taps=[t for k,t in enumerate(keys) if z>>k&1]
                    report=dict(mask=hex(z),taps=taps,upper=float(best),indices=(idx[row['active']]+1).tolist(),mods=row['mods'].tolist())
                    print('record',it,j,round(best),lo,len(req),miss,len(taps),flush=True)
            scores.append([it,j,goal,len(req),int(worst.min()),int(np.maximum(a,b).min()),round(best)])
        print(it,'last',scores[-1] if scores else '-',flush=True)
    assert report is not None
    r=allmask(t,report['taps'])
    solution=full_response(t,t,r,np.unique(np.r_[np.arange(255),np.array(report['indices'])-1]))
    report['fit']=solution
    print('full',solution['min_margin'],solution['failures'],solution['min_x'],flush=True)
    write(f'soft65_{seed}',dict(scores=scores,seen=len(seen),winner=report))
if __name__=='__main__':trial(*map(int,sys.argv[1:]))
