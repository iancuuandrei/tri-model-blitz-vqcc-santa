# SPDX-License-Identifier: Apache-2.0
"""Tighten the 33 fixed dyadic angles down to single rotation units."""
from sieve import *
from decode import config,coefficients
from scipy.optimize import milp,LinearConstraint,Bounds
def polish(name):
    sp=config(f'analysis/plan{name}.json')
    a=sp['angles'];ch=Chart(*sp['s'])
    ch.code(sp['code']);H,_,_=coefficients(sp);ch.prepare(H,sp['L'],mode=sp['mode'])
    def full(a):
        dd=np.asarray(a['delta'],dtype=i64)
        tbl=dd.reshape(3,11)@((np.arange(2048,dtype=i64)[:,None]>>np.arange(11))&1).T
        x=ch.mask
        e=ch.err+a['bias']+tbl[0,x&2047]+tbl[1,x>>11&2047]+tbl[2,x>>22&2047]
        slack=ch.tol-abs(e)
        assert int(slack.min())==a['margin']
        return e,slack
    e,slack=full(a)
    ix=np.unique(np.r_[np.arange(512),np.argpartition(slack,3500)[:3500],np.linspace(0,N-1,151,dtype=int)])
    S=((ch.mask[ix,None]>>np.arange(33))&1).astype(float)
    M=np.column_stack([np.vstack([S,-S]),np.r_[np.ones(len(ix)),-np.ones(len(ix))]])
    rhs=np.r_[ch.tol[ix]-e[ix],ch.tol[ix]+e[ix]]
    vals=[]
    for j in range(33):
        if j>12:continue
        l=np.zeros(34);l[j]=1
        z=linprog(l,A_ub=M,b_ub=(rhs-a['margin'])/(1<<27),bounds=(None,None),options=dict(threads=1))
        vals.append(int(z.fun*(1<<27))+a['angles'][j])
    print(name,'min angle values',vals,flush=True)
    tested=[]
    for mode in [0,1]:
        l=-np.ones(34) if mode else np.r_[np.zeros(33),1.]
        z=linprog(l,A_ub=M,b_ub=(rhs-a['margin'])/(1<<27),bounds=(None,None),options=dict(threads=1))
        top=-z.fun*(1<<27)+(-a['bias'] if not mode else a['bias']+sum(a['angles'])-(1<<61))
        print('max offset',mode,top,'current',a['margin'],flush=True)
        for mask in range(4096):
            if sum(v for j,v in enumerate(vals) if mask>>j&1)>top+8:continue
            bits=[bool(mode^(mask>>j&1)) for j in range(33)]
            bias=(mode<<61)-sum(d for d,b in zip(a['angles'],bits) if b)
            A=S-np.array(bits)
            lp=linprog(np.r_[np.zeros(33),-1.],A_ub=np.column_stack([np.vstack([A,-A]),np.ones(2*len(ix))]),b_ub=(rhs-M[:,-1]*(bias-a['bias']))/(1<<27),bounds=(None,None),options=dict(threads=1))
            if -lp.fun*(1<<27)>=a['margin']-2:tested.append((-lp.fun*(1<<27),mode,mask,bits))
    print('orientations',len(tested),[t[:3] for t in sorted(tested,reverse=True)[:5]],flush=True)
    best=a
    for ub,mode,mask,bits in sorted(tested,reverse=True)[:7]:
        if ub<best['margin']+.98:break
        q,_=ch.fit(33,(bits,bool(mode)),seed=ix)
        print('fit',mode,mask,q.get('margin'),q.get('upper'),flush=True)
        if q.get('margin',-1)>best['margin']:best=q
    e,slack=full(best)
    best=dict(best)
    a=best
    bound=math.floor(a['upper']+1e-4)
    for step in (1,3,10,35):
        if a['margin']>=bound:break
        ix=np.flatnonzero(slack<=bound+40*step+8)
        A=((ch.mask[ix,None]>>np.arange(33))&1).astype(float)-np.array(a['mask'])
        rhs=np.r_[ch.tol[ix]-e[ix],ch.tol[ix]+e[ix]]
        mat=np.column_stack([np.vstack([A,-A]),np.ones(2*len(ix))])
        z=milp(np.r_[np.zeros(33),-1],integrality=np.ones(34),bounds=Bounds([-step]*33+[0],[step]*33+[bound-a['margin']]),constraints=LinearConstraint(mat,-np.inf,rhs-a['margin']),options=dict(time_limit=8,threads=1,mip_rel_gap=0))
        if z.x is None:continue
        d=np.rint(z.x[:33]).astype(i64)
        off=int(np.sum(d*np.asarray(a['mask'])))
        a.update(angles=(a['angles']+d).tolist(),delta=(a['delta']+d).tolist(),bias=a['bias']-off,margin=a['margin']+int(round(z.x[-1])))
        e,slack=full(a)
        a.update(worst=int(slack.argmin())+1,charge=charge(33,a['margin']))
        print('polish',len(ix),a['margin'],bound,flush=True)
    sp['angles']=a
    sp['orientation_count']=len(tested)
    Path(f'analysis/plan{name}p.json').write_text(json.dumps(sp,indent=2))
if __name__=='__main__':
    for job in sys.argv[1:]:
        try:polish(job)
        except:
            import traceback;traceback.print_exc()
