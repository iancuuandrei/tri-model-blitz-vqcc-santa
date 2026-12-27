# SPDX-License-Identifier: Apache-2.0
"""One-body co-rounding. Constrained refit with the original absolute values and gate margins."""
from pathlib import Path
import numpy as np,sys,json,time,math,hashlib
from round_main import check_codes,PL,T,step,N,decode,problem,factors,exact,square
from chem import pack,scale
from recode import ranks
import onebody as O
from finish import metrics
from witness import lower
from dfthcsos.scoreinfra.reference import load_fixed_shifts
from dfthcsos import verify as official
from scipy.optimize import minimize
class One(O.OneBody):
    def __init__(self,v,w,ref):
        self.R,self.B,self.C=w.shape
        self.X=T.from_numpy(square(factors(v,w)).reshape(self.R,self.C,N,N))
        self.s=T.from_numpy(w.sum(axis=1))
        self.a=T.from_numpy(np.abs(w).sum(axis=1))
        self.H0=T.from_numpy(ref['h']);self.C0=float(ref['const'])
        self.floor=3.914898

def one(v,w,e,ref,res,mod,quick=False):
    st=time.time()
    ob=One(v,w,ref)
    offset=ob.offsets(iters=60 if quick else 145,margin=1.e-7,eps_list=(.01,.001,.0001,.00001,0.))
    print('offsets before one-body',ob.report(offset),flush=True)
    rr=O.RowRounder(ob.h1p(offset).detach(),e,7,ob,offset,kappa=2.e-5)
    rr.set_residues(res[:N],mod[:N])
    schedule=np.rint(np.array([.002,.005,.01,.019,.035,.058,.09,.13,.18,.24,.31,.39,.48,.58,.68,.78,.88,.95,1.])*N*75).astype(int)
    for k,target in enumerate(schedule):
        with T.no_grad():
            o=rr.offsets()
            s=rr.sensitivity().masked_fill(rr.frozen,-1)
            ids=T.topk(s.flatten(),int(target)-int(rr.frozen.sum())).indices
            rr.fixed.flatten()[ids]=(rr.theta-o).flatten()[ids]
            rr.frozen.flatten()[ids]=True
        f=rr.refit(20 if quick else 66)
        if k%4==0 or k==len(schedule)-1:print('one',k,1000*math.sqrt(f),round(time.time()-st,2),flush=True)
    words=rr.words()
    return words,rr.W.detach().numpy()

def gate(m):
    return bool(m['error_1']<.02 and m['error_2']<.02 and m['E_gap']>3.914898 and m['Lambda']>49 and m['lambda_eff'] is not None)

def constrained(words,w,o,e,ref,outer=5,steps=85):
    # The full double precision objective. Multipliers are updated on the actual
    # feasibility errors. The eigenvector assignment is recomputed each iterate.
    from scipy.optimize import linear_sum_assignment
    v=decode(words*step,e);u=v[N:].reshape(*w.shape[:2],N)
    r,b,c=w.shape
    p=pack(u);f=p.reshape(r*b,-1);q=T.from_numpy(v[:N])
    G=ref['G'];pm=T.from_numpy(f@G@f.T);pp=T.from_numpy(f@f.T)
    f2=float(np.sum(G*G));p2=T.from_numpy(u[:,:,:,None]*u[:,:,None,:])
    h=T.from_numpy(ref['h'])
    coeff=float(ref['const'])
    sig=T.from_numpy(np.where(w.sum(1,keepdims=True)>=0,1.,-1.))
    assert np.min(w*sig.numpy())>=-1.e-13
    wid=T.tensor(o,requires_grad=True)
    z=T.tensor(np.sqrt(np.abs(w)),requires_grad=True)
    def terms():
        ww=sig*z*z
        core=T.block_diag(*ww.unbind(0))
        v2=core.T@pp@core
        e2=f2-2*T.sum(core*(pm@core))+T.sum(v2*v2)
        hh=h-T.einsum('rb,rbpq->pq',(ww@wid.unsqueeze(-1)).squeeze(-1),p2)
        ev,Q=T.linalg.eigh(hh)
        perm=linear_sum_assignment(-abs((q@Q.detach()).numpy()))[1]
        e1=(hh-q.T@(ev[perm,None]*q)).square().sum()
        gap=coeff+ev.abs().sum()-ev.sum()+.5*wid.square().sum()
        lam=ev.abs().sum()+.25*((ww.abs().sum(1)+(wid+ww.sum(1)).abs())**2).sum()
        le=T.sqrt(T.clamp(gap*(2*lam-gap),min=1.e-25))
        return le,T.stack((e1/.01999998**2-1,e2/.01995**2-1,3.91489805-gap,49.000001-lam))
    mu=T.zeros(4);rho=1.e2
    best=None; best_loss=1.e50
    for it in range(outer):
        opt=T.optim.LBFGS([z,wid],lr=1,max_iter=steps,history_size=20,line_search_fn='strong_wolfe',tolerance_grad=1.e-13,tolerance_change=1.e-18)
        def closure():
            opt.zero_grad()
            le,cst=terms()
            loss=le+((T.relu(mu+rho*cst)**2-mu**2).sum()/(2*rho))
            loss.backward()
            return loss
        opt.step(closure)
        with T.no_grad():
            le,cst=terms()
            mu=T.relu(mu+rho*cst)
            rho*=5.
            wt=(sig*z*z).numpy();ot=wid.detach().numpy().copy()
            m=metrics(v,wt,ot,**ref)
            print('multiplier update',it,m,flush=True)
            loss=(0 if gate(m) else 1.e4)+float(T.relu(cst).norm())*100.+m['lambda_eff']
            if loss<best_loss:best=(wt.copy(),ot,m);best_loss=loss
    return best

def final(name,quick=False):
    z=np.load(name+'_two.npz'); codes=np.load(name+'_codes.npz')
    t=z['words'];w=z['W'];e=z['tree']
    u=decode(t*step,e).reshape(*w.shape[:2],N)
    if not np.all(np.isfinite(w)) or np.max(np.abs(w))>8:
        raise ValueError('discarding divergent solve: do not compile')
    ref=problem(); res,mod=codes['res'],codes['mod']
    bound=lower(u,ref['G'])
    Path(name+'.bound.json').write_text(json.dumps(bound,indent=2))
    print('two-body',1000*exact(u,w,ref['G']),bound,flush=True)
    t1,o=one(u,w,e,ref,res,mod,quick)
    words=np.ascontiguousarray(np.vstack((t1,t)),np.int64)
    codebook=PL.codes_from_arrays(codes)
    check_codes(words,codebook)
    assert np.all((res<0)|(words%mod==res))
    v=decode(words*step,e)
    m=metrics(v,w,o,**ref)
    print('before constrained refit',m,flush=True)
    np.save(name+'.npy',words)
    prior=m.copy()
    # If the row-span witness rules out every choice of weights, keep a short
    # diagnostic optimization and label the result as rejected.
    infeasible=bound['infeasible_for_all_weights_at_20mHa']
    trial=constrained(words,w,o,e,ref,outer=2 if infeasible else 5,steps=17 if infeasible else 85)
    if gate(trial[2]) or (not gate(m) and trial[2]['error_2']<m['error_2']):
        w,o,m=trial
    np.savez(name+'.npz',W=w,U=u,tree_edges=e,angle_words=words,H2_I=o+w.sum(1),**load_fixed_shifts())
    h=official.heuristic_costs(N,*w.shape,7)
    result=dict(shape=list(w.shape),multipliers=trial[2],before=prior,metrics=m,
      gate=gate(m),fixed_word_bound=bound,planted=len(codebook),ranks=ranks(words),
      charges=h,qubits=h['qubits']+35,word_sha256=hashlib.sha256(Path(name+'.npy').read_bytes()).hexdigest())
    Path(name+'.numeric.json').write_text(json.dumps(result,indent=2))
    print('final',m,'admitted',gate(m),'planted',len(codebook),'ranks',ranks(words),flush=True)
if __name__=='__main__':final(sys.argv[1],'--quick' in sys.argv)

