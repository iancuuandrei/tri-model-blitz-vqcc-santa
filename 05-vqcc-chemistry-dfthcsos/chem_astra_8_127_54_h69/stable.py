# SPDX-License-Identifier: Apache-2.0
"""Bounded GPU continuation using the exact StageLM normal operator and rejected-step rollback."""
from round_main import *
from train import Objective,arr,cpu
from recode import to_signed
import argparse

class ConeRound(Objective):
    def __init__(self,G,t,w,e,free):
        # The original Givens chart and exact gradient; hold W=q^2 nonnegative.
        # Robust floor for q near zero avoids a singular reparameterization.
        self.np_w=np.sqrt(np.maximum(w,0.))
        x=w.transpose(0,2,1)@pack(decode(t,e))
        self.q0=arr(self.np_w)
        self.scale_q=arr((4*np.maximum(w,.0002)*((x**2).sum(-1)[:,None,:]+.0001))**-.5)
        super().__init__(G,t,w,e,free,0.,0.)
    def values(self,z):
        n=self.w.numel()
        w=(self.q0+z[:n].reshape(self.w.shape)*self.scale_q)**2
        t=self.t+z[n:].reshape(self.t.shape)*self.gain if self.joint else self.t
        return t,w
def optimize(src,name,kind,steps,cg,sched,lm,from_codes=None):
    st=time.time()
    print('start',src,name,kind,flush=True)
    ref=problem()['G'];z=np.load(src);v=z['v'];w=z['w']
    e,t,s,order=priority(v,w)
    shares=s.sum(0).reshape(15,5).sum(1)/s.sum()
    print('initial',exact(v,w,ref)*1.e3,'first6',shares[:6].sum(),flush=True)
    if from_codes:
        old=np.load(from_codes)
        assert np.array_equal(old['edges'],e)
        res,mod,codes=old['res'],old['mod'],PL.codes_from_arrays(old)
    elif kind=='none':
        res=np.full((N+t.shape[0],N-1),-1,dtype=np.int64)
        mod=np.ones_like(res);codes={}
    else:
        res,mod,codes,_=codes_for(v,w,t,e,s,levels_for(kind),6)
    np.savez(name+'_codes.npz',res=res,mod=mod,shares=shares,order=order,edges=e,**PL.codes_to_arrays(codes))
    print(len(codes),'relations',flush=True)
    gh=arr(ref)
    parity_only=all(j==0 for (j,k,mask) in codes)
    rd=RG.Rounder(t,w,ref,e,7,'cuda',signed_range=not parity_only)
    if codes:rd.set_residues(res[N:],mod[N:])
    solver=RG.StageLM(rd,cg=cg,cgtol=.015,lam=.001)
    sch=schedule('full')[::2] if sched=='probe' else schedule(sched)
    records=[]
    # Float64 state is the point of acceptance. Neither a rejected line search nor
    # a reduced-precision fit can replace this state unless exact error decreases.
    # Select strictly within the unpinned set. Keep actual integer indices, so
    # inactive coordinates cannot be selected again when sensitivities vanish.
    locked=T.zeros(rd.theta.shape,dtype=T.long,device=rd.theta.device)
    rd.fixed=rd.fixed.contiguous()
    rd.frozen=rd.frozen.contiguous()
    for j,frac in enumerate(sch):
        with T.no_grad():
            idx=(~rd.frozen).flatten().nonzero().flatten()
            n=round(frac*t.size)-(t.size-idx.numel())
            score=rd.sens.flatten()[idx]
            take=idx[T.topk(score,n,largest=True).indices]
            words_next=rd.words_now().flatten()[take].long()
            diff=rd.theta.flatten()[take]-step*words_next.double()
            imp=float((rd.sens.flatten()[take]*diff.square()).sum())
            locked.view(-1)[take]=words_next
            rd.fixed.view(-1)[take]=step*words_next.double()
            rd.frozen.view(-1)[take]=True
            assert int(rd.frozen.sum())==round(frac*t.size)
        entry=rd.recenter()
        q0=rd.q.detach().clone();t0=rd.theta.detach().clone()
        t=cpu(rd.angles_now()).reshape(*w.shape[:2],N-1);w=cpu(rd.q.square())
        free=(~rd.frozen).cpu().numpy().reshape(t.shape)
        obj=ConeRound(gh,t,w,e,free)
        tn,wn,it,err=obj.fit(steps if j<len(sch)-1 else steps*4,12)
        del obj
        with T.no_grad():
            rd.theta.copy_(T.as_tensor(tn.reshape(-1,N-1),device='cuda'))
            rd.q.copy_(T.as_tensor(np.sqrt(wn),device='cuda'))
            er=rd.recenter()
            if not er<=entry:
                rd.theta.copy_(t0);rd.q.copy_(q0)
                er=rd.recenter()
        info={}
        if lm and (j in (0,1,len(sch)-1) or j%4==3):
            info=solver.refit(steps=lm,seconds=75.,lam0=5.e-5)
            er=rd.recenter()
        assert np.isfinite(er) and er<=entry+1.e-10
        rec=dict(stage=j,frozen=round(frac*t.size),mHa=er*1000,locked=n,impact=imp*1e6,lm=info,elapsed=time.time()-st)
        print(j,'entry',round(entry*1000,5),'exact',round(er*1000,6),'iters',it,'LM',info.get('steps',0),'cg',info.get('cg_mean',0),'time',round(rec['elapsed'],2),flush=True)
        records.append(rec)
        if j==len(sch)-1 or j%8==7:
            Path(name+'_stages.json').write_text(json.dumps(records,indent=2))
    t=cpu(rd.angles_now());w=cpu(rd.q.square())
    words=locked.cpu().numpy()
    np.savez(name+'_locked.npz',words=words,W=w,tree=e,bits=7)
    delta=np.max(abs(t/step-words))
    print('max grid index discrepancy',delta,flush=True)
    assert delta<1.e-9
    words=words%128
    if parity_only:words=to_signed(words,e)
    assert np.all((words>>6)==((words>>5)&1))
    e2=exact(decode(words*step,e).reshape(v.shape),w,ref)
    np.savez(name+'_two.npz',words=words,W=w,tree=e,bits=7)
    print('final float64 error_2',e2,flush=True)
if __name__=='__main__':
    T.cuda.set_per_process_memory_fraction(.29)
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('name');p.add_argument('--from-codes')
    for key,default in [('kind','heavy'),('sched','full'),('steps',80),('cg',38),('lm',1)]:p.add_argument('--'+key,type=type(default),default=default)
    optimize(**vars(p.parse_args()))

