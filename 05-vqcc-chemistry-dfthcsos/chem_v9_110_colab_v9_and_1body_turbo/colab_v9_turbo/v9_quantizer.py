# SPDX-License-Identifier: Apache-2.0
"""One interface for a continuous basin, staged suffix and physical table.

Pass the target M already shifted and isometrically packed. Givens chart
selection and integer search stay on CPU. LM and Schur accept CUDA tensors.
No global device, thread, precision or random-state changes on import.
"""
import numpy as np
from shared_residue import chart,plan,depths,check,optimize,fit,validate
from schur_fast import derivatives,schur_numpy,schur_torch
from onebody_residue import solve,budget

def prepare(u,w,edges,carrier,levels,bits=7,passes=1,device='cpu'):
    """Build the hard suffix chart on normalized (R,B,N) NumPy rows."""
    e=validate(edges)
    rows=np.asarray(u,dtype=float)
    rows=rows/np.linalg.norm(rows,axis=-1,keepdims=True)
    s=[]
    for group,g in zip(rows,w,strict=True):
        v,d=derivatives(group,e)
        if str(device)=='cpu':
            a=schur_numpy(v,g,d)
        else:
            import torch
            a=schur_torch(*(torch.as_tensor(y,device=device,dtype=torch.float64)
                            for y in (v,g,d))).cpu().numpy()
        s.append(np.maximum(0.,a))
    s=np.vstack(s)
    rows=rows.reshape(-1,len(e)+1)
    result=optimize(rows,e,s,carrier,levels,bits,passes)
    x,_,mid=chart(rows,result['edges'],carrier,bits)
    result.update(x=x,mid=mid,stiffness=s[:,result['order']])
    return result

def refine(M,u,w,edges,carrier,stages=(20,40,70),bits=7,steps=2,cg=10,
           passes=1,whiten=True,final_steps=1):
    """Staged LM continuation. Each stronger code reprojects the suffix.
    At the last step snap all remaining angles, then refit only weights.
    M determines the compute device. Inputs other than M are NumPy arrays.
    A stage is a relation count or an explicit sequence of depths.
    """
    import torch
    from stage_lm import StageLM
    k=len(edges)
    schedules=[plan(int(a),k) if np.isscalar(a) else plan(5*sum(a),k,a) for a in stages]
    # Rebalance an earlier uniform stage if a later suffix is shorter.
    # Example: 40 -> 70 keeps seven boundaries, with six ones and a two.
    for i in range(len(schedules)-2,-1,-1):
        a,b=schedules[i:i+2]
        if np.isscalar(stages[i]) and (a>b).any() and a.sum()<=b.sum():
            d=np.minimum(a,b)
            while d.sum()<a.sum():
                ix=np.flatnonzero(d<b)
                d[ix[d[ix]==d[ix].min()][-1]]+=1
            schedules[i]=d
    if not schedules or any((a>b).any() for a,b in zip(schedules,schedules[1:])):
        raise ValueError('schedules must be nested')
    p=prepare(u,w,edges,carrier,schedules[-1],bits,passes,M.device)
    E=p['edges']
    half=1<<(bits-1)
    unit=np.pi/half
    x=p['x']
    mid=p['mid']
    t=lambda a:torch.as_tensor(a,device=M.device,dtype=M.dtype)
    R,B,C=w.shape
    model=StageLM(M,E,t((x+mid)*unit).reshape(R,B,k),t(w))
    log=[]
    for si,lev in enumerate(schedules):
        center=model.theta.detach().cpu().double().numpy().reshape(-1,k)/unit-mid
        center=(center+half)%(2*half)-half
        q,_,_=fit(center,p['stiffness'],mid,lev,bits)
        mask=depths(lev,k)>0
        frozen=torch.as_tensor(mask,device=M.device)
        model.set_mask(frozen)
        model.theta=torch.where(frozen,t(q*unit).reshape(R,B,k),model.theta)
        model.refresh()
        if whiten:model.whiten()
        log.extend(dict(stage=si,**model.step(cg)) for _ in range(steps))
    center=model.theta.detach().cpu().double().numpy().reshape(-1,k)/unit-mid
    center=(center+half)%(2*half)-half
    final,_,_=fit(center,p['stiffness'],mid,schedules[-1],bits)
    final[:,mask]=q[:,mask]
    check(final,schedules[-1],carrier,bits)
    model.theta=t(final*unit).reshape(R,B,k)
    model.set_mask(True)
    model.refresh()
    if whiten:model.whiten()
    log.extend(dict(stage='weights',**model.step(cg)) for _ in range(final_steps))
    return dict(words=final,tree_edges=E,levels=schedules[-1],bits=bits,
                u=model.u.detach().cpu().double().numpy(),w=model.w.detach().cpu().double().numpy(),
                e2_packed=float(torch.linalg.vector_norm(model.E)),history=log)

def quantize(M,u,w,edges,carriers,hbase,native_offset,gap_base,rounds=280,**kwargs):
    """hbase=H1_THC-ne*S/2+beta*I, gap_base=upper-ecore+ne*beta.
    Caller must check the budget after the weight update. A large change
    of copy gauge can require new native offsets from a chemistry refit.
    """
    n=u.shape[-1]
    if carriers.shape!=(n+np.prod(w.shape[:2]),5):
        raise ValueError('expected a five-bit carrier for each address')
    if not np.array_equal(carriers,carriers[::16][np.arange(len(carriers))//16]):
        raise ValueError('one carrier per 16-address bank')
    out=refine(M,u,w,edges,carriers[n:],**kwargs)
    v=out['u']; g=out['w']
    X=np.einsum('rbp,rbq,rbc->rcpq',v,v,g,optimize=True)
    X=np.tril(X)+np.tril(X,-1).swapaxes(-1,-2)
    H=hbase-np.einsum('rc,rcij->ij',native_offset,X,optimize=True)
    one,h,o,loss,_=solve(H,out['tree_edges'],carriers[:n],out['levels'],out['bits'],
                         rounds=rounds,offset=(g,native_offset,X,gap_base))
    words=np.vstack((one,out['words']))
    audit=check(words,out['levels'],carriers,out['bits'])
    gap,eff=budget(h,g,o,gap_base)
    out.update(angle_words=words,H2_I=o+g.sum(1),native_offset=o,e1_mHa=1000*loss,
               E_gap=gap,lambda_eff=eff,audit=audit,
               feasible=bool(loss<=.0195 and gap>3.914898 and eff<47 and out['e2_packed']<=.020))
    return out
