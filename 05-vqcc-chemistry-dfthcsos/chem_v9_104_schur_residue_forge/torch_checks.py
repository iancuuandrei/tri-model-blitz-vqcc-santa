# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the tensor path and unified weight/angle continuation."""
from limits import cpu
cpu()
import torch,psutil,json
from pathlib import Path
import numpy as np
from stage_lm import StageLM
from schur_fast import derivatives,schur_numpy,schur_torch
from v9_quantizer import refine,quantize
from shared_residue import check
from onebody_residue import decode
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(7104)
def err(a,b):
    return float((a-b).norm()/b.norm().clamp_min(1.e-16))

def run():
    n,r,b,c=16,2,7,4
    edges=np.array([[(i-1)//2,i] for i in range(1,n)])
    d=n*(n+1)//2
    th=torch.randn(r,b,n-1)
    w=torch.randn(r,b,c)*.23
    lm=StageLM(torch.zeros(d,d),edges,th,w)
    target=lm.residual(th+.06*torch.randn_like(th),w+.025*torch.randn_like(w))
    mask=torch.rand_like(th)<.35
    lm=StageLM(target,edges,th,w,mask,damping=.005)
    frozen=lm.theta[mask].clone()
    result=[]
    for i in range(2):
        t=torch.randn_like(th).masked_fill(mask,0)
        z=torch.randn_like(w)
        j=lm.jvp(t,z)
        h=2.e-6
        plus=lm.residual(lm.theta+h*t,lm.w+h*z)
        minus=lm.residual(lm.theta-h*t,lm.w-h*z)
        fd=(plus-minus)/(2*h)
        gt,gw=lm.vjp(lm.E)
        df=(plus.square().sum()-minus.square().sum())/(4*h)
        proj=(gt*t).sum()+(gw*z).sum()
        # Check directions independently as well as a joint JVP.
        gerr=err(proj,df)
        jerr=err(j,fd)
        Y=torch.randn_like(lm.E)
        a,bw=lm.vjp(Y)
        adj=err((a*t).sum()+(bw*z).sum(),(j*Y).sum())
        assert not gt[mask].count_nonzero() and max(gerr,jerr,adj)<1e-6
        cost0=float(.5*lm.E.square().sum())
        stats=lm.step(cg=24)
        assert stats['accepted'] and stats['cost']<cost0
        assert torch.equal(frozen,lm.theta[mask])
        result.append(dict(jvp_relative=jerr,gradient_relative=gerr,adjoint_relative=adj,
                           cost_before=cost0,**stats))
    prev=float(lm.E.norm())
    updates=lm.whiten()
    after=float(lm.E.norm())
    assert updates>0 and after<=prev and err(lm.E,lm.residual(lm.theta,lm.w))<1e-10
    u=lm.u.numpy()
    v,D=derivatives(u,edges)
    numpy=schur_numpy(v,w.numpy(),D)
    tensor=schur_torch(torch.tensor(v),w,torch.tensor(D),block=3)
    sch=float(np.max(abs(numpy-tensor.numpy())/np.maximum(abs(numpy),1.e-20)))
    assert sch<1.e-9
    carriers=np.zeros((r*b,5),int)
    out=refine(target,u,w.numpy(),edges,carriers,stages=(5,10,20),steps=2)
    audit=check(out['words'],out['levels'],carriers)
    assert np.max(abs(out['u'].reshape(-1,n)-decode(out['words'],out['tree_edges'])))<1.e-12
    # True 127-by-127 kernel on CPU, comparing every k212 group-zero tangent.
    path=Path(__file__).resolve().parent.parent/'chem_astra_gpu101_r10_r9_shape_cliff_sub250m/runs/depth9/k212/corrected.npz'
    with np.load(path) as f:
        v,D=derivatives(f['u'][:127],f['edges'])
        w=f['w'][0]
    numpy=schur_numpy(v,w,D)
    tensor=schur_torch(torch.from_numpy(v),torch.from_numpy(w),torch.from_numpy(D))
    real=float(np.max(abs(numpy-tensor.numpy())/np.maximum(abs(numpy),1.e-30)))
    assert real<1.e-9
    # Entire interface including the one-body handoff on a tiny tree.
    n=11
    es=edges[:10]
    tru=np.random.default_rng(42).normal(size=(1,3,n))
    code=np.zeros((n+3,5),int)
    m=n*(n+1)//2
    tiny=quantize(torch.eye(m)*.04,tru,np.ones((1,3,2))*.1,es,code,
                  np.diag(np.linspace(-.11,.12,n)),np.zeros((1,2)),4.1,
                  stages=(5,),steps=1,final_steps=1,rounds=1,cg=2)
    assert np.isfinite(tiny['e1_mHa']) and tiny['audit']['tested_bit_relations']==70
    return dict(full_smoke=tiny['audit'],license='# SPDX-License-Identifier: Apache-2.0',torch=torch.__version__,steps=result,
                frozen=int(mask.sum()),whiten_accepted=updates,before_whiten=prev,after_whiten=after,
                schur_synthetic_relative=sch,schur_k212_relative=real,unified_audit=audit,
                unified_steps=len(out['history']),peak_bytes=psutil.Process().memory_info().peak_wset)
if __name__=='__main__':
    data=run()
    print(data)
    Path('torch.json').write_text(json.dumps(data,indent=2))
