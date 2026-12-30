# Modified for #113 portable execution. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Portable CPU regression checks. CUDA execution is deliberately not used."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import tempfile,json,ctypes
import numpy as np
from common import ROOT,sha,peak,I,J,D
from joint_tree_1body import layout,banks
from lambda_floor_polish import context,read,hprime,factors,metrics,decode
from shared_residue import check,fit,chart
from onebody_residue import assign,anneal
from schur_fast import derivatives,schur_torch,schur_numpy
from chemistry import Chemistry

def numpy_check():
    a=Chemistry()
    base,g0=context()
    assert a.base.shape==(76,76)
    out={}
    for name in ('15_95_29','24_63_24','9_127_44','9_127_45','60','100'):
        data,u,w,o,one=read(ROOT/'checkpoints'/(name+'.npz'))
        H=hprime(factors(u,w),o,base)
        s=metrics(H,w,o,g0,one)
        assert 46<s['lambda_eff']<47.01 and s['E_gap']>3.914898
        out[name]=s['lambda_eff']
    e=data['tree_edges'];car=banks(76);levels=layout(40,True)
    q=assign(H,e,car,levels)[0]
    binary=ROOT/('moves.dll' if os.name=='nt' else 'moves.so')
    assert binary.exists()
    fn=ctypes.CDLL(str(binary)).forge_license
    fn.restype=ctypes.c_char_p
    assert b'Apache-2.0' in fn()
    for bits in (6,7):
        q=assign(H,e,car,levels,bits)[0]
        q,err,n=anneal(q,e,car,levels,H,2,2,bits=bits)
        assert n>0 and 0<err<.5
        check(q,levels,car,bits)
    return dict(lambda_eff=out,native_moves=n,peak=peak())

def tensors():
    import torch as t
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    t.set_default_dtype(t.float64)
    t.manual_seed(110)
    from turbo import parse,load_seed
    from kernels import Kernels
    from stage_lm import StageLM
    from fine4 import lock,lbfgs
    from seeds import pivots
    assert parse([]).stages==240 and parse([]).iters==4000
    M=np.load(ROOT/'M.npy',mmap_mode='r')
    assert pivots(M,3).shape==(3,D)
    del M
    # Compare CPU projector differential with its adjoint.
    op=Kernels(native=False)
    u=t.randn(2,3,76);du=t.randn_like(u);q=t.randn(2,3,D)
    sym=t.empty((76,76),dtype=t.long)
    sym[I,J]=sym[J,I]=t.arange(D)
    dp=op('diff',u,du,t.tensor(76*I+J),t.empty_like(q))
    grad=op('adj',u,q,sym,t.empty_like(u))
    adj=float(abs((q*dp).sum()-(grad*du).sum()))
    assert adj<1.e-9
    # Full size B=127,95,63 Schur diagonals on native checkpoint rows.
    with np.load(ROOT/'checkpoints/100.npz') as z:e=z['tree_edges']
    errors={}
    for s in ('9_127_44','15_95_29','24_63_24'):
        u,w,o=load_seed(ROOT/'checkpoints'/(s+'.npz'))
        v,d=derivatives(u[0],e)
        a=schur_numpy(v,w[0],d)
        b=schur_torch(t.tensor(v),t.tensor(w[0]),t.tensor(d)).numpy()
        err=float(np.linalg.norm(a-b)/np.linalg.norm(a))
        assert err<1.e-10
        errors[s]=err
    # A complete miniature staged lock including L-BFGS, masked LM and resume.
    n=16;r=2;b=7;c=4
    e=np.array([[(i-1)//2,i] for i in range(1,n)])
    d=n*(n+1)//2
    th=t.randn(r,b,n-1)
    w=t.randn(r,b,c)*.23
    lm=StageLM(t.zeros(d,d),e,th,w)
    target=lm.residual(th+.06*t.randn_like(th),w+.025*t.randn_like(w))
    mask=t.rand_like(th)<.35
    lm=StageLM(target,e,th,w,mask,damping=.005)
    z=t.randn_like(th).masked_fill(mask,0);h=t.randn_like(w)
    delta=lm.jvp(z,h)
    a,bw=lm.vjp(lm.E)
    adj2=float(abs((a*z).sum()+(bw*h).sum()-(delta*lm.E).sum()))
    assert adj2<1.e-9
    prev=float(lm.E.norm())
    calls=lbfgs(lm,4)
    after=float(lm.E.norm())
    assert after<prev and t.equal(th[mask],lm.theta[mask])
    step=lm.step(12)
    assert step['accepted'] and t.equal(th[mask],lm.theta[mask])
    cs=np.zeros((r*b,5),int)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        path=Path(folder)/'legacy.npz'
        uu,ww,oo=load_seed(ROOT/'checkpoints/15_95_29.npz')
        np.savez(path,u=uu,w=ww,o=oo)
        reloaded=load_seed(path)
        assert all(np.allclose(a,b) for a,b in zip((uu,ww,oo),reloaded))
        state=Path(folder)/'resume.npz'
        for bits in (6,7):
            kw=dict(bits=bits,seed=1,stages=4,iters=3,cg=5,lm_steps=1,state=state)
            args=target,lm.u.numpy(),lm.w.numpy(),e,cs,np.array([1,2])
            words,v,g,hist=lock(*args,**kw)
            assert len(hist)==4 and hist[-1]['locked']==r*b*(n-1)
            assert np.max(abs(decode(words,e,bits)-v.reshape(-1,n)))<1.e-12
            result=lock(*args,**kw)
            assert np.array_equal(words,result[0]) and np.array_equal(g,result[2]) and not result[-1]
            state.unlink()
    return dict(torch=t.__version__,peak=peak(),kernel_adjoint=adj,stage_adjoint=adj2,schur_relative=errors,
                lbfgs=dict(before=prev,after=after,calls=calls),lm=step,resume=True,stages=hist)
if __name__=='__main__':
    import sys
    info={}
    if '--torch-only' not in sys.argv:info['numpy']=numpy_check()
    if '--numpy-only' not in sys.argv:info['torch']=tensors()
    print(json.dumps(info,indent=2))
    if os.environ.get('TEST_LOG'):Path(os.environ['TEST_LOG']).write_text(json.dumps(info,indent=2))
