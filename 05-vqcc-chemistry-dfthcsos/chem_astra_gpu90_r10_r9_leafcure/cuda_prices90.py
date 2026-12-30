# SPDX-License-Identifier: Apache-2.0
"""Batched Gram and inverse diagonals for one 75-angle row per rho and per block.
The lattice sensitivities are proposals. All grid gates use the CPU evaluator.
"""
from apex import np,t,gpu,cpu,STEP,clock,F32,F64
from sensitivity90 import EPS,prices_cpu

def price(eng,th,w,free=None,validate=False,chunk=16):
    start=clock()
    r,b,c=w.shape
    # Normalize tangent amplitudes before the factorization. The conditioning is
    # set by correlations rather than by masses spanning 20 orders of magnitude.
    x=gpu(th)
    u,amp,cs,sn=eng.chart(x)
    wt=gpu(w)
    P=((u[:,eng.i]*u[:,eng.j])*eng.sc).view(r,b,-1)
    A=wt@(wt.mT@P)
    norm=A.norm(dim=-1)
    A=A/norm.clamp_min(1e-30)[:,:,None]
    scale2=4*norm.reshape(-1,1).square()*amp.square()
    alive=(scale2>1.e-35)
    if free is not None: alive.logical_and_(gpu(free,t.bool))
    scale2*=alive
    # Compute v for all normalized angular directions. Reverse propagation is
    # valid also for zero leaves and negative branch amplitudes.
    n=len(u)
    unit=t.eye(76,device='cuda',dtype=F32).expand(n,76,76).clone()
    V=t.empty((n,75,76),device='cuda',dtype=F32)
    cs,sn=cs.float(),sn.float()
    for k in range(74,-1,-1):
        a,b0=(int(y) for y in eng.edges[k])
        left,right=unit[:,a],unit[:,b0]
        co,si=cs[:,k,None],sn[:,k,None]
        V[:,k]=co*right-si*left
        unit[:,a]=co*left+si*right
    V*=alive[:,:,None]
    V=V.view(r,b,75,76).transpose(0,1)
    U=u.view(r,b,76).transpose(0,1).float()
    Af=A.transpose(0,1).float()
    diag=t.empty((b,r,75),device='cuda',dtype=F32)
    eye=t.eye(75*r,dtype=F32,device='cuda')
    failure=[]
    for lo in range(0,b,chunk):
        sl=slice(lo,lo+chunk)
        yt=U[sl].contiguous()
        v=V[sl].contiguous()
        a=Af[sl].contiguous()
        m=len(yt)
        dense=a[:,:,eng.sym.long()]/(1.+(1.-t.eye(76,device='cuda',dtype=F32))).sqrt()
        # z[batch,i,k,j] = <v_ik, A_j u_i>
        z=v@(yt[:,None]@dense).transpose(1,2).transpose(2,3)
        flat=v.view(m,r*75,76)
        vu=(flat@yt.mT).view(m,r,75,r)
        H=flat@flat.mT
        blocks=H.view(m,r,75,r,75)
        blocks.mul_((yt@yt.mT)[:,:,None,:,None])
        blocks.addcmul_(vu[:,:,:,:,None],vu.permute(0,3,1,2)[:,:,None,:,:])
        blocks.mul_((a@a.mT)[:,:,None,:,None])
        blocks.addcmul_(z[:,:,:,:,None],z.permute(0,3,1,2)[:,:,None,:,:],value=2.)
        d=H.diagonal(dim1=-2,dim2=-1)
        # Disconnected locked columns have unit pivots and zero final price.
        d.masked_fill_(d==0,1.)
        d.mul_(1.+EPS)
        fac,info=t.linalg.cholesky_ex(H,check_errors=False)
        failure.append(info)
        rhs=t.linalg.solve_triangular(fac,eye.expand(m,-1,-1),upper=False)
        diag[sl]=rhs.square().sum(1).reshape(m,r,75)
        del H,blocks,fac,rhs,d
    s=cpu(scale2/diag.transpose(0,1).reshape(n,75))
    ok=int(t.cat(failure).abs().max())==0 and np.isfinite(s).all()
    if not ok:
        eng.log('price_fallback',reason='FP32 Cholesky did not converge')
        s,_=prices_cpu(th,w,eng.edges,free=free)
    extra={}
    elapsed=clock()-start
    if validate:
        exact,tests=prices_cpu(th,w,eng.edges,free=free,validate=True)
        nz=exact>1.e-30
        rel=np.max(abs(s[nz]/exact[nz]-1))
        assert rel<.001,rel
        extra.update(max_relative_to_fp64=rel,**tests)
    eng.log('conditional',elapsed_price_s=elapsed,price_sum=s.sum(),nonzero=int((s>0).sum()),**extra)
    return s

