# SPDX-License-Identifier: Apache-2.0
"""A posteriori lower bound on error_2 for fixed rows, independent of weights and copy count."""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
from chem import N,step,pack,decode,problem,P,exact

def lower(u,G,steps=110):
    r,b,n=u.shape
    p=pack(u)
    # Row-orthonormal frames avoid the square of the raw projector condition number.
    q=np.linalg.qr(p.transpose(0,2,1),mode='reduced')[0].transpose(0,2,1).copy()
    f=q.reshape(-1,P)
    gram=(f@f.T).reshape(r,b,r,b).transpose(0,2,1,3).copy()
    def apply(z):
        return ((gram@z[None,:,:,:])@gram.transpose(0,1,3,2)).sum(1)
    rhs=(q@G)@q.transpose(0,2,1)
    z=np.zeros_like(rhs)
    d=res=rhs
    rr=np.sum(res*res)
    for it in range(steps):
        h=apply(d)
        alpha=rr/(d*h).sum()
        z+=alpha*d
        res=res-alpha*h
        rr2=(res*res).sum()
        if rr2<1.e-23:break
        d=res+(rr2/rr)*d
        rr=rr2
    z=.5*(z+z.transpose(0,2,1))
    e=G-f.T@(z@q).reshape(-1,P)
    e=.5*(e+e.T)
    def maxeval(v):
        return np.linalg.eigvalsh((q@v)@q.transpose(0,2,1))[:,-1].max()
    # The dual bound needs only negativity, not convergence of the normal equations.
    delta=max(float(maxeval(e)),0.)+2.e-11
    y=e.copy()
    y.flat[::P+1]-=delta
    largest=float(maxeval(y))
    assert largest<0
    bound=float(np.sum(y*G)/np.linalg.norm(y))
    # A second valid witness drops the group restriction and the PSD constraint.
    # Every feasible matrix is supported on the joint span of these rows.
    joint=np.linalg.qr(f.T,mode='reduced')[0]
    captured=joint.T@(G@joint)
    remainder=G-(joint@captured)@joint.T
    proj=float(np.linalg.norm(remainder))
    leakage=float(np.linalg.norm(joint.T@(remainder@joint)))
    assert leakage<1.e-10
    best=max(proj,bound)
    return dict(bound_mHa=best*1.e3,projection_mHa=proj*1.e3,projection_leakage=leakage,
        dual_mHa=bound*1.e3,dual_max_eig=largest,diagonal_shift=delta,
        unconstrained_residual_mHa=1.e3*float(np.linalg.norm(e)),iterations=it+1,
        infeasible_for_all_weights_at_20mHa=bool(best>.02000001))
def main(path,steps=110):
    z=np.load(path);w=z['W']
    t=z['words'] if 'words' in z else z['angle_words'][N:]
    e=z['tree'] if 'tree' in z else z['tree_edges']
    u=decode(t*step,e).reshape(*w.shape[:2],N)
    g=problem()['G']; st=time.time()
    ans=lower(u,g,steps)
    ans.update(input=str(path),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
      shape=list(w.shape),achieved_mHa=1000*exact(u,w,g),seconds=time.time()-st)
    print(ans,flush=True)
    Path(str(path)+'.bound.json').write_text(json.dumps(ans,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
