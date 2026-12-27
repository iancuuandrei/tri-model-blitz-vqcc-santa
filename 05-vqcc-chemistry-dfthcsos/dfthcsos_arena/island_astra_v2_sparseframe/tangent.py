"""Preconditioned Gauss-Newton refit of w at a fixed quantized orbital frame."""
from pathlib import Path
import numpy as np
import json
from mathframe import (N,D,reference,sample,decode,encode,project,gram_error,metric,rotate_project)
from fit import merge_order,share,evaluate,fixed_gap,PREV

def cg_refit(t,u,w,nsteps=16,ridge=.0001,dtype=np.float32):
    # J dw = x.T dy + dy.T x, dy = dw.T P. Both J and J^T act in
    # pair space. Never materialize the normal matrix in the R*B*C variables.
    p=project(u.astype(dtype))
    x=w.astype(dtype).swapaxes(1,2)@p
    r,b,c=w.shape; y=x.reshape(-1,D)
    gt=p@p.swapaxes(1,2)
    left=np.linalg.inv(gt+.10*np.eye(b,dtype=dtype))
    right=np.linalg.inv(x@x.swapaxes(1,2)+ridge*np.eye(c,dtype=dtype))
    def jt(f):
        return p@(y@f).reshape(r,c,D).swapaxes(1,2)
    def forward(h):
        dy=(h.swapaxes(1,2)@p).reshape(-1,D)
        a=y.T@dy
        return a+a.T
    def dot(a,b):
        return np.sum(a*b,dtype=float)
    f=t.astype(dtype)-y.T@y
    g=jt(f); z=left@g@right; d=z.copy()
    rz=dot(g,z)
    traj=[dict(step=0,linear_error=float(np.sqrt(dot(f,f))))]
    update=np.zeros(w.shape,dtype=dtype)
    for k in range(nsteps):
        l=forward(d)
        # jt is J^T/2 on symmetric residuals.
        alpha=rz/(.5*dot(l,l)+ridge*dot(d,d))
        update+=alpha*d
        f-=alpha*l
        grad=jt(f)-ridge*update
        z=left@grad@right
        rn=dot(grad,z)
        d=z+(rn/rz)*d
        rz=rn
        row=dict(step=k+1,linear_error=float(np.sqrt(dot(f,f))),rms_delta=float(np.sqrt(dot(update,update)/update.size)))
        print('CG',row,flush=True)
        traj.append(row)
    return w+update.astype(float),traj

def trial(t,h,g,z,tree,bits,w,o,nsteps,reg,prefix):
    u=decode(z,tree,bits).reshape(*w.shape[:2],N)
    wc,hist=cg_refit(t,u,w,nsteps,ridge=reg)
    np.savez(prefix+'.npz',words=z,w=wc,o=o,tree=tree,bits=bits,init=w)
    m=evaluate(t,h,g,z,tree,bits,wc,o,prefix+'_pass.npz')
    out=dict(trajectory=hist,metrics=m,regularization=reg)
    Path(prefix+'.json').write_text(json.dumps(out,indent=2)+'\n')
    return out

def main():
    t,h,g=reference()
    _,w,o,tree=sample(PREV)
    raw=np.load(PREV)['angle_words'][N:]
    z=encode(decode(raw,tree,10),tree,10)
    v=decode(z,tree,10).reshape(*w.shape[:2],N)
    z=share(z,merge_order(v,w,4))
    trial(t,h,g,z,tree,10,w,o,14,.0004,'cg31')
    u,w,o,tree=sample()
    w,o=rotate_project(u,w,o,34)
    for bits,steps in [(9,28),(10,22)]:
        z=np.load(f'angles{bits}.npz')['words']
        v=decode(z,tree,bits).reshape(*w.shape[:2],N)
        if bits==10:z=share(z,merge_order(v,w,4))
        trial(t,h,g,z,tree,bits,w,o,steps,.00015,'cg'+str(bits))

if __name__=='__main__':main()
