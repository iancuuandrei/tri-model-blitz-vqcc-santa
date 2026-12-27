# SPDX-License-Identifier: Apache-2.0
"""Reduced weight least squares and leave-one-out projector-column selection."""
from common import *
from compressed import Table,Compressed,F64,dot
def refit(q,W,E,M,steps=470,price=1.2e-6):
    table=Table(gpu(M,F64),E,gpu(W,F64),gpu(q,F64))
    F=Compressed(table,price)
    x=table.w.flatten().float()
    f0=float(F.value_grad(x)[0])
    fn=solver(F,x,hist=10,eps=.00018)
    x=fn(x,steps)
    f1=float(F.value_grad(x)[0])
    if not f1<=f0:return W
    return cpu(x).reshape(W.shape).astype(float)
def prune(q,W,E,b):
    # Remove the projector with the smallest orthogonal residual after
    # readjusting all other coefficients. Update the Gram inverse after
    # each drop, so near-duplicates cannot both disappear at zero cost.
    assert 0<b<q.shape[1]
    V=decode_on(q,E)
    retq=[];retw=[]
    for q0,w0,u in zip(q,W,V):
        g=(u@u.T)**2
        h=np.linalg.inv(g+1e-8*np.eye(len(u)))
        for k in range(len(u)-b):
            r2=1./h.diagonal()
            wnorm=(w0*w0).sum(1)
            y=w0.T@g@w0
            d=2*r2*np.sum((w0@y)*w0,1)-(r2*wnorm)**2
            i0=np.argmin(d)
            keep=np.arange(len(w0))!=i0
            w0=(w0-h[:,i0,None]*r2[i0]*w0[i0])[keep]
            h=(h-np.outer(h[:,i0],h[i0])*r2[i0])[keep][:,keep]
            g=g[keep][:,keep];q0=q0[keep]
        retq.append(q0);retw.append(w0)
    return np.array(retq),np.array(retw)
def cuts(q,W,E,c):
    # Orthogonal truncation in projector space. Orient close to the
    # original columns (low negative mass) by a polar alignment.
    from scipy.linalg import qr
    u=decode_on(q,E)
    out=[]
    for v,w in zip(u,W):
        g=(v@v.T)**2
        lam,z=np.linalg.eigh(w.T@g@w)
        r=w@z[:,-c:]
        ix=qr(r.T@w,pivoting=True,mode='economic')[2][:c]
        p,_,a=np.linalg.svd(r.T@w[:,ix])
        R=p@a
        h=r.T@r
        step=1/np.linalg.eigvalsh(h)[-1]
        for _ in range(60):
            p,_,a=np.linalg.svd(R-step*(r.T@np.minimum(0,r@R)))
            R=p@a
        out.append(r@R)
    return np.stack(out)
def shrink_block(src,dst,b,c):
    M,A,G,D=reference();D=D/np.linalg.norm(D)
    target=M+.00205*np.outer(D,D)
    q,W,E=load_grid(src)
    if b<q.shape[1]:
        q,W=prune(q,W,E,b)
    if c<W.shape[-1]:W=cuts(q,W,E,c)
    print(dst,'after drop',exact(q,W,E,M),flush=True)
    W=refit(q,W,E,target,1350,1.3e-6)
    grid_save(dst,q,W,E,M)
if __name__=='__main__':
    init()
    for arg in sys.argv[1:]:
        src,dst,b,c=arg.split(':')
        shrink_block(src,dst,int(b),int(c))
        clear()
