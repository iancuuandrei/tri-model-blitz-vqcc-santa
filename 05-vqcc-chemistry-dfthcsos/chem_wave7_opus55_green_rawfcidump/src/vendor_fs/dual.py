# SPDX-License-Identifier: Apache-2.0
"""Convex dual of the offset-only minimization of the sum-of-squares gap."""
from raw import *
import time
def clipped(mat):
    d,b=np.linalg.eigh(mat)
    return (b*np.clip(d,0.,2.))@b.T
def minimum(a,g0,v=None,y=None,steps=4000,D=None,report=False):
    if D is None:D=1.5*np.eye(n)
    pa=pack(a)
    x=pack(D)
    last=x.copy()
    L=7.5
    start=time.monotonic()
    best=np.inf
    opt=None
    for k in range(steps):
        if y is None:
            res=v@x
            w2=res@x
        else:
            off=-(y@x)
            res=(-off)@y
            w2=off@off
        h=unpack(res+pa)
        nx=pack(clipped(unpack(x)-(1./L)*h))
        if k in [0,50,100] or (k+1)%100==0 or k==steps-1:
            ev=np.linalg.eigvalsh(h)
            bound=g0-pa@last-.5*(last@(v@last) if y is None else np.sum((y@last)**2))
            gap=g0+abs(ev).sum()-ev.sum()+.5*w2
            if gap<best:
                best=gap
                opt=unpack(x)
            if report and ((k+1)%1000==0 or k in [0,50,100] or k==steps-1):
                print(k,round(time.monotonic()-start,2),'gap',gap,'bound',bound,'h1 nuclear',abs(ev).sum(),'h1_f',np.linalg.norm(ev), 'gap_delta',best-bound,flush=True)
            if best-bound<2e-8: break
        x=nx+k/(k+3)*(nx-last)
        last=nx
    return opt,best
def makeY(u,w):
    u=u.astype(float)/np.linalg.norm(u.astype(float),axis=-1,keepdims=True)
    z=u[:,:,i]*u[:,:,j]*fac
    return (w.astype(float).transpose(0,2,1)@z).reshape(-1,len(fac))
def score(a,g0,y,w,off):
    h=a-unpack(off.ravel()@y)
    ev=np.linalg.eigvalsh(h)
    gap=g0+abs(ev).sum()-ev.sum()+.5*np.sum(off**2)
    lam=abs(ev).sum()+.25*np.sum((abs(w).sum(1)+abs(off.reshape(w.shape[0],w.shape[2])+w.sum(1)))**2)
    print('gap',gap,'lambda',lam,'eff',np.sqrt(gap*(2*lam-gap)),'h1',abs(ev).sum(),np.linalg.norm(ev),flush=True)
if __name__=='__main__':
    f=np.load('reference.npz')
    a,g0=f['a'],f['g0']
    path=Path('density.npy')
    if not path.exists():
        D,g=minimum(a,g0,f['v'],steps=3000,report=True)
        np.save(path,D)
        print('D',np.linalg.eigvalsh(D), 'diag', np.diag(D))
    D=np.load(path)
    for name in sys.argv[1:]:
        data=np.load(name+'.npz')
        u,w=data['u'],data['w'].astype(float)
        y=makeY(u,w)
        print(name,np.linalg.norm(y.T@y-f['v']))
        score(a,g0,y,w,-y@pack(D))
        d,g=minimum(a,g0,y=y,steps=2000,report=True,D=D)
        score(a,g0,y,w,-y@pack(d))

