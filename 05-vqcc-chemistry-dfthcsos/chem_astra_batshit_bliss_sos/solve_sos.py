# SPDX-License-Identifier: Apache-2.0
"""Optimize the free identity offset, then reconstruct the one-body angle table."""
from metrics import *
from scipy.optimize import minimize
def signed(u,bro,loss=None):
    e=tree()
    s=np.pi/(1<<(bro-1))
    u=u.astype(float).copy()
    a=np.empty(u.shape[:-1]+(n-1,),np.int64)
    for k in range(n-2,-1,-1):
        p,q=e[k];x=u[...,p];y=u[...,q]
        b=1 if loss is None else 1<<int(loss[k])
        theta=(np.arctan2(y,x)+np.pi/2)%np.pi-np.pi/2
        a[...,k]=(np.rint(theta/(s*b))*b).astype(np.int64)
        a[...,k]=(a[...,k]+2**(bro-2))%(2**(bro-1))-2**(bro-2)
        z=a[...,k]*s
        u[...,p]=np.where(x*np.cos(z)+y*np.sin(z)<0,-1.,1.)*np.hypot(x,y)
    return a%(1<<bro)
def solve(x,h,g0,init=None,maxiter=180):
    # Minimize gap = g0 + 1/2 ||W||^2 + 2 Tr[(-H')_+].
    # Smooth absolute values only during the optimization, never during ranking.
    if init is None:
        init=-1.49*pack(np.eye(n))@x.T
    def objective(w):
        hp=h-unpack(w@x)
        d,Q=np.linalg.eigh(hp)
        sm=np.hypot(d,width)
        val=g0+.5*(w@w)+np.sum(sm-d)
        gw=w+x@pack((Q*(1-d/sm))@Q.T)
        return val,gw
    for width,it in ((.002,maxiter//3),(.000025,maxiter)):
        res=minimize(objective,init,method='L-BFGS-B',jac=True,options=dict(ftol=1.e-13,gtol=1.e-9,maxiter=it,maxcor=14))
        init=res.x
    return init
def select(x,h,g0,w,init,target=3.91505):
    # If the convex minimum is below the gate, interpolate to an allowed
    # value along the direction that makes H' more negative.
    def gap(o):
        d=np.linalg.eigvalsh(h-unpack(o@x))
        return g0+np.sum(abs(d)-d)+.5*(o@o)
    if gap(init)>target:return init
    directions=[-init, (x@pack(np.eye(n)))]
    best=None
    for dr in directions:
        lo,hi=0.,.004
        while gap(init+hi*dr)<target:hi*=2
        for _ in range(34):
            mid=(lo+hi)/2
            if gap(init+mid*dr)<target:lo=mid
            else:hi=mid
        z=init+hi*dr
        c=cost(h,x,w,z.reshape(w.shape[0],w.shape[2]),g0)['lambda_eff']
        if best is None or c<best[0]:best=(c,z)
    return best[1]
def assess(name,bro,refit=True,loss=None,save=True):
    f=np.load('reference.npz')
    r=np.load(name+'.npz')
    u,w=r['u'].astype(float),r['w'].astype(float)
    e=tree()
    words=r['words'] if 'words' in r else signed(u,bro,loss).reshape(-1,n-1)
    words=words.reshape(-1,n-1)
    u=decode(words*(np.pi/2**(bro-1)),e).reshape(u.shape)
    x=buildX(u,w)
    h=f['a'];g0=float(f['g0'])
    o=select(x,h,g0,w,solve(x,h,g0,w.sum(1).ravel()*-1.43,maxiter=135))
    hp=h-unpack(o@x)
    ev,Q=np.linalg.eigh(hp)
    q=signed(Q.T,bro,loss)
    table=np.vstack([q,words])
    offset=o.reshape(w.shape[0],w.shape[2])
    if save:
        return save_table(name+'-b'+str(bro)+'.npz',table,e,w,offset,bro)
    return cost(h,x,w,offset,g0,decode(q*(np.pi/2**(bro-1)),e))
def survey(name):
    f=np.load('reference.npz');r=np.load(name+'.npz')
    u,w=r['u'].astype(float),r['w'].astype(float)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    ref=f['v'];x=buildX(u,w)
    print(name,w.shape,'continuous',np.linalg.norm(x.T@x-ref))
    for k in (6,7,8,9,10,11,12,13,14,15,16):
        up=decode(signed(u,k)*(np.pi/2**(k-1)),tree())
        x=buildX(up,w)
        err=np.linalg.norm(x.T@x-ref)
        print(k,'rounding error_2',err,flush=True)
        if err<.0198:
            rep=assess(name,k)
            if rep['passed_screen']:break
if __name__=='__main__':
    for name in sys.argv[1:]:
        if ':' in name:
            path,b=name.split(':');assess(path,int(b))
        else:survey(name)
