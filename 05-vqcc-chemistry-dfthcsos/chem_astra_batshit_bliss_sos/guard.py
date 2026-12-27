# SPDX-License-Identifier: Apache-2.0
"""Feasible guarded control. Separate from the raw-data runs.
Keep the decoded X:offset invariant while walking in copy subspaces.
Rebuild h1 and eigenpair assignment on every offset correction.
"""
from metrics import *
from scipy.optimize import minimize
def transpose(a):return a.swapaxes(-1,-2)
def precon(a,eps):
    d,Q=np.linalg.eigh(a)
    return (Q/np.sqrt(np.maximum(d,0)[:,None,:]+eps))@transpose(Q)
def refit(z,f,maxit=145):
    v,u=unpack_words(z,7)
    w0=z['W']
    off=z['H2_I']-w0.sum(1)
    r,b,c=w0.shape
    p=basis(u)
    g=f['v']
    norm0=float((g*g).sum())
    k=p.reshape(-1,len(i))
    K=(k@k.T).reshape(r,b,r,b).transpose(0,2,1,3).copy()
    a=(p@g)@transpose(p)
    gram=K[np.arange(r),np.arange(r)]
    L=precon(gram,.008)
    R=precon(transpose(w0)@gram@w0,.0001)
    o=R@off[:,:,None]
    o/=np.linalg.norm(o,axis=1,keepdims=True)
    F=(np.eye(c)-o@transpose(o))@R
    assert np.max(abs(F@off[:,:,None]))<1.e-10
    vals=[]
    def obj(y):
        w=w0+L@y.reshape(w0.shape)@F
        t=K@w[None]
        pred=(t@transpose(t)).sum(1)
        res=pred-a
        err2=norm0+(((res-a)@w)*w).sum()
        grad=L@(res@w)@transpose(F)
        vals.append(np.sqrt(max(0,err2)))
        return 2.5e5*err2,1.e6*grad.ravel()
    initial=np.zeros_like(w0).ravel()
    print('initial error_2',np.sqrt(obj(initial)[0]/2.5e5))
    def early(x):
        if len(vals)%10==0:print(len(vals),vals[-1],flush=True)
        if vals[-1]<.019865:raise StopIteration()
    result=minimize(obj,initial,method='L-BFGS-B',jac=True,callback=early,
        options={'ftol':1.e-14,'gtol':1.e-10,'maxiter':maxit,'maxcor':8})
    step=L@result.x.reshape(w0.shape)@F
    print('weight refit',result.message,'min',min(vals),'nfev',len(vals),'off residual',np.linalg.norm(step@off[...,None]),flush=True)
    def err(mu):
        w=w0+mu*step
        t=K@w[None]
        return np.sqrt(norm0+((((t@transpose(t)).sum(1)-2*a)@w)*w).sum())
    target=.019947
    if err(1)<target:
        lo,hi=0.,1.
        for _ in range(32):
            mid=.5*(lo+hi)
            if err(mid)<target:hi=mid
            else:lo=mid
        step*=hi
    return w0+step,off
def adjust_offsets(z,w,off,f,target=.019945,gaptarget=3.914902):
    v,u=unpack_words(z,7)
    x=buildX(u,w);h=f['a'];g0=float(f['g0'])
    o=off.ravel().copy()
    for it in range(25):
        hp=h-unpack(o@x)
        d,Q=assign(v,hp)
        gap=g0+np.sum(abs(d)-d)+.5*o@o
        diff=(v.T*d)@v-hp
        e1=np.linalg.norm(diff)
        gh1=((Q*np.sum((v@diff)*v,axis=1))@Q.T-diff)/e1
        J=np.array([-x@pack(gh1),o+x@pack((Q*(1-np.sign(d)))@Q.T)])
        if it<3:print('offset',it,e1,gap,flush=True)
        if max(abs(e1-target),abs(gap-gaptarget))<1.e-10:break
        shift=J.T@np.linalg.solve(J@J.T,np.array([target-e1,gaptarget-gap]))
        o+=shift
    return o.reshape(off.shape)
if __name__=='__main__':
    f=np.load('reference.npz')
    z=dict(np.load('strict/inherited/guarded.npz'))
    w,off=refit(z,f)
    new=adjust_offsets(z,w,off,f)
    z.update(W=w,H2_I=new+w.sum(1))
    out=diagnose(z)
    print(out)
    np.savez('margin.npz',**z)
    write('margin.json',out)
