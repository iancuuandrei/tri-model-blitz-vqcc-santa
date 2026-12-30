# SPDX-License-Identifier: Apache-2.0
"""Fresh starts without any historical vectors. Compare principal-orbital clusters and pivots."""
from grouping import *
from transfer import SHAPES
def pivots(count):
    m=matrix()
    residual=m.diagonal().copy()
    f=np.empty((count,D))
    for k in range(count):
        a=np.argmax(residual)
        assert residual[a]>0
        f[k]=(m[a]-f[:k,a]@f[:k])/np.sqrt(residual[a])
        residual-=f[k]**2
    return f
def orbital_step(u,w):
    # Residual tangent projection with a regularized row Gram preconditioner.
    y=ymat(u,w)
    r,b,c=w.shape
    m=matrix()
    gram=y@y.T
    z=(y@m-gram@y).reshape(r,c,D)
    del m,y
    out=np.empty_like(u)
    metric=gram.reshape(r,c,r,c)
    for k in range(r):
        g=np.einsum('bij,bj->bi',full(w[k]@z[k]),u[k])
        pre=(w[k]@metric[k,:,k]@w[k].T)*(u[k]@u[k].T)
        step=np.linalg.solve(pre+np.eye(b)*(1e-5+.001*np.trace(pre)/b),g)
        step-=u[k]*(u[k]*step).sum(1,keepdims=True)
        step/=np.maximum(1,np.linalg.norm(step,axis=1,keepdims=True)/.25)
        out[k]=unit(u[k]+.22*step)
    return out
def solve_one(v,lam,r,b,c,moving):
    u,w,summary=frame(v,lam,r,b,c)
    del v
    a=Blocks(u)
    x,hist=a.solve(a.x(w),[c]*r,ns=5)
    w=a.weights(x)
    del a
    summary['uniform']=hist
    summary['orbital']=[]
    for step in range(moving):
        new=orbital_step(u,w)
        a=Blocks(new)
        xx,hh=a.solve(a.x(w),[c]*r,ns=4)
        summary['orbital'].append(hh)
        if hh[-1]<hist[-1]:
            w=a.weights(xx)
            u=new
            hist=hh
        del a
    summary['final']=measure(ymat(u,w))
    assert abs(summary['final']-hist[-1])<2e-6
    return u,w,summary
def fresh(r,b,c):
    zero=time.monotonic()
    key=f'{r}_{b}_{c}'
    path=Path('fresh')
    path.mkdir(exist_ok=True)
    rec=dict(shape=[r,b,c],lower_mHa=1000*np.linalg.norm(eig[r*c:]))
    v=np.load('modes.npy',mmap_mode='r')
    u,w,z=solve_one(v[:r*c],eig[:r*c],r,b,c,2)
    rec['spectral']=z
    print(key,'spectral',z['baseline_two_sided'],z['two_sided'],z['uniform'],z['final'],peak(),time.monotonic()-zero,flush=True)
    del v
    np.savez(path/(key+'.npz'),U=u,W=w)
    f=np.load('chol.npy',mmap_mode='r')[:r*c]
    lam=np.square(np.linalg.norm(f,axis=1))
    u,w,z=solve_one(unit(f),lam,r,b,c,2)
    rec['pivot']=z
    print(key,'pivot',z['uniform'],z['final'],peak(),time.monotonic()-zero,flush=True)
    rec['peak_RSS']=peak()
    rec['seconds']=time.monotonic()-zero
    save(path/(key+'.json'),rec)
if __name__=='__main__':
    if not Path('chol.npy').exists(): np.save('chol.npy',pivots(max(r*c for r,b,c in SHAPES)))
    for shape in SHAPES:
        if not Path('fresh/%d_%d_%d.json'%shape).exists(): fresh(*shape)
