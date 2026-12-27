"""Numerics in the isometric symmetric-pair basis, with the supplied shifts."""
from pathlib import Path
import math
import numpy as np

HERE=Path(__file__).resolve().parent
OFF=HERE.parents[1]/'data'/'official'
CACHE=HERE.parent/'island_neon_real_femoco'
N=76
P,Q=np.tril_indices(N)
D=len(P)
S=np.where(P==Q,1.,np.sqrt(2.))
BITS=(7,8,9,10)

def unit(u):
    return u/np.linalg.norm(u,axis=-1,keepdims=True)

def reference():
    with np.load(CACHE/'femoco_ref_cache.npz') as data:
        assert np.array_equal(data['rows'],P) and np.array_equal(data['cols'],Q)
        assert np.array_equal(data['scale_pair'],S)
        beta=float(data['beta_1'])
        h=data['h1_thc']-0.5*int(data['electrons'])*data['S']+np.eye(N)*beta
        g=-22140.27335-float(data['ecore'])+float(data['electrons'])*beta
        return data['H2_mat'],h,g

def sample(path=None):
    if path is None:
        path=OFF/'sample_submission/dfthcsos/submission.npz'
    with np.load(path) as a:
        u=unit(a['U'].astype(float))
        w=a['W'].astype(float)
        return u,w,a['H2_I'].astype(float)-w.sum(axis=1),a['tree_edges']

def pack(x):
    return x[...,P,Q]*S

def unpack(x):
    a=np.empty(x.shape[:-1]+(N,N),x.dtype)
    a[...,P,Q]=a[...,Q,P]=x/S.astype(x.dtype)
    return a

def project(u):
    # Chunking keeps temporary gathers bounded for large frames.
    a=u.reshape(-1,N)
    p=np.empty((len(a),D),u.dtype)
    for i in range(0,len(a),192):
        v=a[i:i+192].T
        p[i:i+192]=(v[P]*v[Q]).T
    p*=S
    return p.reshape(u.shape[:-1]+(D,))

def factors(u,w):
    return (w.swapaxes(-1,-2)@project(u)).reshape(-1,D)

def gram_error(t,u,w):
    x=factors(u,w)
    f=x.T@x-t
    return float(np.linalg.norm(f))

def decode(z,tree,bits,live=False):
    arr=z.reshape(-1,N-1)
    t=arr*(np.pi/(1<<(bits-1)))
    s,c=np.sin(t),np.cos(t)
    v=np.zeros((len(arr),N)); v[:,0]=1.
    care=np.empty_like(arr,dtype=bool)
    if live:
        s[arr%(1<<(bits-1))==0]=0
        c[arr%(1<<(bits-1))==(1<<(bits-2))]=0
    for j,(p,q) in enumerate(tree):
        care[:,j]=v[:,p]!=0
        v[:,q]=v[:,p]*s[:,j]
        v[:,p]*=c[:,j]
    return (v,care) if live else v

def encode(u,tree,bits):
    # For every internal node the sign can be folded into its parent.
    # This leaves all angles in [0,pi), including exact zeros.
    a=u.reshape(-1,N).astype(float).copy()
    z=np.empty((len(a),N-1),np.int32)
    width=1<<(bits-1)
    for j in range(len(tree)-1,-1,-1):
        p,q=tree[j]
        x,y=a[:,p],a[:,q]
        val=np.rint(np.arctan2(y,x)*(width/np.pi)).astype(np.int32)
        z[:,j]=val%width
        a[:,p]=np.where((val//width)%2,-1.,1.)*np.hypot(x,y)
    return z

def adjoint(z,tree,bits,u,grad):
    """Gradient wrt angle integers, plus diagonal of the tree's pullback metric."""
    dtheta=2*np.pi/(1<<bits)
    angles=z*dtheta
    s,c=np.sin(angles),np.cos(angles)
    a=u.reshape(-1,N).copy()
    g=grad.reshape(-1,N).copy()
    deriv=np.empty(z.shape,float); diag=np.empty_like(deriv)
    for k in range(len(tree)-1,-1,-1):
        i,j=tree[k]
        deriv[:,k]=(g[:,j]*a[:,i]-g[:,i]*a[:,j])*dtheta
        diag[:,k]=(a[:,i]**2+a[:,j]**2)*dtheta**2
        a[:,i]=a[:,i]*c[:,k]+a[:,j]*s[:,k]
        g[:,i]=g[:,i]*c[:,k]+g[:,j]*s[:,k]
    return deriv,diag

def metric(h0,g0,u,w,o):
    coef=(w@o[...,None]).ravel()
    v=u.reshape(-1,N)
    h=h0-(v.T*coef)@v
    e,q=np.linalg.eigh(h)
    lam=abs(e).sum()+0.25*np.sum((abs(w).sum(1)+abs(o+w.sum(1)))**2)
    gap=g0+abs(e).sum()-e.sum()+0.5*np.sum(o**2)
    eff=np.sqrt(gap*(2*lam-gap)) if 0 < gap < 2*lam else None
    return dict(E_gap=float(gap),Lambda=float(lam),lambda_eff=eff),h,e,q.T

def one_error(z,tree,bits,h,e,basis):
    from scipy.optimize import linear_sum_assignment
    v=unit(decode(z,tree,bits))
    i,j=linear_sum_assignment(-abs(v@basis.T))
    return float(np.linalg.norm((v[i].T*e[j])@v[i]-h))

def one_descent(h,e,basis,tree,bits,sweeps=6):
    """Greedy rowwise integer minimization of the full one-body Frobenius error."""
    z=encode(basis,tree,bits)
    v=decode(z,tree,bits)
    before=one_error(z,tree,bits,h,e,basis)
    order=np.argsort(-abs(e))
    f=(v.T*e)@v-h
    rng=np.random.default_rng(945)
    for s in range(sweeps):
        moves=0
        for i in order:
            # At fixed other rows the only nonconstant term is 2 e_i v.T F_without v.
            base=f-e[i]*np.outer(v[i],v[i])
            local=2*e[i]*(base@v[i])
            g,d=adjoint_row(z[i],tree,bits,v[i],local)
            step=np.rint(-g/(np.maximum(d,1e-14)*(2*e[i]**2+1e-13))).clip(-2,2).astype(int)
            if not np.any(step): continue
            idx=np.flatnonzero(step)
            proposals=np.tile(z[i],(3+len(idx),1))
            proposals[0]+=step
            proposals[1]+=step*(rng.random(N-1)<.45)
            proposals[2]+=step*(rng.random(N-1)<.25)
            proposals[3+np.arange(len(idx)),idx]+=step[idx]
            proposals=proposals.clip(0,(1<<(bits-1))-1)
            candidates=decode(proposals,tree,bits)
            vals=e[i]*np.sum((candidates@base)*candidates,axis=1)
            k=np.argmin(vals)
            if vals[k]<e[i]*(v[i]@base@v[i])-1.e-19:
                z[i]=proposals[k];v[i]=candidates[k]
                f=base+e[i]*np.outer(v[i],v[i]);moves+=1
        if not moves: break
    after=one_error(z,tree,bits,h,e,basis)
    return z,dict(error_1_raw=before,error_1=after)

def adjoint_row(z,tree,bits,u,g):
    v=u.copy();g=g.copy()
    scale=2*np.pi/(1<<bits)
    s,c=np.sin(z*scale),np.cos(z*scale)
    a=np.empty(len(tree));d=np.empty(len(tree))
    for k in range(len(tree)-1,-1,-1):
        p,q=tree[k]
        a[k]=(g[q]*v[p]-g[p]*v[q])*scale
        d[k]=(v[q]**2+v[p]**2)*scale**2
        v[p]=v[p]*c[k]+v[q]*s[k]
        g[p]=g[p]*c[k]+g[q]*s[k]
    return a,d

def rotate_project(u,w,o,c):
    """Truncate the projector Gram, with orthogonal alignment of large columns."""
    gram=(u@u.swapaxes(1,2))**2
    _,eig=np.linalg.eigh(w.swapaxes(1,2)@gram@w)
    q=eig[:,:,::-1][:,:,:c]
    v=np.concatenate([w,(o+w.sum(1))[:,None]],axis=1)
    chosen=np.argsort(-np.linalg.norm(v,ord=1,axis=1),axis=1)[:,:c]
    ref=np.take_along_axis(v,chosen[:,None],axis=2)
    reduced=v@q
    a,_,b=np.linalg.svd(reduced.swapaxes(1,2)@ref,full_matrices=False)
    y=reduced@(a@b)
    return y[:,:-1],y[:,-1]-y[:,:-1].sum(1)

def hard(u,k):
    idx=np.argpartition(abs(u),-k,axis=-1)[...,-k:]
    z=np.zeros_like(u)
    np.put_along_axis(z,idx,np.take_along_axis(u,idx,axis=-1),axis=-1)
    return unit(z)
