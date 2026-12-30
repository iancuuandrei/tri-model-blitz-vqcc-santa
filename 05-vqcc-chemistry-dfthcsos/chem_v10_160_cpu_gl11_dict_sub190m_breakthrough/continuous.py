# SPDX-License-Identifier: Apache-2.0
"""#160. Exact packed H2 ALS and preconditioned shared-direction L-BFGS. See #147 and #156."""
from start import *
from mapping import design
sys.path.insert(0,str(F))
from chemistry import Chemistry,normalized,rotate,full,pack,lambda_h2
from scipy.optimize import linear_sum_assignment,minimize
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_info
import gc,math
C0=Chemistry()
M=np.load(F/'M.npy',mmap_mode='r')
ev=np.load('chem/ev.npy')
m2=ev@ev
I,J=np.tril_indices(76);scale=np.where(I==J,1.,np.sqrt(2.))
def proj(d):
    z=np.empty((len(d),len(I)))
    for i in range(0,len(d),80):
        a=d[i:i+80];z[i:i+80]=a[:,I]*a[:,J]*scale
    return z
def pull(G,d):
    out=np.empty_like(d)
    for i in range(0,len(d),40):
        sl=slice(i,i+40);out[sl]=2*(full(G[sl])@d[sl,:,None])[:,:,0]
    return out-(out*d).sum(1,keepdims=True)*d
def seed(K,ix):
    u0=np.load(old/'chem/relax_12_111_35.npz')
    u,w0=u0['U'],u0['W']
    h=w0.transpose(0,2,1)@((u@u.transpose(0,2,1))**2)@w0
    mass=np.sum(w0*(w0@h),-1)
    # Anchor the high-mass rows first. Merge conflicting projectors by nearest orientation.
    centers=np.zeros((K,76));weights=np.zeros(K)
    for i in np.argsort(-mass.sum(1)):
        j=i%len(ix)
        ids=ix[j]
        ix0=np.argsort(-mass[i])[:len(ids)]
        sim=(u[i,ix0]@centers[ids].T)**2
        a,perm=linear_sum_assignment(mass[i,ix0,None]*np.minimum(1,weights[ids][None,:]/1.e-7)*(1-sim))
        slots=ids[perm];rows=u[i,ix0[a]]
        centers[slots]=normalized(centers[slots]*weights[slots,None]+np.where((rows*centers[slots]).sum(1)<0,-1.,1.)[:,None]*mass[i,ix0[a],None]*rows)
        weights[slots]+=mass[i,ix0[a]]
    j=np.where(weights==0)[0];allrows=u.reshape(-1,76)
    if len(j):
        score=mass.ravel()*(1-((allrows@centers.T)**2).max(1)).clip(0)
        centers[j]=allrows[np.argsort(-score)[:len(j)]]
    return centers
def als(d,ix,c,n,w0=None):
    r,b=ix.shape
    z=proj(d);gram=(d@d.T)**2
    L=np.linalg.cholesky(gram[ix[:,:,None],ix[:,None,:]]+1e-12*np.eye(b))
    inv=np.linalg.inv(L)
    t=z@M@z.T
    del z
    A=inv@t[ix[:,:,None],ix[:,None,:]]@inv.transpose(0,2,1)
    cross=np.empty((r,r,b,b))
    for j in range(r):
        cross[j]=inv[j]@gram[ix[j,:,None],ix[:,None,:]]@inv.transpose(0,2,1)
    X=np.zeros((r,b,c)) if w0 is None else L.transpose(0,2,1)@w0
    U=cross@X[None,:,:,:]
    for _ in range(n):
        for j in range(r):
            q=U[j].transpose(1,0,2).reshape(b,r*c)
            eig,v=np.linalg.eigh(A[j]+X[j]@X[j].T-q@q.T)
            X[j]=v[:,-c:]*np.sqrt(eig[-c:].clip(0))
            U[:,j]=cross[:,j]@X[j]
    return inv.transpose(0,2,1)@X
def tensors(d,ix,W):
    z=proj(d);y=np.empty((len(ix),W.shape[2],len(I)))
    for j,ids in enumerate(ix):y[j]=W[j].T@z[ids]
    return y.reshape(-1,len(I))
def exact(y):
    return float(1000*np.sqrt(sum(np.sum((y[:,i:i+100].T@y-M[i:i+100])**2) for i in range(0,len(M),100))))
def solve(d,ix,W,steps):
    r,b,c=W.shape
    u=d[ix]
    h=W.transpose(0,2,1)@((u@u.transpose(0,2,1))**2)@W
    mass=np.zeros(len(d));np.add.at(mass,ix,2*np.sum(W*(W@h),-1))
    sd=np.sqrt(mass.clip(.0003*mass.mean()))[:,None]
    sw=np.sqrt(h.diagonal(axis1=1,axis2=2)[:,None,:]+.00065)
    def split(t):
        return d+t[:d.size].reshape(d.shape)/sd,W+t[d.size:].reshape(W.shape)/sw
    hist=[]
    def fg(t):
        u,w1=split(t);dn=normalized(u)
        y=tensors(dn,ix,w1)
        yy=y@y.T;G=y@M
        err=m2+(yy*yy).sum()-2*np.vdot(y,G)
        G=yy@y-G
        gw=np.empty_like(w1);gD=np.zeros_like(dn)
        for j,q in enumerate(G.reshape(r,c,-1)):
            a=dn[ix[j]]
            gw[j]=proj(a)@q.T;gD[ix[j]]+=pull(w1[j]@q,a)
        gD/=np.linalg.norm(u,axis=1)[:,None]
        hist.append(float(1e3*np.sqrt(max(0,err))))
        if len(hist)%20==1:print('step',len(hist),hist[-1],time.monotonic()-start,cap(),flush=True)
        return .25*err,np.r_[(gD/sd).ravel(),(gw/sw).ravel()]
    res=minimize(fg,np.zeros(d.size+W.size),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1e-14,maxcor=6,gtol=1e-10))
    a,z=split(res.x);return normalized(a),z,hist
def report(tag,d,ix,H,W,meta,hist):
    # Density offset and copy rotations preserve the two-body matrix exactly.
    y=tensors(d,ix,W)
    o=-(y@C0.d).reshape(len(W),-1)
    W,o=rotate(W,o,60)
    y=tensors(d,ix,W)
    HH=C0.base-full(o.ravel()@y)
    val,V=np.linalg.eigh(HH)
    lam=np.abs(val).sum()+lambda_h2(W,o)
    gap=C0.g0-2*np.minimum(val,0).sum()+.5*np.sum(o*o)
    order=linear_sum_assignment(-abs(d[H]@V))[1]
    measured=dict(e_c=exact(y),lambda_eff=float(np.sqrt(gap*(2*lam-gap))) if 0<gap<=2*lam else None,E_gap=gap,Lambda=lam,e1_tied_mHa=1000*np.linalg.norm((d[H].T*val[order])@d[H]-HH),e1_decoupled_mHa=1000*np.linalg.norm((V*val)@V.T-HH))
    print(tag,measured,cap(),flush=True)
    np.savez('chem/'+tag+'.npz',D=d,ix=ix,H=H,W=W,H2_I=o+W.sum(1),H1_free=V.T)
    g.safe_dump_json('chem/'+tag+'.json',dict(tag=tag,design=meta,history=hist,metrics=measured,seconds=time.monotonic()-start,peak=cap()))
def train(K,r,b,c,steps):
    tag=f'A_{K}_{r}_{b}_{c}'
    ix,H,meta=design(K,r,b)
    d=seed(K,ix)
    W=als(d,ix,c,9)
    print(tag,'ALS',exact(tensors(d,ix,W)),cap(),flush=True)
    d,W,hist=solve(d,ix,W,steps)
    W=als(d,ix,c,5,W)
    report(tag,d,ix,H,W,meta,hist)
if __name__=='__main__':
    print(threadpool_info(),cap(),flush=True)
    for args in sys.argv[1:]:
        start=time.monotonic()
        train(*map(int,args.split('_')))

