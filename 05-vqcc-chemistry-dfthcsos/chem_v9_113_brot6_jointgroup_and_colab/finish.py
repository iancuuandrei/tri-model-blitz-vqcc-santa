# SPDX-License-Identifier: Apache-2.0
"""Exact finite angle score and two independent signed relaxations."""
from refine import *
def finite(e,q,w,hot=2):
    u=decode(e,q);r,b,c=w.shape
    P=proj(u);Y=T(w)@P
    y=Y.reshape(-1,D)
    E=y.T@y;E-=matrix() # residual model - target
    a=w@Y
    # Deliberately test all 75 x 64 alternatives of high-mass rows, not a local Taylor model.
    ids=np.argsort(-(a*a).sum(-1),axis=1)[:,:hot]+np.arange(r)[:,None]*b
    indices=ids.ravel()
    aa=a.reshape(-1,D)[indices]
    del a
    z=aa@E
    h=(aa**2).sum(1)
    mu=(w.reshape(-1,c)[indices]**2).sum(1)
    x=q.reshape(-1,75)[indices]
    p=P.reshape(-1,D)[indices]
    del P
    def basis(word):
        t=np.array(word)*np.pi/32
        return np.stack((np.cos(t),np.sin(t),np.cos(2*t),np.sin(2*t)),axis=-1)
    B=basis(np.arange(64))
    phase=np.arange(0,64,8)
    coeff=np.linalg.pinv(np.column_stack((np.ones(8),B[phase])))[1:]
    cost=np.zeros((len(indices),75,64))
    # A projector with one variable split has only four non-constant harmonics.
    for j in range(75):
        v=x[:,None,:].repeat(8,axis=1)
        v[:,:,j]=phase
        A=coeff@proj(decode(e,v))
        L=(A.reshape(-1,D)@E).reshape(A.shape)@T(A)
        Q=A@T(A)
        F=B[None]-B[x[:,j],None]
        ad=(F@(A@aa[...,None])).squeeze(-1)
        lin=(F@(A@z[...,None])).squeeze(-1)
        dd=((F@Q)*F).sum(-1);quad=((F@L)*F).sum(-1)
        dx=mu[:,None]*dd
        cost[:,j]=4*lin+2*mu[:,None]*quad+2*h[:,None]*dd+2*(ad+dx)**2-dx**2
    # Compare against a literal direct recomputation for the best edit.
    i,j,k=np.unravel_index(cost.argmin(),cost.shape)
    single=q.copy()
    single.reshape(-1,75)[indices[i],j]=k
    baseline=float(np.vdot(E,E));pred=float(cost[i,j,k])
    del E
    check=(replay(decode(e,single),w)/1000)**2-baseline
    assert abs(check-pred)<1.e-11
    trial=q.copy()
    for row,hist in zip(indices,cost):
        j,k=np.unravel_index(hist.argmin(),hist.shape)
        if hist[j,k]<-1.e-16:trial.reshape(-1,75)[row,j]=k
    def solve(v):
        vl=decode(e,v)
        g,val,_=covariance(vl,u,w,c,8)
        return v,g,val
    candidates=[solve(trial),solve(single),solve(q)]
    ind=np.argmin([f[-1] for f in candidates])
    return (*candidates[ind],dict(exact_choices=cost.size,rows=len(indices),best_pred=pred,actual_delta=check,
                                     mode=['batch','single','refit'][ind],trials=[g[-1] for g in candidates]))
def split_floor(u):
    r,b,_=u.shape
    def white(v):
        x=v.reshape(-1,N);L=np.linalg.cholesky((x@x.T)**2)
        return np.linalg.solve(L,proj(x))
    n=r//2
    a=white(u[:n]);b=white(u[n:])
    L,s,V=np.linalg.svd(a@b.T,full_matrices=False)
    m=matrix()
    def h(A):
        out=np.empty((len(A),len(A)))
        for j in range(0,len(A),96):out[j:j+96]=(A[j:j+96]@m)@A.T
        return out
    x=h(a);y=h(b)
    norm=np.vdot(m,m)
    del m,a,b
    f=L.T@x@L;g=V@y@V.T
    t=np.outer(s,s)
    den=1.-t*t;sel=den>1.e-11
    sq=norm-np.vdot(y,y)-np.sum((f-t*g)[sel]**2/den[sel])
    check=norm-np.vdot(x,x)-np.sum((g-t*f)[sel]**2/den[sel])
    assert abs(check-sq)<1.e-9
    return dict(two_supergroups_mHa=float(1000*np.sqrt(sq)),reverse_mHa=float(1000*np.sqrt(check)),
                max_cos=float(s.max()),singular=int((~sel).sum()))
def floors(u,steps=2500):
    G,H,inv,norm=geometry(u)
    low=float(np.linalg.eigvalsh(G)[0])
    del G,H,inv
    res=signed(u,steps,tol=4e-12)
    if low>1.e-10:
        res['normal_lower_mHa']=float(np.sqrt(max(0,res['signed_mHa']**2-(1000*res['normal_residual']/low)**2)))
    res['min_gram_eval']=low
    return res
def complete(r):
    tag='refined_'+str(r);final='best_'+str(r)
    e,q,w=read(tag);u=decode(e,q)
    info=dict(shape=list(w.shape),pre=replay(u,w))
    print(r,'init',info,flush=True)
    q,w,val,info['finite']=finite(e,q,w)
    print(r,'finite',val,info['finite'],peak(),flush=True)
    u=decode(e,q)
    for k in range(8):
        trial,ct,kept=sweep(e,q,u,w,[1.45,1.15,.95,1.8][k%4])
        v=decode(e,trial);g,y,_=covariance(v,u,w,w.shape[2],5)
        if y<val:q,w,u,val=trial,g,v,y
        info.setdefault('extended',[]).append([k,ct,kept,val])
        print(r,k,val,peak(),flush=True)
    w,value,_=covariance(u,u,w,w.shape[2],120)
    write(final,e,q,w)
    e,q,w=read(final);u=decode(e,q)
    psd=replay(u,w)
    assert abs(psd-value)<1e-5
    from exchange import two as stable_split
    info.update(psd_mHa=psd,psd_gram_mHa=value,sha256=sha(final+'.npz'),**stable_split(u))
    print(r,info,peak(),flush=True)
    Path(final+'.json').write_text(json.dumps(info,indent=2))
    info.update(**floors(u),peak=peak())
    print(r,info,flush=True)
    Path(final+'.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    for s in sys.argv[1:]:complete(int(s))

