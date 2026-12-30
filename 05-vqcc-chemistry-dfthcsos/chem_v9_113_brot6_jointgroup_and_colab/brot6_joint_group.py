# SPDX-License-Identifier: Apache-2.0
"""Run via python -B guard.py brot6_joint_group.py 24 28 36.
Joint grouped discrete descent. The proposal surrogate never decides acceptance."""
from guard import peak
import numpy as np,ctypes as ct,sys,json,time,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
def lab(n):return next(root.parent.glob('chem_v9_'+str(n)+'_*'))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
Mfile=lab(105)/'M.npy'
assert sha(Mfile)=='2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e'
def matrix():return np.load(Mfile,mmap_mode='r')
N=76;I,J=np.tril_indices(N);S=np.where(I==J,1.,np.sqrt(2.));D=len(I)
def T(x):return x.swapaxes(-1,-2)
def proj(u):
    v=u.reshape(-1,N)
    p=np.empty((len(v),D))
    for j in range(0,len(v),96):
        z=v[j:j+96];p[j:j+96]=z[:,I]*z[:,J]*S
    return p.reshape(*u.shape[:-1],D)
def decode(e,q):
    u=np.zeros((*q.shape[:-1],N));u[...,0]=1.
    for i,(a,b) in enumerate(e):
        z=q[...,i]*(np.pi/32)
        u[...,b]=u[...,a]*np.sin(z);u[...,a]*=np.cos(z)
    return u
def encode(e,u):
    x=u.copy();q=np.empty((*x.shape[:-1],75),np.int32)
    for i in reversed(range(75)):
        a,b=e[i];q[...,i]=np.rint(np.arctan2(x[...,b],x[...,a])*(32/np.pi)).astype('i')%32
        t=q[...,i]*(np.pi/32)
        x[...,a]=x[...,a]*np.cos(t)+x[...,b]*np.sin(t)
    return q
def replay(u,w):
    y=(T(w)@proj(u)).reshape(-1,D)
    m=matrix();loss=0.
    for j in range(0,D,96):
        h=y[:,j:j+96].T@y-m[j:j+96]
        loss+=np.vdot(h,h)
    return float(1000*np.sqrt(loss))
def geometry(u):
    # Q = iL P, whitened separately. G is the full block Gram.
    r,b,_=u.shape
    inv=np.linalg.inv(np.linalg.cholesky((u@T(u))**2))
    q=proj(u)
    for j in range(r):q[j]=inv[j]@q[j]
    m=matrix()
    H=np.empty((r,b,b))
    for j in range(r):H[j]=(q[j]@m)@q[j].T
    norm=float(np.vdot(m,m));del m
    flat=q.reshape(-1,D)
    G=flat@flat.T
    return G,(H+T(H))*.5,inv,norm
def action(g,k):
    r,b,_=k.shape
    return g@(k@g.T.reshape(r,b,b)).reshape(r*b,b)
def normal(G,k):return np.stack([action(g,k) for g in G.reshape(len(k),k.shape[1],-1)])
def err(G,H,K,norm):
    return float(1000*np.sqrt(max(0,norm-np.vdot(K,2*H-normal(G,K)))))
def covariance(u,old,w,c,n,order=None):
    G,H,inv,norm=geometry(u)
    r,b,_=H.shape
    X=inv@((u@T(old))**2)@w
    K=X@T(X)
    root=np.empty((r,b,c))
    history=[]
    for step in range(n):
        for j in (range(r) if order is None else order):
            a=H[j]+K[j]-action(G[j*b:(j+1)*b],K)
            d,V=np.linalg.eigh((a+a.T)*.5)
            root[j]=V[:,-c:]*np.sqrt(d[-c:].clip(0))
            K[j]=root[j]@root[j].T
        if step in (0,n-1):history.append(err(G,H,K,norm))
    return T(inv)@root,history[-1],history[0]
def signed(u,steps=400,tol=2e-11):
    G,H,inv,norm=geometry(u)
    K=np.zeros_like(H);p=H.copy();r=H.copy();rr=np.vdot(r,r)
    for i in range(steps):
        a=normal(G,p);alpha=rr/np.vdot(a,p)
        K+=alpha*p;r-=alpha*a
        d=np.vdot(r,r)
        if d<tol**2:break
        p=r+d/rr*p;rr=d
    grad=H-normal(G,K)
    val=err(G,H,K,norm)
    # Independent evaluation on the original packed M.
    del G,H
    q=proj(u)
    for j in range(len(q)):q[j]=inv[j]@q[j]
    F=q.reshape(-1,D)
    m=matrix();loss=0.
    for j in range(0,D,96):
        a=(K@q[:,:,j:j+96]).reshape(len(F),-1)
        h=a.T@F-m[j:j+96];loss+=np.vdot(h,h)
    return dict(signed_mHa=float(1000*np.sqrt(loss)),normal_residual=float(np.linalg.norm(grad)),
                iterations=i+1,gram_mHa=val)
opt=ct.CDLL(str(root/'givens.dll')).optimize
opt.argtypes=[ct.c_int]*3+[ct.c_void_p]*6
def propose(e,q,u,w,scale,comp):
    # For A=w_i Y, d=pp(new)-pp(old), h=A.A, the leading loss change
    # divided by 4 is -d.E.A + h*d.d/2. Maximize its negative on the sphere.
    r,b,c=w.shape
    P=proj(u);Y=T(w)@P
    y=Y.reshape(-1,D)
    G=y@y.T
    z=y@matrix()
    z-=G@y
    z=z.reshape(r,c,D)
    edits=0
    q1=q.copy()
    H=np.empty((N,N));v=np.empty(N)
    for j in range(r):
        g=w[j]@z[j]
        if comp:g-=np.linalg.solve(P[j]@P[j].T,P[j]@g.T).T@P[j]
        h=((w[j]@(Y[j]@Y[j].T))*w[j]).sum(-1)
        g+=P[j]*(scale*h[:,None])
        for a,t in zip(g,q1[j]):
            H[I,J]=H[J,I]=a/S
            edits+=opt(6,2,0,e.ctypes.data,H.ctypes.data,None,None,t.ctypes.data,v.ctypes.data)
    return q1,edits
def prune(u,w,target):
    # Marginal projected copy loss of deleting a row. Refit the remaining atoms.
    while u.shape[1]>target:
        inv=np.linalg.inv((u@T(u))**2)
        A=w@(T(w)@((u@T(u))**2)@w)
        price=(w*A).sum(-1)/np.diagonal(inv,axis1=1,axis2=2)
        rr=np.arange(len(u));j=price.argmin(1)
        w=w-inv[rr,:,j,None]*(w[rr,j]/inv[rr,j,j,None])[:,None]
        keep=np.arange(u.shape[1])[None]!=j[:,None]
        u=u[keep].reshape(len(u),-1,N);w=w[keep].reshape(len(w),-1,w.shape[-1])
    return u,w
def init(r):
    path={24:lab(105)/'checkpoints/24_63_24.npz',28:lab(109)/'tuned/28_47_22.npz',
          36:lab(109)/'tuned/34_47_18.npz'}[r]
    with np.load(path) as z:u,w=z['U'],z['W']
    c={24:24,28:20,36:18}[r]
    if r==36:
        u0=u.copy();u,w=prune(u,w,31)
        # Reuse the highest-energy axes in two extra groups with private
        # corrections selected from pruned directions.
        m=matrix();diag=np.diag(m)[I==J];axes=np.eye(N)[np.argsort(-diag)[:15]]
        left=[]
        for a,b in zip(u0,u):
            lost=a[np.max(abs(a@b.T),1)<.999999]
            left.extend(lost)
        p=proj(np.asarray(left));s=np.sum((p@m)*p,1)
        z=np.asarray(left)[np.argsort(-s)[:32]]
        u=np.concatenate((u,[np.vstack((axes,z[j::2])) for j in (0,1)]))
        w=np.concatenate((w,np.zeros((2,31,c))))
    return u,w,c,path
def select(u,w):
    trees=json.loads((lab(107)/'trees.json').read_text())['edges']
    with np.load(lab(106)/'exports/15_95_29_margin.npz') as z:trees['margin']=z['tree_edges'].tolist()
    h=(w*(w@(T(w)@((u@T(u))**2)@w))).sum(-1)
    def cost(e):
        v=decode(e,encode(e,u));return float(np.sum(h*(1-(v*u).sum(-1)**2)))
    vals={k:cost(e) for k,e in trees.items()}
    key=min(vals,key=vals.get);e=np.array(trees[key],np.int32)
    rng=np.random.default_rng(113)
    best=vals[key]
    for _ in range(100):
        x,y=rng.choice(np.arange(1,N),2,replace=False)
        trial=np.where(e==x,y,np.where(e==y,x,e)).astype('i')
        val=cost(trial)
        if val<best:e,best=trial,val
    return e,key,vals,best
def write(name,e,q,w):
    np.savez(name+'.npz',words2=q.reshape(-1,75).astype('u1'),tree_edges=e,bits=6,w_b_rho_c=w)
def train(r,rounds=22):
    start=time.monotonic()
    u,w,c,path=init(r)
    e,key,vals,score=select(u,w)
    q=encode(e,u);v=decode(e,q)
    name='joint_'+str(r)
    data=dict(shape=[r,u.shape[1],c],source=str(path.relative_to(root.parent)),source_sha256=sha(path),
        tree=key,losses=vals,tree_loss=score,round_mHa=replay(v,w),history=[])
    w,value,first=covariance(v,u,w,c,12)
    u=v
    data.update(initial_mHa=value,first_mHa=first)
    write(name+'_init',e,q,w)
    print(r,key,data['round_mHa'],first,value,peak(),flush=True)
    for j in range(rounds):
        scale=[.7,.45,.28,.52,.33,.2][j%6]
        comp=j%2==1
        trial,edits=propose(e,q,u,w,scale,comp)
        v=decode(e,trial)
        try:g,val,_=covariance(v,u,w,c,5)
        except np.linalg.LinAlgError:val=float('inf')
        ok=val<value
        if ok:u,w,q,value=v,g,trial,val
        else:w,value,_=covariance(u,u,w,c,6)
        rec=dict(step=j,scale=scale,comp=comp,edits=edits,accepted=ok,mHa=value,
            seconds=round(time.monotonic()-start,2),peak=peak())
        data['history'].append(rec)
        print(r,rec,flush=True)
        write(name,e,q,w)
        Path(name+'.json').write_text(json.dumps(data,indent=2))
    w,value,_=covariance(u,u,w,c,65)
    exact=replay(decode(e,q),w)
    assert abs(exact-value)<1e-5
    write(name,e,q,w)
    data.update(psd_mHa=exact,gram_mHa=value,sha256=sha(name+'.npz'),peak=peak())
    Path(name+'.json').write_text(json.dumps(data,indent=2))
    print(r,exact,peak(),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:train(int(s))
