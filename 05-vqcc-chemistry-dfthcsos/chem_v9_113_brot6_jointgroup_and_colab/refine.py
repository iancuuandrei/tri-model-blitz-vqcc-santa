# SPDX-License-Identifier: Apache-2.0
from brot6_joint_group import *
def read(name):
    with np.load(name+'.npz') as z:
        w=z['w_b_rho_c'];e=z['tree_edges'].astype('i');q=z['words2'].reshape(*w.shape[:2],75).astype('i')
    return e,q,w
def sweep(e,q,u,w,scale):
    r,b,c=w.shape
    P=proj(u);Y=T(w)@P
    y=Y.reshape(-1,D)
    z=y@matrix();z-=(y@y.T)@y;z=z.reshape(r,c,D)
    q1=q.copy()
    H=np.empty((N,N));v=np.empty(N)
    for j in range(r):
        g=w[j]@z[j]
        h=((w[j]@(Y[j]@Y[j].T))*w[j]).sum(-1)
        # Limit the normalized perturbation at near-zero mass, where the linear
        # model is unreliable. Angular optimization still visits the full grid.
        h=np.maximum(h,1.25*np.linalg.norm(g,axis=1))
        g+=P[j]*(scale*h[:,None])
        for a,t in zip(g,q1[j]):
            H[I,J]=H[J,I]=a/S
            opt(6,2,0,e.ctypes.data,H.ctypes.data,None,None,t.ctypes.data,v.ctypes.data)
    v=decode(e,q1);A=w@Y
    # Rank-two difference with W unchanged. Compute the exact squared residual
    # change separately for each proposed replacement, including d^T E d.
    delta=proj(v);delta-=P;del P
    d=delta.reshape(-1,D)
    lin=np.einsum('ijk,ijk->ij',delta,w@z)
    mu=(w*w).sum(-1)
    dot=np.einsum('ijk,ijk->ij',A,delta)
    h=np.einsum('ijk,ijk->ij',A,A)
    dd=np.einsum('ijk,ijk->ij',delta,delta)
    del A,z
    quad=np.einsum('ij,ij->i',d,d@matrix()).reshape(r,b)
    quad-=((d@y.T)**2).sum(-1).reshape(r,b)
    costs=-4*lin-2*mu*quad+2*h*dd+2*(dot+mu*dd)**2-(mu*dd)**2
    take=costs< -1e-16
    q1[~take]=q[~take];v[~take]=u[~take];delta[~take]=0
    count=int(take.sum())
    # Account for cross-terms on a greedy subset, including all groups.
    # Quadratic model Z_i = d_i A_i^T + A_i d_i^T + mu_i d_i d_i^T.
    # The only omitted term comes from distinct simultaneous moves inside
    # the same group. The subsequent exact block fit and descent test cover it.
    ix=np.flatnonzero(take)
    if count:
        a=(w@Y).reshape(-1,D)[ix]
        dd=d[ix]
        a+=.5*mu.ravel()[ix,None]*dd
        dx=dd@a.T
        corr=4*((dd@dd.T)*(a@a.T)+dx*dx.T)
        np.fill_diagonal(corr,0.)
        local=costs.ravel()[ix].copy()
        keep=np.zeros(count,bool)
        order=local.argsort()
        for _ in range(3):
            for i in order:
                if keep[i]!=(local[i]<0.):
                    keep[i]=not keep[i]
                    local+=corr[i] if keep[i] else -corr[i]
        take.ravel()[ix]=keep
        q1[~take]=q[~take]
    return q1,count,int(take.sum())
def refine(r,n):
    t0=time.monotonic();name='joint_'+str(r);dst='refined_'+str(r)
    e,q,w=read(name)
    u=decode(e,q);value=replay(u,w)
    data=dict(input=name,start=value,history=[])
    for j in range(n):
        scale=[1.6,1.15,1.,.85,1.35,.65][j%6]
        trial,count,m=sweep(e,q,u,w,scale)
        v=decode(e,trial)
        try:g,val,_=covariance(v,u,w,w.shape[2],4)
        except np.linalg.LinAlgError:val=float('inf')
        ok=val<value
        if ok:u,w,q,value=v,g,trial,val
        else:w,value,_=covariance(u,u,w,w.shape[2],6)
        rec=dict(step=j,scale=scale,candidates=count,kept=m,accepted=ok,mHa=value,
            seconds=round(time.monotonic()-t0,2),peak=peak())
        data['history'].append(rec)
        print(r,rec,flush=True)
        write(dst,e,q,w)
        Path(dst+'.json').write_text(json.dumps(data,indent=2))
    w,value,_=covariance(u,u,w,w.shape[2],75)
    exact=replay(decode(e,q),w)
    assert abs(exact-value)<1e-5
    write(dst,e,q,w)
    data.update(psd_mHa=exact,gram_mHa=value,sha256=sha(dst+'.npz'),peak=peak())
    Path(dst+'.json').write_text(json.dumps(data,indent=2))
    print(r,exact,peak(),flush=True)
if __name__=='__main__':
    for s in sys.argv[2:]:refine(int(s),int(sys.argv[1]))
