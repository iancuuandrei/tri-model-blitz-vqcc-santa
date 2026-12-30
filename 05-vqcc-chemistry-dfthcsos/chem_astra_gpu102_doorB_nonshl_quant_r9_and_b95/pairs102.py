# SPDX-License-Identifier: Apache-2.0
"""FP64 exhaustive within-row pair screen on a specified stiffness prefix at fixed W."""
from screen102 import *
def directions(q,e):
    # For split k the displacement of its descendants is linear in the incoming
    # amplitude. Build the direction at unit input, even when its old input is zero.
    turn=np.array([-1,1,-2,2])
    th=q.astype(float)*STEP
    ct=np.cos(th);st=np.sin(th)
    dc=np.cos(th[None]+turn[:,None]*STEP)-ct
    ds=np.sin(th[None]+turn[:,None]*STEP)-st
    V=np.eye(76);dirs=np.empty((4,75,76))
    for k in range(74,-1,-1):
        a,b=e[k]
        dirs[:,k]=dc[:,k,None]*V[a]+ds[:,k,None]*V[b]
        V[a]=ct[k]*V[a]+st[k]*V[b]
    # Propagate each first perturbation to every possible second split.
    idx=np.arange(300)
    k=idx%75
    c=np.broadcast_to(ct,(300,75)).copy()
    s=np.broadcast_to(st,(300,75)).copy()
    c[idx,k]+=dc.ravel()
    s[idx,k]+=ds.ravel()
    x=np.zeros((300,76));x[:,0]=1.
    amp=np.empty_like(c)
    for k,(a,b) in enumerate(e):
        amp[:,k]=x[:,a]
        x[:,b]=s[:,k]*x[:,a]
        x[:,a]*=c[:,k]
    return x,dirs.reshape(300,76),np.tile(amp,(1,4))
def main(path,prefix):
    raw=Raw()
    z=np.load(path)
    q,w,e=(z['q'],z['w'],z['e']) if 'q' in z else (z['angle_words'][76:],z['W'],z['tree_edges'])
    u=decode(q,e)
    y=tensor(u,w,np.arange(len(q)).reshape(w.shape[:2]))
    E=y.T@y-raw.M
    val=np.linalg.eigvalsh(E)
    lo=float(val[0])-1.e-10
    a=(w@y.reshape(len(w),w.shape[2],-1)).reshape(len(q),-1)
    g=a@E
    stiff=(a*a).sum(1,keepdims=True)*(u*u@splitmass(e).T)
    order=(-stiff.ravel()).argsort().argsort().reshape(q.shape)
    s=np.sum(w*w,axis=2).ravel()
    p=pmat(u)
    pairs=[]
    screened=exact=trials=checked=0
    worst=0.;vmax=0.;min_bound=float("inf");tight_min=float("inf");stiffest_hit=None
    turns=np.array([-1,1,-2,2])
    k=np.arange(300)%75
    eligible=k[:,None]<k[None,:]
    cutoff=1e-16
    rng=np.random.default_rng(102)
    ncheck=0
    for i in range(len(q)):
        high=order[i,k]<prefix
        mask=eligible&(high[:,None]|high[None,:])
        if not mask.any():continue
        trials+=int(mask.sum())
        X,D,B=directions(q[i],e)
        # v = X[j1] + B[j1,j2] D[j2] exactly for j1 before j2, including nested splits.
        def project(vec):
            H=unpack(vec)
            first=np.einsum('ij,ij->i',(X-u[i])@H,X+u[i])
            HD=H@D.T
            z=np.einsum('ij,ji->i',D,HD)
            return first[:,None]+B*(2*(X@HD)+B*z)
        dot=(X@u[i])[:,None]+B*(D@u[i])
        zz=(2*(1-dot**2)).clip(0,2.)
        za=project(a[i]);root=project(g[i])
        bound=4*root+2*((a[i]@a[i])+s[i]*lo)*zz+2*za**2+4*s[i]*za*zz+s[i]**2*zz**2
        min_bound=min(min_bound,float(bound[mask].min()))
        if np.any(mask & ((order[i,k]<30000)[:,None]|(order[i,k]<30000)[None,:])):tight_min=min(tight_min,float(bound[mask & ((order[i,k]<30000)[:,None]|(order[i,k]<30000)[None,:])].min()))
        act=np.nonzero(mask&(bound<cutoff))
        exact+=len(act[0])
        screened+=int(mask.sum())-len(act[0])
        # Include random eliminated pairs as an independent direct reconstruction check.
        jj,ll=np.nonzero(mask)
        sample=rng.integers(len(jj),size=3)
        j=np.r_[act[0],jj[sample]]
        l=np.r_[act[1],ll[sample]]
        cand=np.broadcast_to(q[i],(len(j),75)).astype(int)
        idx=np.arange(len(j))
        cand[idx,j%75]+=turns[j//75]
        cand[idx,l%75]+=turns[l//75]
        v=decode((cand%128).astype('u1'),e)
        vmax=max(vmax,abs(v-(X[j]+B[j,l,None]*D[l])).max())
        assert vmax<1.e-12
        z=pmat(v)-p[i]
        t2=np.einsum('ij,ij->i',z,z)
        az=z@a[i]
        delta=4*(z@g[i])+2*s[i]*np.einsum('ij,ij->i',z@E,z)+2*(a[i]@a[i])*t2+2*az**2+4*s[i]*az*t2+s[i]**2*t2**2
        margin=delta-bound[j,l]
        worst=min(worst,float(margin.min()))
        checked+=3
        assert worst>-1e-13,worst
        for t in np.flatnonzero(delta[:-3]<-2e-18):
            hit=int(min(order[i,j[t]%75],order[i,l[t]%75]))+1
            stiffest_hit=hit if stiffest_hit is None else min(stiffest_hit,hit)
            pairs.append([i,int(j[t]%75),int(l[t]%75),int(turns[j[t]//75]),int(turns[l[t]//75]),float(-1e6*delta[t])])
        ncheck+=1
        if ncheck%150==0:print('pairs',ncheck,trials,screened,exact,len(pairs),vmax,worst,flush=True)
    total=16*sum(75*74//2-(75-int(a))*(74-int(a))//2 for a in (order<prefix).sum(1))
    assert trials==total==screened+exact
    return dict(source=path.relative_to(HERE).as_posix(),sha256=digest(path),stiffest=prefix,min_stiffness=np.min(stiff[order<prefix]),spectral_lower=lo,
        stiffest_improving_rank=stiffest_hit,min_bound_mHa2=min_bound*1e6,min_top30000_bound_mHa2=tight_min*1e6,trials=trials,rows_with_stiff_words=ncheck,eliminated=screened,evaluated=exact,improving=len(pairs),top=sorted(pairs,key=lambda z:-z[-1])[:15],
        extra_direct_samples=checked,max_chart_error=vmax,min_sample_slack=worst,threshold=cutoff,process=cpu_info())
if __name__=='__main__':
    checkenv()
    key=sys.argv[2] if len(sys.argv)>2 else ''
    f=HERE/'runs'/key/'table.npz' if key else HERE/'inputs/shl9.npz'
    z=main(f,int(sys.argv[1]))
    savejson(HERE/('pairs_'+sys.argv[1]+key+'.json'),z)
    print(z)


