
def waterfill(h,rate,seed=17):
    # Minimum extra independent variance for a fixed number of low bits.
    # Reserve actual residues now. Later edits need new verification.
    count=int(round(rate*h.size*6))
    cost=h[...,None]*np.array([3.,12.,48.,192.,768.])
    selected=np.argsort(cost.ravel(),kind="stable")[:count]
    depth=np.bincount(selected//5,minlength=h.size).reshape(h.shape)
    stride=1<<depth
    residue=np.random.default_rng(seed).integers(0,stride)
    return stride,residue

def locked_candidate(engine,th,w,tag,**extra):
    q=words(th)
    u=decode(q,engine.edges)
    vals=snapshots(engine.raw,engine.tie,engine.edges,u,w,engine.log,tag,
                   hard=True,**extra)
    return q,w,vals

def lock(engine,start,rounds,inner,tag,keep=0.,dc=None):
    raw,tie,edges,log=engine.raw,engine.tie,engine.edges,engine.log
    u,w=start
    th=angles(u,edges)
    mask=np.zeros_like(th,dtype=bool)
    stride,residue=(np.ones_like(th,dtype=int),np.zeros_like(th,dtype=int)) if dc is None else dc
    def snap(a):
        return (np.rint((a/STEP-residue)/stride)*stride+residue)*STEP
    if keep>0.:
        h=stiffness(u,w,tie,edges)*stride**2
        k=round(mask.size*keep)
        mask.ravel()[np.argsort(-h.ravel(),kind="stable")[:k]]=True
        # Work in the same angular gauge as the parent if residues matter.
        th[mask]=snap(th)[mask]
        th,w,_=engine.solve(th,w,500,tag+"-open",locked=mask)
    initial=int(mask.sum())
    counts=np.unique(np.rint(np.geomspace(max(initial+1,mask.size*.003),mask.size,rounds)).astype(int))
    accepted0=engine.accepted
    for j,count in enumerate(counts):
        u=dm.reconstruct_u_vectors(th/np.pi,edges)
        h=stiffness(u,w,tie,edges)*stride**2
        h[mask]=-1.
        tolock=count-int(mask.sum())
        ix=np.argpartition(-h.ravel(),tolock-1)[:tolock]
        mask.ravel()[ix]=True
        th[mask]=snap(th)[mask]
        limit=inner if j+1<len(counts) else max(220,inner)
        th,w,it=engine.solve(th,w,limit,tag,locked=mask,check=j==0 and tag=="SHL40")
        if j==0 or (j+1)%10==0 or j+1==len(counts):
            merit,err=engine.full(engine.x)
            log("wave",phase=tag,wave=j+1,locked=count,free=mask.size-count,
                steps=engine.accepted-accepted0,merit=merit,fit_mHa=err)
    assert mask.all() and np.max(np.abs(th-snap(th)))<1.e-10
    q=words(th)
    assert np.all(q.astype(int)%stride==residue)
    return locked_candidate(engine,th,w,tag,rounds=len(counts),accepted=engine.accepted-accepted0,
                            keep=keep,dc_bits=int(np.log2(stride).sum()))

def pair_polish(engine,start,rounds=3,dc=None):
    """Rank-two projector updates for all coordinates on selected row packets.

    A row replacement adds a d' + d a' + (t't) d d' to E. Here d is the
    packed projector difference and a=Y't aggregates every incident group.
    Disjoint group pairs have no quadratic cross term in the change to E.
    Their squared norms still include 2 <Delta_i,Delta_j>. Compare finalists
    against a direct, full precision reconstruction of the raw tensor.
    """
    raw,tie,edges,log=engine.raw,engine.tie,engine.edges,engine.log
    q,w,s=start
    q=q.copy()
    u=decode(q,edges)
    y=tensor(u,w,tie)
    residual=y.T@y-raw.M
    val=float(np.vdot(residual,residual))
    counts=dict(single=0,pairs=0,both_uphill=0,tested=0)
    rng=np.random.default_rng(7630)
    support=np.zeros((len(u),len(w)),dtype=bool)
    coeff=np.zeros((len(u),len(w),w.shape[2]))
    for g,idx in enumerate(tie):
        support[idx,g]=True
        coeff[idx,g]=w[g]
    masses=(coeff*coeff).sum((1,2))
    stride=np.ones_like(q,dtype=int) if dc is None else dc[0]
    no_gain=0
    for loop in range(rounds):
        old=val
        ids=rng.permutation(len(u))
        # Allocate more packets near the threshold. Screen the full 75
        # coordinates in each signed direction and retain six per row.
        packets=16 if val<.023**2 else 4
        for rows in np.array_split(ids[:packets*12],packets):
            nrow=len(rows)
            qs=np.repeat(q[rows],150,axis=0).astype(int)
            turns=np.tile(np.repeat([-1,1],75),nrow)
            cols=np.arange(len(qs))%75
            rid=np.repeat(rows,150)
            qs[np.arange(len(qs)),cols]+=turns*stride[rid,cols]
            qs=(qs%128).astype("u1")
            d=proj(decode(qs,edges))-proj(u[rid])
            # Use d' E d from its exact bilinear form. The other products
            # concern only a small number of rows.
            a=coeff[rows].reshape(nrow,-1)@y
            ar=a@residual
            d2=(d*d).sum(1)
            ad=np.einsum("ijk,ik->ij",d.reshape(nrow,150,D),a).ravel()
            cross=np.einsum("ijk,ik->ij",d.reshape(nrow,150,D),ar).ravel()
            # Preselect with the dominant exact linear and quadratic terms.
            norm_a=np.repeat((a*a).sum(1),150)
            t2=masses[rid]
            dn=2*norm_a*d2+2*ad**2+4*t2*ad*d2+t2**2*d2**2
            score=4*cross+dn
            sel=(np.arange(nrow)[:,None]*150+np.argsort(score.reshape(nrow,150),axis=1)[:,:6]).ravel()
            d,qs,rid=d[sel],qs[sel],rid[sel]
            t2=t2[sel]
            gain=score[sel]+2*t2*np.sum((d@residual)*d,axis=1)
            a=np.repeat(a,6,axis=0)
            b=a+.5*t2[:,None]*d
            bd=b@d.T
            costs=gain[:,None]+gain+4*((b@b.T)*(d@d.T)+bd*bd.T)
            common=(support[rid].astype(int)@support[rid].astype(int).T)>0
            costs[common]=np.inf
            i,j=np.unravel_index(costs.argmin(),costs.shape)
            chosen=[i,j] if costs[i,j]<gain.min() else [int(gain.argmin())]
            counts["tested"]+=150*nrow
            if min(costs[i,j],gain.min())>=-1.e-15:
                continue
            new_u=u.copy()
            new_u[rid[chosen]]=decode(qs[chosen],edges)
            new_y=tensor(new_u,w,tie)
            e=new_y.T@new_y-raw.M
            new_val=float(np.vdot(e,e))
            if new_val<val:
                val,y,u,residual=new_val,new_y,new_u,e
                q[rid[chosen]]=qs[chosen]
                counts["pairs" if len(chosen)==2 else "single"]+=1
                counts["both_uphill"]+=int(len(chosen)==2 and gain[chosen].min()>0)
        no_gain=no_gain+1 if 1000*(math.sqrt(old)-math.sqrt(val))<.002 else 0
        if no_gain>=2:
            break
    if dc is not None:
        assert np.all(q.astype(int)%dc[0]==dc[1])
    # A priced refit is retained only on a strict raw-error improvement.
    th=q.astype(float)*STEP
    _,wp,_=engine.solve(th,w,220,"pair-refit",locked=np.ones_like(q,dtype=bool))
    yp=tensor(u,wp,tie)
    if np.linalg.norm(yp.T@yp-raw.M)**2<val:
        w=wp
    return locked_candidate(engine,th,w,"pairs",**counts)

