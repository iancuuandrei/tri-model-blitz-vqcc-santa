
def matched(h,rows):
    ev,v=np.linalg.eigh(h)
    i,j=linear_sum_assignment(-np.abs(rows@v))
    vals=np.empty_like(ev)
    vals[i]=ev[j]
    err=(rows.T*vals)@rows-h
    return err,ev,v,vals,j

def one_grid(h,edges,share=.082,inner=50):
    """Lock one-body eigenvectors in a scaled FP64 angular chart."""
    ev,v=np.linalg.eigh(h)
    th=angles(v.T,edges)
    mask=np.zeros_like(th,dtype=bool)
    occ=np.zeros(N,dtype=int)
    lev=[]
    for a,b in edges:
        lev.append(int(occ[a]))
        occ[b]=occ[a]=occ[a]+1
    levels=[(k,edges[k,0],edges[k,1]) for k in
            (np.flatnonzero(np.asarray(lev)==d) for d in range(max(lev)+1))]
    def forward(x):
        c,s=np.cos(x),np.sin(x)
        u=np.zeros((N,N))
        u[:,0]=1.
        amp=np.empty_like(th)
        for k,a,b in levels:
            z=u[:,a]
            amp[:,k]=z
            u[:,a],u[:,b]=z*c[:,k],z*s[:,k]
        return u,amp,c,s
    def objective(z):
        x=th+scale*z.reshape(th.shape)
        u,amp,c,s=forward(x)
        i,j=linear_sum_assignment(-np.abs(u@v))
        vals=np.empty_like(ev)
        vals[i]=ev[j]
        err=(u.T*vals)@u-h
        grad=2.*vals[:,None]*(u@err)
        g=np.empty_like(th)
        for k,a,b in reversed(levels):
            l,r=grad[:,a],grad[:,b]
            g[:,k]=amp[:,k]*(c[:,k]*r-s[:,k]*l)
            grad[:,a]=c[:,k]*l+s[:,k]*r
        return .5*np.vdot(err,err),(g*scale).ravel()
    while not mask.all():
        u,amp,_,_=forward(th)
        _,_,_,vals,_=matched(h,u)
        stiff=np.abs(vals[:,None]*amp)
        count=min((~mask).sum(),max(14,int((~mask).sum()*share)))
        stiff[mask]=-1.
        ids=np.argpartition(-stiff.ravel(),count-1)[:count]
        mask.ravel()[ids]=True
        th[mask]=np.rint(th[mask]/STEP)*STEP
        if not mask.all():
            scale=np.where(mask,0.,1./np.maximum(1.e-4,stiff))
            result=minimize(objective,np.zeros(th.size),jac=True,method="L-BFGS-B",
                            options=dict(maxiter=inner,ftol=1.e-14,gtol=1.e-8,maxcor=13))
            th+=scale*result.x.reshape(th.shape)
    return words(th)

def polish_one(h,q,edges,rounds=10):
    """Monotonic one-body coordinate and within-row pair search."""
    gen=np.random.default_rng(411)
    q=q.copy()
    rows=decode(q,edges)
    err,ev,v,vals,order=matched(h,rows)
    cost=np.vdot(err,err)
    below=splitmass(edges)
    turn=np.repeat(np.array([-1,1,-2,2]),75)
    col=np.arange(300)%75
    cs=np.cos(turn[:,None]*STEP)-1.
    sn=np.sin(turn[:,None]*STEP)
    for _ in range(rounds):
        old=cost
        for j in gen.permutation(N):
            # The derivative at a split is propagated to every descendant.
            r=np.zeros(N)
            r[0]=1.
            jac=np.zeros((75,N))
            cc=np.cos(q[j].astype(float)*STEP)
            ss=np.sin(q[j].astype(float)*STEP)
            for k,(a,b) in enumerate(edges):
                jac[:k,b]=ss[k]*jac[:k,a]
                jac[:k,a]*=cc[k]
                jac[k,a],jac[k,b]=-ss[k]*r[a],cc[k]*r[a]
                r[a],r[b]=cc[k]*r[a],ss[k]*r[a]
            d=cs*below[col]*r+sn*jac[col]
            one=vals[j]*(err-vals[j]*np.outer(r,r))
            prod=d@one
            delta=2*(2*(prod@r)+(prod*d).sum(1))
            two=delta[:,None]+delta+4*(prod@d.T)
            two[col[:,None]==col]=np.inf
            pair=np.unravel_index(two.argmin(),two.shape)
            moves=[pair,(int(delta.argmin()),)] if two[pair]<delta.min() else [(int(delta.argmin()),)]
            for move in moves:
                trial=q[j].astype(int)
                for idx in move:
                    trial[col[idx]]+=turn[idx]
                trial=(trial%128).astype("u1")
                updated=rows.copy()
                updated[j]=decode(trial[None],edges)[0]
                er,_,_,val,_=matched(h,updated)
                f=float(np.vdot(er,er))
                if f<cost-1.e-12:
                    rows,err,vals,cost=updated,er,val,f
                    q[j]=trial
                    break
        if old-cost<1.e-11:
            break
    return q,rows,math.sqrt(cost)

def soften(raw,y,o,kappa):
    def fg(z):
        h=raw.base-unpack(z@y)
        val,v=np.linalg.eigh(h)
        mag=np.hypot(val,1.e-4)
        g=(v*(val/mag-1+2*kappa*val))@v.T
        f=mag.sum()-val.sum()+.5*z@z+kappa*(val@val)
        return f,z-y@pack(g)
    res=minimize(fg,o.ravel(),jac=True,method="L-BFGS-B",
                 options=dict(maxiter=1500,ftol=1.e-15,gtol=1.e-8,maxcor=30))
    return res.x.reshape(o.shape)

def gap_retract(raw,y,w,o):
    """Scale the offset-parallel part of each group. H and one-body
    matching remain invariant. Re-evaluate the exact physical errors after."""
    val=np.linalg.eigvalsh(raw.base-unpack(o.ravel()@y))
    rest=raw.g0+abs(val).sum()-val.sum()
    if rest>=AIM:
        return w,o
    ratio=math.sqrt(.5*np.vdot(o,o)/(AIM-rest))
    e=unit(o)
    dw=(w@e[:,:,None])*e[:,None,:]
    return w+(ratio-1)*dw,o/ratio

def rotate(w,o,iters=100):
    """Cayley retraction in copy space preserves the entire (W,o) Gram."""
    c=w.shape[-1]
    eye=np.eye(c)
    x=np.concatenate([w,-(w.sum(1)+o)[:,None,:]],axis=1)
    def val(a):
        return .5*np.sum(abs(a).sum(1)**2,axis=1)
    f=val(x)
    speed=np.full(len(w),.0005)
    rotation=np.broadcast_to(eye,(len(w),c,c)).copy()
    for k in range(iters):
        a=np.hypot(x,1.e-5 if k<iters//2 else 1.e-7)
        g=x/a*a.sum(1,keepdims=True)
        s=x.transpose(0,2,1)@g
        tangent=.5*(s-s.transpose(0,2,1))*speed[:,None,None]
        step=np.linalg.solve(eye+tangent,eye-tangent)
        trial=x@step
        got=val(trial)
        use=got<f-1.e-13
        x[use]=trial[use]
        rotation[use]=rotation[use]@step[use]
        f[use]=got[use]
        speed=np.clip(np.where(use,1.35*speed,.5*speed),1e-14,.03)
        if speed.max()<1.e-13:
            break
    assert np.max(abs(rotation.transpose(0,2,1)@rotation-eye))<2.e-11
    return w@rotation,(o[:,None,:]@rotation)[:,0]

def active_offsets(raw,y,w,o,rows,cut=.01950):
    """Fixed-grid active-set correction. Recompute the Hungarian branch
    and spectrum for every true trial. Each gradient is in packed FP64."""
    z=o.ravel()
    l1=np.abs(w).sum(1).ravel()
    s=w.sum(1).ravel()
    def state(z):
        h=raw.base-unpack(z@y)
        err,ev,v,vals,perm=matched(h,rows)
        e=np.linalg.norm(err)
        g=raw.g0+abs(ev).sum()-ev.sum()+.5*(z@z)
        lam=abs(ev).sum()+.25*np.sum((l1+abs(z+s))**2)
        root=math.sqrt(max(1.e-20,g*(2*lam-g)))
        de=np.empty_like(ev)
        de[perm]=np.einsum("ij,ij->i",rows@err,rows)
        ge=y@pack(err-(v*de)@v.T)/max(e,1.e-15)
        gg=z-y@pack((v*(np.sign(ev)-1.))@v.T)
        gl=.5*(l1+abs(z+s))*np.sign(z+s)-y@pack((v*np.sign(ev))@v.T)
        gr=((lam-g)*gg+g*gl)/root
        return e,g,root,ge,gg,gr
    def merit(d):
        return 2.e5*max(0.,d[0]-cut)**2+300.*abs(d[1]-AIM)+d[2]
    d=state(z)
    for k in range(80):
        e,g,root,ge,gg,gr=d
        mat=[gg]
        viol=[AIM-g]
        if e>=cut-2.e-5:
            mat.append(ge)
            viol.append(cut-2.e-5-e)
        m=np.stack(mat)
        inv=m.T@np.linalg.pinv(m@m.T,rcond=1.e-12)
        normal=inv@np.asarray(viol)
        tangent=gr-inv@(m@gr)
        step=normal-tangent*(.0001/max(1.e-7,np.linalg.norm(tangent)))
        if np.linalg.norm(step)<1.e-11:
            break
        for j in range(10):
            trial=z+step*2.**(-j)
            td=state(trial)
            if merit(td)<merit(d):
                z,d=trial,td
                break
        else:
            break
    return z.reshape(o.shape)

def readback(raw,path):
    params=ref.load_factorization(path)
    w=params["W"]
    with np.load(path,allow_pickle=False) as z:
        q=z["angle_words"]
        edges=z["tree_edges"]
        dtype={k:z[k].dtype.str for k in z.files}
    if not (dtype["W"]==dtype["H2_I"]==dtype["U"]=="<f8" and dtype["angle_words"]=="|u1"
            and dtype["tree_edges"]=="<i8"):
        raise ValueError(dtype)
    if not np.array_equal(params["Hsym_lower"],raw.fixed["Hsym_lower"]) or not np.array_equal(
            np.asarray(params["H1_I"]).reshape(()),np.asarray(raw.fixed["H1_I"]).reshape(())):
        raise ValueError("fixed shift mismatch")
    if np.max(abs(params["U"]-decode(q[N:],edges).reshape(params["U"].shape)))>1.e-13:
        raise ValueError("U does not match the stored angles")
    o=params["H2_I"]-w.sum(1)
    actual=dm.evaluate_dfthc_angle_words(q,w,o,raw.S,raw.beta,raw.raw,
                 brot=7,tree_edges=edges,energy_upper=ref.UPPER_ENERGY)
    passed=bool(actual["gap_in_domain"] and actual["Lambda"]>49. and actual["E_gap"]>FLOOR
                and actual["error_1"]<=.02 and actual["error_2"]<=.02 and np.isfinite(actual["lambda_eff"]))
    branch=bool(passed and actual["error_1"]<=.0199 and actual["error_2"]<=.0199
                and actual["E_gap"]>=3.91491 and actual["lambda_eff"]<=47.)
    return dict(official=actual,passes_chemistry=passed,branch_allowed=branch,
                target=bool(branch and actual["lambda_eff"]<=46.95),stretch=bool(branch and actual["lambda_eff"]<=46.92),
                R0_target=bool(branch and tuple(w.shape)==(11,127,37) and
                               max(actual["error_1"],actual["error_2"])<=.0196),
                archive_sha256=digest(path),input_sha256=raw.hashes,dtypes=dtype,
                shape=list(w.shape),words=list(q.shape),brot=7,
                checker="dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words",
                status="chemistry_pass" if passed else "chemistry_miss")

def finish(engine,best,path):
    raw,tie,edges,log=engine.raw,engine.tie,engine.edges,engine.log
    q,w,_=best
    u=decode(q,edges)
    y=tensor(u,w,tie)
    o0,_=raw.offsets(y,w,steps=4000)
    _,h0=summary(raw,y,w,o0)
    first=decode(words(angles(np.linalg.eigh(h0)[1].T,edges)),edges)
    snapshots(raw,tie,edges,u,w,log,"dual_saddle",hard=True,one=first,o=o0)
    top=None
    for kappa in (.035,.10,.18):
        o=soften(raw,y,o0,kappa)
        wh,oh=gap_retract(raw,y,w,o)
        yh=tensor(u,wh,tie)
        h=raw.base-unpack(oh.ravel()@yh)
        q1=one_grid(h,edges)
        q1,rows,err=polish_one(h,q1,edges)
        os=active_offsets(raw,yh,wh,oh,rows)
        wf,of=gap_retract(raw,yh,wh,os)
        wf,of=rotate(wf,of)
        yf=tensor(u,wf,tie)
        h=raw.base-unpack(of.ravel()@yf)
        q1,rows,err=polish_one(h,q1,edges,rounds=4)
        s,_=summary(raw,yf,wf,of,rows)
        s["e2_mHa"]=1000*np.linalg.norm(yf.T@yf-raw.M)
        log("active_set",kappa=kappa,**s)
        rank=(s["e1_mHa"]>19.90,s["e1_mHa"]>19.60,s["e2_mHa"]>19.90,
              s["e2_mHa"] if err<.0199 else s["e1_mHa"],s["lambda_eff"])
        if top is None or rank<top[0]:
            top=rank,q1,rows,wf,of
        if err<.01960:
            break
    _,one,rows,w,o=top
    local=snapshots(raw,tie,edges,u,w,log,"finish",hard=True,one=rows,o=o)
    tmp=path/"candidate.npz"
    full=np.concatenate([one,q[tie.ravel()]],axis=0).astype("u1")
    np.savez(tmp,tree_edges=edges.astype("<i8"),angle_words=full,
             U=u[tie].astype("<f8"),W=w.astype("<f8"),H2_I=(o+w.sum(1)).astype("<f8"),
             H1_I=np.asarray(raw.fixed["H1_I"],"<f8"),Hsym_lower=np.asarray(raw.fixed["Hsym_lower"],"<f8"))
    receipt=readback(raw,tmp)
    actual=receipt["official"]
    differences=[abs(1000*actual["error_1"]-local["e1_mHa"]),
                 abs(1000*actual["error_2"]-local["e2_mHa"])]
    differences.extend(abs(actual[k]-local[k]) for k in ("Lambda","E_gap","lambda_eff"))
    if max(differences)>2.e-7:
        raise ValueError(f"official mismatch {differences}")
    receipt["independent_absolute_differences_mHa_Ha"]=differences
    if receipt["passes_chemistry"]:
        tmp=tmp.rename(path/"submission.npz")
    receipt["archive"]=tmp.name
    savejson(path/"dfthc_math.json",receipt)
    log("official",stage=True,folder=path.name,metrics=actual,sha256=receipt["archive_sha256"],
        passes=receipt["passes_chemistry"],branch=receipt["branch_allowed"])
    return receipt

