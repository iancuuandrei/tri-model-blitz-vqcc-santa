# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V1-APEX contributors
# Modified 2026 by V2-APEX contributors.
"""Tree tournament, hard locking, relocks and integer-table finishing."""
import gc
from apex import (np, t, math, N, D, STEP, AIM, dm, Engine, digest, gpu,
                  angles, words, decode, snapshots, tensor, proj, pack, unpack,
                  unit, la, linear_sum_assignment, stiffness,
                  splitmass, pooled_tree, summary, HERE, price, carrier)
from scipy.optimize import minimize
from tables import Checks, hierarchy


class PricedPolish(Engine):
    """Refresh per-row angular prices on the selected tree.

    The marginal price is p'(h) for the same concave law used by the
    pooled tree. Freeze the carrier norms and the tangent for 250 steps,
    then remeasure them. All weight subproblems retain the original
    smooth sign penalty and the ordinary flatness term.
    """
    def __init__(self,*args):
        super().__init__(*args)
        self.orbital_cost=t.zeros_like(self.u0)

    def full(self,x):
        f,e=super().full(x)
        if not self.mode:
            u=self.physical_u(x)
            f+=float((self.orbital_cost*u.square()).sum())
        return f,e

    def fg(self):
        info,g,d=super().fg()
        if not self.mode:
            u,_=self.split(self.trial)
            a,_=self.split(g)
            cost=self.orbital_cost*u
            row=(cost*u).sum(1,keepdim=True)
            a.add_(2*(cost-u*row))
            info[0].add_(row.sum())
        return info,g,d

    def polish(self,u,w,cycles=8,eta=3.0e-5,gamma=4.e-7):
        branches=splitmass(self.edges)
        total=0
        for cycle in range(cycles+1):
            a=carrier(u,w,self.tie)
            strength=4.*np.einsum("ij,ij->i",a,a)[:,None]
            h=strength*(u*u@branches.T)
            response=price(h).sum()
            y=tensor(u,w,self.tie)
            error=1000*np.linalg.norm(y.T@y-self.raw.M)
            self.log("tree_price",cycle=cycle,steps=total,price=response,e_c_mHa=error,
                     eta=eta,gamma=gamma,proxy=.25e-6*error**2+eta*response)
            if cycle==cycles:
                break
            power=(h/2.6e-8)**.385
            marginal=(1.+.615*power)/(1.+power)**2
            costs=eta*strength*(marginal@branches)
            costs-=costs.min(1,keepdims=True)
            self.orbital_cost.copy_(gpu(costs))
            u,w,it=self.solve(u,w,250,"tree_polish",gamma=gamma,check=cycle==0)
            total+=it
        self.orbital_cost.zero_()
        return u,w,total


class Guided(PricedPolish):
    """Weak periodic guidance just ahead of the hard locks.

    At each wave freeze the sensitivity estimate h = ||a||^2 * amp^2.
    Near a word the local quadratic loss is h * delta_theta^2. A small
    fraction of that curvature favors the next attainable grid without
    changing the copy regularizer. The final all-weight solve has no guide.
    """
    def __init__(self,*args):
        super().__init__(*args)
        self.guide=t.zeros((self.n,N-1),device="cuda",dtype=t.float64)

    def set_guide(self,h,mask,threshold):
        rate=np.clip(.0035*(mask.mean()/.02)**.72,.0004,.055)
        ratio=h/(h+max(1.e-20,threshold))
        self.guide.copy_(gpu(rate*h*(ratio**3)*(~mask)))

    def full(self,x):
        f,e=super().full(x)
        if self.mode:
            a,_=self.split(x)
            f+=float((self.guide*(64*a).sin().square()).sum())/4096.
        return f,e

    def fg(self):
        info,g,d=super().fg()
        if self.mode:
            a,_=self.split(self.trial)
            ga,_=self.split(g)
            info[0].add_((self.guide*(64*a).sin().square()).sum()/4096.)
            ga.add_(self.guide*(128*a).sin()*self.free/64.)
        return info,g,d


def locked_candidate(engine,th,w,tag,**extra):
    q=words(th)
    rec=engine.checks.trial(engine,tag,q,w)
    v=rec["official"]
    vals=dict(e1_mHa=v["error_1"]*1000,e2_mHa=v["error_2"]*1000,
              E_gap=v["E_gap"],Lambda=v["Lambda"],lambda_eff=v["lambda_eff"])
    engine.log(tag,stage=True,**vals,**extra)
    return q,w,vals

def lock(engine,start,rounds,inner,tag,keep=0.,dc=None,initial_words=None):
    """Stiffness-first locks with a bounded confidence adjustment.

    Do not change the angular gauge when relocking a prior grid.
    At a zero-amplitude branch many word tuples give the same projector.
    """
    tie,edges,log=engine.tie,engine.edges,engine.log
    u,w=start
    th=angles(u,edges) if initial_words is None else initial_words.astype(float)*STEP
    mask=np.zeros_like(th,dtype=bool)
    stride,residue=(np.ones_like(th,dtype=int),np.zeros_like(th,dtype=int)) if dc is None else dc
    def snap(a):
        return (np.rint((a/STEP-residue)/stride)*stride+residue)*STEP
    if keep>0.:
        h=stiffness(u,w,tie,edges)*stride**2
        k=round(mask.size*keep)
        mask.ravel()[np.argsort(-h.ravel(),kind="stable")[:k]]=True
        protected=np.flatnonzero(mask)
        # Work in the same angular gauge as the parent if residues matter.
        th[mask]=snap(th)[mask]
        th,w,_=engine.solve(th,w,getattr(engine,"opening",500),tag+"-open",locked=mask)
    initial=int(mask.sum())
    if rounds==320 and not keep:
        # The first ~12% of the entries dominated measured V1 losses.
        # Shrink the first jump and use 246 waves for this region.
        counts=np.r_[np.geomspace(.001,.12,246),np.geomspace(.12,1.,75)[1:]]*mask.size
    elif rounds==400 and not keep:
        counts=np.r_[np.geomspace(.001,.12,300),np.geomspace(.12,1.,101)[1:]]*mask.size
    elif keep:
        counts=np.geomspace(initial,mask.size,rounds+1)[1:]
    else:
        counts=np.geomspace(.003*mask.size,mask.size,rounds)
    counts=np.rint(counts).astype(int)
    assert len(set(counts))==rounds and counts[-1]==mask.size
    accepted0=engine.accepted
    for j,count in enumerate(counts):
        u=dm.reconstruct_u_vectors(th/np.pi,edges)
        h=stiffness(u,w,tie,edges)*stride**2
        # Defer uncertain half-grid choices long enough for compensators
        # to move. Rank ties near a split in favor of a low-cost snap.
        dist=np.abs((th-snap(th))/(stride*STEP))
        actual_h=h
        h=h*(1.03-2.*np.minimum(.5,dist))**getattr(engine,"confidence",.64)
        h[mask]=-1.
        tolock=count-int(mask.sum())
        ix=np.argpartition(-h.ravel(),tolock-1)[:tolock]
        mask.ravel()[ix]=True
        if isinstance(engine,Guided):
            engine.set_guide(actual_h,mask,h.ravel()[ix].min())
        th[mask]=snap(th)[mask]
        limit=inner
        if rounds==320:
            if j<12:
                limit=inner+40
            elif j>=246:
                limit=max(60,int(inner*.56))
        if rounds==400 and j>=300:
            limit=max(60,int(.66*inner))
        if j+1==len(counts):
            limit=max(350,inner)
        th,w,it=engine.solve(th,w,limit,tag,locked=mask,check=j==0 and tag in ("probe_pooled","probe_guided"))
        if j==0 or (j+1)%10==0 or j+1==len(counts):
            merit,err=engine.full(engine.x)
            log("wave",phase=tag,wave=j+1,locked=count,free=mask.size-count,
                steps=engine.accepted-accepted0,merit=merit,fit_mHa=err)
    assert mask.all() and np.max(np.abs(th-snap(th)))<1.e-10
    q=words(th)
    assert np.all(q.astype(int)%stride==residue)
    if initial_words is not None:
        assert np.array_equal(q.ravel()[protected],initial_words.ravel()[protected])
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
    raw,tie,edges=engine.raw,engine.tie,engine.edges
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

def absorb_one(raw,y,w,o,rows,cut=.01945):
    """Normal correction of the exact one-body residual on a fixed branch.
    Eigenvalue variation is pulled back through the ideal eigenprojectors.
    Trial costs recompute the eigensystem and the assignment.
    """
    gg=y@y.T
    z=o.ravel().copy()
    for _ in range(5):
        h=raw.base-unpack(z@y)
        err,ev,v,vals,order=matched(h,rows)
        e=np.linalg.norm(err)
        if e<=cut:
            break
        p=proj(rows)
        j=y-(y@proj(v.T[order]).T)@p
        normal=j@j.T
        rhs=j@pack(err)
        basegap=raw.g0+abs(ev).sum()-ev.sum()+.5*(z@z)
        best=(e,z)
        for mu in (5.,1.,.25,.04,.01):
            step=la.solve(normal+mu*gg+1.e-6*np.eye(len(z)),rhs,assume_a="pos")
            trial=z-step
            er,eig,_,_,_=matched(raw.base-unpack(trial@y),rows)
            gap=raw.g0+abs(eig).sum()-eig.sum()+.5*(trial@trial)
            if np.linalg.norm(er)<best[0] and gap-basegap<.004:
                best=(np.linalg.norm(er),trial)
            if best[0]<cut:
                break
        if best[0]>=e-1.e-9:
            break
        z=best[1]
    return z.reshape(o.shape)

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


def quality(rec):
    a=rec["official"]
    return (not rec["shape_target"],not rec["target"],not rec["passes_chemistry"],
            max(a["error_1"],a["error_2"]),a["error_2"],a["lambda_eff"])


def finish(engine,best):
    """Fit the dual offset, one-body assignment and copy-space gauge."""
    raw,tie,edges,log=engine.raw,engine.tie,engine.edges,engine.log
    q,w,_=best
    u=decode(q,edges)
    y=tensor(u,w,tie)
    o0,d=raw.offsets(y,w,steps=4000)
    _,h0=summary(raw,y,w,o0)
    first=decode(words(angles(np.linalg.eigh(h0)[1].T,edges)),edges)
    snapshots(raw,tie,edges,u,w,log,"dual_saddle",hard=True,one=first,o=o0)
    records=[]
    for j,kappa in enumerate((.035,.10,.18,.24)):
        o=soften(raw,y,o0,kappa)
        wh,oh=gap_retract(raw,y,w,o)
        yh=tensor(u,wh,tie)
        h=raw.base-unpack(oh.ravel()@yh)
        q1=one_grid(h,edges,share=.082 if j<2 else .06)
        q1,rows,err=polish_one(h,q1,edges)
        if err>.01945:
            oh=absorb_one(raw,yh,wh,oh,rows)
        os=active_offsets(raw,yh,wh,oh,rows)
        wf,of=gap_retract(raw,yh,wh,os)
        wf,of=rotate(wf,of,iters=160)
        yf=tensor(u,wf,tie)
        h=raw.base-unpack(of.ravel()@yf)
        q1,rows,err=polish_one(h,q1,edges,rounds=4)
        rec=engine.checks.trial(engine,f"finish_{j+1}",q,wf,q1,of)
        records.append(rec)
        a=rec["official"]
        log("active_set",kappa=kappa,e1_mHa=a["error_1"]*1000,e2_mHa=a["error_2"]*1000,
            E_gap=a["E_gap"],Lambda=a["Lambda"],lambda_eff=a["lambda_eff"])
        if rec["shape_target"] or (err<.01960 and a["error_2"]>.02025):
            break
    return engine.checks.promote(min(records,key=quality))


def tournament(raw,native,log,tie,root,u,w,ec):
    """All three trials use the same in-memory fit and the same budget."""
    log("aux_sources",sha256={p:digest(HERE/p) for p in ("tables.py","readback.py")})
    r,_,c=w.shape
    trials=[]
    with Checks(log) as checks:
        trees=[pooled_tree(u,w,tie,root,log),*hierarchy(u,w,tie)]
        for label,edges in zip(("pooled","huffman","cluster"),trees):
            assert np.max(abs(dm.reconstruct_u_vectors(angles(u,edges)/np.pi,edges)-u))<1.e-10
            eng=Engine(raw,tie,edges,c,native,log)
            eng.checks=checks
            candidate=lock(eng,(u,w),40,36,"probe_"+label)
            value=candidate[2]["e2_mHa"]
            trials.append((value,label,edges,candidate))
            log("probe",name=label,hard_e2_mHa=value,max_anchor_drift_mHa=eng.drift,
                fp64_trials=eng.direct_trials,depth=splitmass(edges).sum(0).max())
            del eng
            gc.collect()
            t.cuda.empty_cache()
        _,label,edges,probe=min(trials,key=lambda item:item[0])
        np.save(log.path/"tree_edges.npy",edges)
        log("selection",stage=True,winner=label,hard_e2_mHa={k:v for v,k,_,_ in trials})
        # Test the extra guidance on the same winning tree and common
        # unpolished basin. The 320-wave solve uses the measured winner.
        test=Guided(raw,tie,edges,c,native,log)
        test.checks=checks
        alt=lock(test,(u,w),40,36,"probe_guided")
        guided=alt[2]["e2_mHa"]<probe[2]["e2_mHa"]
        log("guidance",stage=True,plain_mHa=probe[2]["e2_mHa"],
            guided_mHa=alt[2]["e2_mHa"],enabled=guided,max_anchor_drift_mHa=test.drift)
        del test
        gc.collect()
        t.cuda.empty_cache()
        eng=(Guided if guided else PricedPolish)(raw,tie,edges,c,native,log)
        eng.checks=checks
        gamma=max(4.e-7,min(ec["gamma"],2.4096e-6))
        if r==11:
            u,w,k=eng.solve(u,w,2000,"tree_polish",gamma=gamma)
        else:
            u,w,k=eng.polish(u,w,gamma=gamma)
        y=tensor(u,w,tie)
        log("polish",stage=True,tree=label,gamma=gamma,steps=k,
            e_c_mHa=1000*np.linalg.norm(y.T@y-raw.M))
        # Late confidence deferral made the wide R11 sweep more costly.
        # Taper the discount as locks reach the uncertain soft tail.
        eng.confidence=.64 if r==11 else .26
        deep=lock(eng,(u,w),320,{11:125,10:133,9:140,14:135}[r],"SHL320")
        def err(candidate):
            return candidate[2]["e2_mHa"]
        best=min((probe,alt,deep),key=err)
        scores={"SHL320":err(deep)}
        for j,(keep,waves) in enumerate(((.50,36),(.65,28)),start=2):
            tag=f"relock{j}"
            tail=lock(eng,(decode(best[0],edges),best[1]),waves,58,tag,
                      keep=keep,initial_words=best[0])
            scores[tag]=err(tail)
            best=min((best,tail),key=err)
        pairs=pair_polish(eng,best)
        best=min((best,pairs),key=err)
        if r in (9,10) and 19.70<err(best)<20.10:
            log("projection_source",sha256=digest(HERE/"compensate.py"))
            from compensate import accelerate
            best=accelerate(eng,best)
        log("quantized",stage=True,continuous=ec["e_c_mHa"],**scores,
            pairs=err(pairs),best=err(best),max_anchor_drift_mHa=eng.drift,
            accepted=eng.accepted,evaluations=eng.calls,backtracks=eng.backtracks,
            anchors=eng.anchors,fp64_trials=eng.direct_trials)
        result=finish(eng,best)
        result["tree"]=label
        return result
