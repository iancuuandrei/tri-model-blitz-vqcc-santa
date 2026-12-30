# SPDX-License-Identifier: Apache-2.0
"""FeMoCo 76o, Council 01, A. Execute only through ../guard.py."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

START = time.perf_counter()
ROOT = Path(__file__).resolve().parent
SOTA = ROOT.parents[2]
assert ROOT.name == "astra_quant" and Path.cwd() == ROOT
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""  # guard.py replaces -1 by empty
assert all(os.environ[k + "_NUM_THREADS"] == "1" for k in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"))
import psutil
assert len(psutil.Process().cpu_affinity()) == 1
import numpy as np
from scipy import linalg as sla
sys.path.insert(0, str(SOTA.parent / "data/official/verifiers"))
from dfthcsos.scoreinfra import dfthc_math as dm, costs_prepare as cp

SRC = {i: SOTA / f"chem_astra_v{v}apex_rtx5050_allgreen" for i,v in [(60,4),(78,6),(83,7)]}
F = Path(dm.__file__).resolve().parent.parent
N = 76
STEP = np.pi / 64
I, J = np.tril_indices(N)
D = len(I)
SC = np.sqrt(1.0 + (I != J))
norm = np.linalg.norm
QLEVELS = [0,.01,.1,.25,.5,.75,.9,.95,.99,.999,1]
SHA = {}

def hashed(p, expected=None):
    p = Path(p).resolve()
    name = p.relative_to(SOTA.parent).as_posix()
    if name not in SHA:
        with p.open('rb') as f:
            SHA[name] = hashlib.file_digest(f, "sha256").hexdigest()
    if expected is not None:
        assert SHA[name] == expected, name
    return p

def readjson(p):
    return json.loads(hashed(p).read_text(encoding="utf-8"))

def state(path):
    manifest = readjson(path / "state.json")
    return {k:np.load(hashed(path/(k+".npy"),h),allow_pickle=False) for k,h in manifest.items()}

def init():
    global M, REF
    for p in (dm.__file__,cp.__file__,ROOT/"check.py",ROOT.parent/"guard.py",ROOT.parent/"limit.py",
              ROOT.parent/"chair/build_cache.py", SRC[78]/"relock.py",SRC[78]/"flat.py",
              SRC[78]/"train.py",SRC[78]/"experiment.py",SRC[78]/"trees.py"):
        hashed(p)
    with np.load(hashed(ROOT.parent / "chair/femoco_ref_cache.npz"),allow_pickle=False) as t:
        M = t["M_shifted"]
        REF = {k:t[k] for k in ("S","h1_thc","Hsym_lower","H1_I","beta_1","energy_upper","electrons","ecore")}
        assert np.array_equal(t["tril_i"], I) and np.array_equal(t["tril_j"],J) and np.array_equal(t["w_pair"], SC)
        hashed(F/"FeMoCo76o113e.fcidump",str(t["fcidump_sha256"]))
    with np.load(hashed(F/"FeMoCo76o113e.fixed_shifts.npz"),allow_pickle=False) as t:
        assert all(np.array_equal(REF[k],t[k]) for k in ("Hsym_lower","H1_I"))
    assert np.array_equal(REF["S"],dm.symmetric_from_lower(REF["Hsym_lower"],N))
    assert abs(float(REF["H1_I"])-.5*np.trace(REF["S"])-float(REF["beta_1"]))<1e-14

def pct(x):
    return np.quantile(x,QLEVELS).tolist()

def unit(u):
    return u / norm(u,axis=-1,keepdims=True)

def angles(u,edges):
    v=u.copy()
    th=np.empty((len(v),N-1))
    for k in range(N-2,-1,-1):
        a,b=edges[k]
        th[:,k]=np.arctan2(v[:,b],v[:,a])
        v[:,a]=np.hypot(v[:,b],v[:,a])
    assert np.max(np.abs(decode(th,edges)-u)) < 2e-13
    return th

def decode(th,edges):
    return unit(dm.reconstruct_u_vectors(th / np.pi,edges))

def gram(u,w):
    v=u.reshape(*w.shape[:2],N)
    return (v@v.swapaxes(-1,-2))**2

def pack(u):
    return (u[:,I]*u[:,J]*SC).copy(order="C")

def factors(u,w):
    r,b,c=w.shape
    return (w.transpose(0,2,1)@pack(u).reshape(r,b,D)).reshape(r*c,D)

def residual(x):
    e=x.T@x
    e-=M
    return e

def error(x):
    return norm(residual(x))*1.e3

def adjoint(u,edges,vector):
    # Derivative v_k of u for each angle, contracted against vector.
    g=vector.copy()
    y=u.copy()
    th=angles(u,edges)
    mass=np.empty_like(th)
    dv=np.empty_like(th)
    for k in range(N-2,-1,-1):
        a,b=edges[k]
        ca,sa=np.cos(th[:,k]),np.sin(th[:,k])
        dv[:,k]=g[:,b]*y[:,a]-g[:,a]*y[:,b]
        g[:,a]=ca*g[:,a]+sa*g[:,b]
        y[:,a]=np.hypot(y[:,a],y[:,b])
        mass[:,k]=y[:,a]**2
    return mass,dv

def sensitivity(u,w,edges,x=None):
    r,b,c=w.shape
    if x is None:
        x=factors(u,w)
    a=(w@x.reshape(r,c,D)).reshape(r*b,D)
    v=u.reshape(r,b,N)
    au=((w@w.swapaxes(-1,-2))*(v@v.swapaxes(-1,-2)))@v
    mass,ad=adjoint(u,edges,2*au.reshape(-1,N))
    h0=4*np.einsum("ij,ij->i",a,a)[:,None]*mass
    return h0+2*ad**2,h0,mass,a

def wave(path):
    s=state(path)
    th=s["theta"]
    assert np.max(abs((th/STEP-np.rint(th/STEP))[s["locked"]])) < 2e-10
    return decode(th,s["edges"]),s["w"],s["locked"],s["edges"]

def public_table(path):
    with np.load(hashed(path),allow_pickle=False) as s:
        w=s["W"]
        words=s["angle_words"]
        assert words.min()>=0 and words.max()<128
        edges=s["tree_edges"]
        u=decode(words.astype(float)*STEP,edges)
        assert np.max(abs(u[N:].reshape(*w.shape[:2],N)-s["U"]))<2.e-13
        assert all(np.array_equal(s[k],REF[k]) for k in ("Hsym_lower","H1_I"))
        off=s["H2_I"]-w.sum(1)
        return u[N:],w,edges,u[:N],off


def masks(edges):
    """Descendant incidence for a fixed ordered binary tree."""
    B=np.eye(N,dtype=np.int8)
    lhs,rhs=np.empty((2,N-1,N),dtype=np.int8)
    for k in range(N-2,-1,-1):
        a,b=edges[k]
        lhs[k],rhs[k]=B[a],B[b]
        B[a]+=B[b]
        B[b]=0
    assert (B[0]==1).all()
    return lhs,rhs

def recode(edges,p):
    # Relabel leaves. Change child orientation on the path needed to
    # preserve the root wire. The time slot of every split is unchanged.
    r=p.copy()
    out=np.empty_like(edges)
    for k in range(N-2,-1,-1):
        a,b=edges[k]
        out[k]=min(r[a],r[b]),max(r[a],r[b])
        r[a]=out[k,0]
    assert r[0]==0
    assert np.array_equal(sum(masks(out))[:,p],sum(masks(edges)))
    return out

def charge(x,y,strength):
    m=np.maximum(x+y,0.)
    d=np.arctan2(np.sqrt(np.maximum(x,0.)),np.sqrt(np.maximum(y,0.)))/STEP
    return (m*((d-np.rint(d))*STEP)**2) @ strength

def align(u,a2,edges,nsteps,cap,seed=711):
    # Deterministic best exchange among candidate leaf pairs, for a common tree.
    rng=np.random.default_rng(seed)
    L,R=masks(edges)
    i,j=np.triu_indices(N,1)
    p=np.arange(N)
    m=np.ascontiguousarray((u*u).T)
    strength=4*a2
    # A swap only modifies the strict ancestor paths and the common split.
    d1=(L[:,i]-L[:,j]).T
    d2=(R[:,i]-R[:,j]).T
    n,k=np.nonzero((d1!=0)|(d2!=0))
    ind=np.r_[0,np.cumsum(np.bincount(n))]
    costs=[]
    for _ in range(nsteps):
        x,y=L@m[p],R@m[p]
        base=charge(x,y,strength)
        costs.append(float(base.sum()))
        candidates=np.arange(len(i)) if cap>=len(i) else np.sort(rng.choice(len(i),cap,replace=False))
        totals=[]
        batch=max(2,24000//len(u))
        for st in range(0,len(candidates),batch):
            sel=candidates[st:st+batch]
            pos=ind[sel]
            cum=np.r_[0,(ind[sel+1]-pos).cumsum()]
            idx=np.arange(cum[-1])+np.repeat(pos-cum[:-1],np.diff(cum))
            v,t=n[idx],k[idx]
            dm=m[p[j[v]]]-m[p[i[v]]]
            delta=charge(x[t]+d1[v,t,None]*dm,y[t]+d2[v,t,None]*dm,strength)-base[t]
            totals.extend(np.add.reduceat(delta,cum[:-1]))
        h=np.argmin(totals)
        if totals[h] >= -1.e-16: break
        s=candidates[h]
        p[i[s]],p[j[s]]=p[j[s]],p[i[s]]
    out=recode(edges,p)
    costs.append(float(charge(L@m[p],R@m[p],strength).sum()))
    assert np.max(np.diff(costs))<1.e-12
    return out,dict(leaf_map=p.tolist(),accepted=int(np.sum(np.diff(costs)<0)),
                    diag_before_mHa=1000*np.sqrt(costs[0]),diag_after_mHa=1000*np.sqrt(costs[-1]))


def tgram(u,x,a,ix,w,edges,free_weights=False):
    """Exact Gram for one whole row per rho, all 75 angles per row.
    D_i = dP/dtheta_i, A_i = sum_c w_ic X_rc, J_i = D_i A_i^T + A_i D_i^T.
    Columns for the optionally free copy coefficients use (P_i, X_rc).
    """
    r,b,c=w.shape
    assert np.array_equal(ix//b,np.arange(r))
    y=u[ix]
    theta=angles(y,edges)
    L,R=masks(edges)
    # Differentiate subtree factors exactly in the local angular chart.
    lm=(y*y)@L.T
    rm=(y*y)@R.T
    assert min(lm.min(),rm.min())>1e-32
    # Equivalent sign for each tangent using reconstructed theta.
    v=y[:,None,:]*(R[None,:,:]/np.tan(theta)[:,:,None]-L[None,:,:]*np.tan(theta)[:,:,None])
    assert np.max(abs(np.sum(v*v,axis=2)-lm-rm))<1e-10
    assert np.max(abs(np.sum(v*y[:,None,:],axis=2)))<1e-10
    v=v.reshape(-1,N)
    p=y.repeat(N-1,axis=0)
    d=np.ascontiguousarray((p[:,I]*v[:,J]+p[:,J]*v[:,I])*SC)
    A=a[ix]
    m=len(d)
    ids=np.arange(r).repeat(N-1)
    if free_weights:
        d=np.vstack((d,pack(y).repeat(c,axis=0)))
        A=np.vstack((A,x))
        ids=np.r_[ids,np.arange(len(x))+r]
    da=(d@A.T)[:,ids]
    h=2*((d@d.T)*(A@A.T)[np.ix_(ids,ids)]+da*da.T)
    if free_weights:
        h=h[:m,:m]-h[:m,m:]@sla.solve(h[m:,m:],h[m:,:m],assume_a='pos')
    return .5*(h+h.T)

def tangent_shl(h,th,stiff):
    """Reduced SHL and Schur-assisted search. Exact centered quadratic,
    optimizing every remaining free angle; same count schedule up to ties.
    """
    counts=np.unique(np.rint(len(th)*np.r_[np.geomspace(.001,.12,246),np.geomspace(.12,1.,75)[1:]]).astype(int))
    scales=np.sqrt(h.diagonal())
    # Scale before Cholesky for small subtree masses.
    g=(h/scales[None,:])/scales[:,None]
    penalty=lambda z: 1e3*np.sqrt(max(0.,z@(h@z)))
    direct=np.rint(th/STEP)*STEP-th
    def lock(strategy):
        inv=sla.solve(g,np.eye(len(th)),assume_a='pos')
        alive=np.ones(len(th),bool)
        z=np.zeros_like(th)
        for cnt in counts:
            n=int(cnt-np.count_nonzero(~alive))
            if n==0: continue
            delta=np.rint((th+z)/STEP)*STEP-(th+z)
            conf=np.maximum(.03,1.03-2*abs(delta/STEP))**.64
            price=stiff if strategy=="SHL" else scales**2/np.maximum(np.diag(inv),1e-15)
            ids=np.argsort(-np.where(alive,price*conf,-1.0),kind="stable")[:n]
            alive[ids]=False
            ref=inv[:,ids]
            piv=inv[np.ix_(ids,ids)]
            step=sla.solve(piv,delta[ids]*scales[ids],assume_a="pos")
            z+=ref@step/scales
            # The next decisions only need the remaining inverse.
            inv-=ref@sla.solve(piv,ref.T,assume_a="pos")
            inv[ids]=0.
            inv[:,ids]=0.
        assert not alive.any()
        assert np.max(abs((th+z)/STEP-np.rint((th+z)/STEP)))<1.e-7
        return np.rint((th+z)/STEP)*STEP-th
    shl=lock("SHL")
    obq=lock("OBQ")
    def polish(z):
        z=z.copy()
        gr=h@z
        it=0
        for it in range(5*len(z)):
            n=np.rint(-gr/h.diagonal()/STEP).clip(-2,2)*STEP
            dif=n*(2*gr+n*h.diagonal())
            j=np.argmin(dif)
            if dif[j]>=-1.e-20: break
            z[j]+=n[j]
            gr+=n[j]*h[:,j]
        return z,it
    best,loops=polish(min((direct,shl,obq),key=penalty))
    return dict(nearest=penalty(direct),SHL=penalty(shl),OBQ=penalty(obq),
                best_coordinate=penalty(best),coord_steps=loops),best,shl


def partial_replay(u,w,x,a,ix,edges,theta,z,e):
    y=decode(theta+z.reshape(len(ix),-1),edges)
    d=pack(y)-pack(u[ix])
    b=a[ix]+.5*(w.reshape(len(u),-1)[ix]**2).sum(1)[:,None]*d
    cross=4*np.sum((d@e)*b)*1e6
    m=d@b.T
    f2=2*(np.sum((d@d.T)*(b@b.T))+np.sum(m*m.T))*1.e6
    return dict(delta_tensor=math.sqrt(f2),cross_mHa2=cross,extra_mHa=math.sqrt(f2+cross),
                e_mHa=math.sqrt(f2+cross+1.e6*np.sum(e*e)))

def reduced(u,w,x,a,H,h0,edges,e):
    r,b,c=w.shape
    a2=np.sum(a*a,axis=-1)
    ix=a2.reshape(r,b).argmax(1)+b*np.arange(r)
    new,meta=align(u[ix],a2[ix],edges,20,600)
    result=dict(rows=ix.tolist(),shared_tree=meta,rows_H_fraction=H[ix].sum()/H.sum())
    for name,t in (("original",edges),("aligned",new)):
        qa=angles(u,t)
        theta=qa[ix]
        gram0=tgram(u,x,a,ix,w,t)
        if name=="original":
            assert np.max(abs(np.diag(gram0)-H[ix].ravel()))<1e-11
        L,R=masks(t)
        stiff=(4*a2[ix,None]*((u[ix]*u[ix])@(L+R).T)).ravel()
        met,discrete,shl=tangent_shl(gram0,theta.ravel(),stiff)
        met['exact_SHL']=partial_replay(u,w,x,a,ix,t,theta,shl,e)
        met['exact_best']=partial_replay(u,w,x,a,ix,t,theta,discrete,e)
        uq=decode(np.rint(qa/STEP)*STEP,t)
        met['full_nearest_e2']=error(factors(uq,w))
        met['full_nearest_extra']=math.sqrt(met['full_nearest_e2']**2-np.sum(e*e)*1e6)
        result[name]=met
        print(name,met,time.perf_counter()-START,flush=True)
    result["reduction_centered"]=1-result["aligned"]["best_coordinate"]/result["original"]["SHL"]
    result["reduction_extra"]=1-result["aligned"]["exact_best"]["extra_mHa"]/result["original"]["exact_SHL"]["extra_mHa"]
    return result


def span(u,w,x,e):
    p=pack(u)
    g=p@p.T
    l=np.linalg.cholesky(g)
    q=sla.solve_triangular(l,p,lower=True,check_finite=False)
    # P = L Q, so Q Q^T=I. Use direct residual for the subtraction.
    b=(q@e)@q.T
    inc=np.sum(b*b)
    f2=np.sum(e*e)-inc
    qx=x@q.T
    ev=np.linalg.eigvalsh(qx.T@qx-b)[::-1]
    sp2=np.sum(np.minimum(ev,0.)**2)+np.sum(np.maximum(ev[len(x):],0.)**2)
    return dict(span_floor=1000*math.sqrt(f2),PSD_RC_floor=1000*math.sqrt(f2+sp2),inside=1000*math.sqrt(inc),outside_sq=1e6*f2)


def shrink9(u,w):
    # Fixed-U rank-45 feasible point. Orthonormalize EACH rho, not all rows.
    # Within each 127-d subspace, solve the PSD rank-constrained problem
    # exactly one block at a time. Cross-block terms updated in the same frame.
    r,b,c=w.shape
    assert (r,b,c)==(9,127,53)
    target=45
    p=pack(u)
    L=np.linalg.cholesky(gram(u,w))
    q=np.concatenate([sla.solve_triangular(l,v,lower=True,check_finite=False) for l,v in zip(L,p.reshape(r,b,D))])
    cross=(q@q.T).reshape(r,b,r,b).transpose(0,2,1,3)
    tgt=((q@M)@q.T).reshape(r,b,r,b)
    diag=np.stack([tgt[i,:,i,:] for i in range(r)])
    def proj(h):
        d,v=np.linalg.eigh(h)
        return v[:,-target:]*np.sqrt(np.maximum(d[-target:],0.))
    z=L.swapaxes(1,2)@w
    t=np.array([proj(f@f.T) for f in z])
    def from_t():
        return np.stack([sla.solve_triangular(l.T,ti,lower=False,check_finite=False) for l,ti in zip(L,t)])
    curves={}
    P2=M.ravel()@M.ravel()
    projX=np.empty((r,r,b,target))
    for j in range(r):
        projX[:,j]=cross[:,j]@t[j]
    for k in range(25):
        if k in (0,1,4,12,24):
            fitted=projX.transpose(0,2,1,3).reshape(r,b,r*target)
            kern=np.einsum("rij,rik->rjk",t,fitted,optimize=True)
            val=P2+np.sum(kern*kern)-2*np.sum((diag@t)*t)
            curves[str(k)]=1e3*math.sqrt(val)
        if k==24: break
        for i in range(r):
            y=projX[i].transpose(1,0,2).reshape(b,r*target)
            t[i]=proj(diag[i]+t[i]@t[i].T-y@y.T)
            projX[:,i]=cross[:,i]@t[i]
    ww=from_t()
    actual=error(factors(u,ww))
    assert abs(actual-curves["24"])<2e-6
    return dict(continuous_mHa=actual,curves=curves,w_norm=norm(ww),
                shape=[9,127,45],weight_frame="unconstrained PSD block optimum per sweep, no lambda or gap objective",
                at_8=math.hypot(actual,8),at_10=math.hypot(actual,10),
                allowance=math.sqrt(max(0.,400-actual**2)))


def gates(w,u,x,one,off):
    xx=np.empty((len(x),N,N))
    xx[:,I,J]=x/SC
    xx[:,J,I]=x/SC
    xx=xx.reshape(len(w),w.shape[2],N,N)
    h,S,beta,ne=[REF[k].item() if REF[k].ndim==0 else REF[k] for k in ("h1_thc","S","beta_1","electrons")]
    h1=dm.build_h1_prime(h,S,beta,ne,off,xx)
    eig=np.linalg.eigvalsh(h1)
    lam=dm.lambda_h2(w,off)+np.abs(eig).sum()
    gap=float(REF["energy_upper"])-float(REF["ecore"])+ne*beta+np.abs(eig).sum()-eig.sum()+.5*np.sum(off*off)
    er1=dm.h1_thc_reconstruction_error(one,h,S,beta,ne,off,xx)
    return dict(e1_mHa=er1*1000,Lambda=lam,gap=gap,lambda_eff=math.sqrt(gap*(2*lam-gap)))

def screen():
    # Ignore all restrictions except rank and PSD, keep all negative modes.
    ev=np.linalg.eigvalsh(M)[::-1]
    floors=1e3*np.sqrt(np.sum(np.minimum(ev,0.)**2)+np.r_[np.cumsum(np.maximum(ev,0.)[::-1]**2)[::-1],0])
    fmt=[]
    for r,b,c in [(5,127,81),(6,127,48),(6,127,49),(6,127,68),(7,127,41),(7,127,58),
                  (8,127,36),(8,127,50),(8,127,54),(9,127,45),(9,127,48),(9,127,53),
                  (10,127,41),(10,127,43),(11,127,37),(11,127,42),(22,63,24),(26,63,25),
                  (28,63,24),(28,47,24),(31,47,22),(37,47,18)]:
        k=r*min(b,c)
        model=cp.SpinFreeData_V1(r,b,c,N,10,7)
        o,i=model.outer_state_prep_qubit_cost(),model.inner_state_prep_qubit_cost()
        A=N+r*b
        s=(A-1).bit_length()
        Q=35+o["persistent"]+i["persistent"]+max(o["temporary"],i["temporary"],128-35-s)
        T=model.outer_state_prep()+model.inner_state_prep()+model.givens_rotations()
        fmt.append(dict(shape=[r,b,c],rank=k,lower_mHa=floors[k],A=A,Q=int(Q),Tnl=int(T),
                        conditional_max_ccx_below_200M=math.ceil((200e6/(46.935*Q)-T)/2)-1))
    return dict(shapes=fmt,psd_floor_by_rank={str(k):floors[k] for k in [289,290,300,350,400,405,430]},
                minimum_rank_by_extra={str(t):int(np.where(floors**2+t*t<=400)[0][0]) for t in (0,8,10,12,14,16)},
                conditional_max_ec={str(t):math.sqrt(400-t*t) for t in (0,8,10,12,14,16)})


def groupstats(u,w,H):
    r,b,c=w.shape
    G=gram(u,w)
    vals,V=np.linalg.eigh(G)
    wt=V.swapaxes(1,2)@w
    t2=np.sum(wt*wt,axis=2)
    x2=t2*vals
    cols=np.sqrt(np.sum((G@w)*w,axis=1))
    w1=np.sum(abs(w),axis=1)
    w2=norm(w,axis=1)
    i,j=np.triu_indices(b,1)
    overlap=G[:,i,j]
    rowH=H.reshape(r,b,-1).sum((1,2))
    cond=vals[:,-1]/vals[:,0]
    by=[]
    for k in range(r):
        by.append(dict(rho=k,minimum=vals[k,0],maximum=vals[k,-1],kappa=cond[k],
                       peak_overlap=overlap[k].max(),effective_rank=b*b/np.sum(vals[k]**2),
                       W_over_X=norm(w[k])/norm(cols[k]),abs_sum_over_X=norm(w1[k])/norm(cols[k]),
                       sum_H=rowH[k],small_eig_W_fraction=t2[k,vals[k]<.01].sum()/t2[k].sum()))
    return dict(by_rho=by,cond=pct(cond),abs_w=pct(abs(w)),W_row=pct(norm(w,axis=2)),W_col=pct(w2),
                l1_over_x=pct(w1/cols),l2_over_x=pct(w2/cols),W_F=norm(w),X_F=norm(cols),
                global_L2_over_X=norm(w)/norm(cols),global_L1_over_X=norm(w1)/norm(cols),
                max_individual_over_X=np.max(abs(w)/cols[:,None,:]),
                pct_sign_cancellation=100*(1-np.sum(abs(w.sum(axis=1)))/np.sum(w1)),
                small_eig_W_fraction=t2[vals<.01].sum()/t2.sum(),small_eig_X_fraction=x2[vals<.01].sum()/x2.sum(),
                projector_overlap=pct(overlap),pairs_gt_099=int((overlap>.99).sum()),
                corr_log_cond_H=np.corrcoef(np.log(cond),rowH)[0,1])

def spectrum(u,w,edges,x,e,tag,arrays):
    H,h0,mass,a=sensitivity(u,w,edges,x)
    theta=angles(u,edges)
    d=np.rint(theta/STEP)*STEP-theta
    uq=decode(theta+d,edges)
    dx=factors(uq,w)-x
    # Norms of J_X dtheta and J_M dtheta including cross-angle terms.
    v=np.zeros_like(u)
    y=np.zeros_like(u)
    y[:,0]=1.
    for k,(i,j) in enumerate(edges):
        ca=np.cos(theta[:,k])
        sa=np.sin(theta[:,k])
        y[:,i],y[:,j]=y[:,i]*ca,y[:,i]*sa
        v[:,i],v[:,j]=v[:,i]*ca-y[:,j]*d[:,k],v[:,i]*sa+y[:,i]*d[:,k]
    assert np.max(abs(y-u))<1.e-12
    assert np.max(abs((v*v).sum(1)-(mass*d*d).sum(1)))<1.e-11
    r,b,c=w.shape
    dp=(u[:,I]*v[:,J]+v[:,I]*u[:,J])*SC
    jx=(w.transpose(0,2,1)@dp.reshape(r,b,D)).reshape(r*c,D)
    del dp
    small=jx@x.T
    jm2=2*(np.sum((jx@jx.T)*(x@x.T))+np.sum(small*small.T))
    eq=residual(x+dx)
    em=1000*norm(eq)
    eq-=e
    idx=np.argsort(-H.ravel(),kind='stable')
    rankH=np.cumsum(H.ravel()[idx])
    iq=np.cumsum((H*d*d).ravel()[idx])
    edges_data=[]
    for k in range(N-1):
        edges_data.append(dict(edge=edges[k].tolist(),angle_variance=theta[:,k].var(),
           angle_folded_variance=np.arctan2(np.abs(np.sin(theta[:,k])),np.abs(np.cos(theta[:,k]))).var(),
           delta_variance=d[:,k].var(),rms_delta=np.sqrt(np.mean(d[:,k]**2)),
           H_sum=H[:,k].sum(),H_max=H[:,k].max(),diag_mHa2=np.sum(H[:,k]*d[:,k]**2)*1e6))
    frac={str(f):[rankH[int(np.ceil(H.size*f))-1]/rankH[-1],iq[int(np.ceil(H.size*f))-1]/iq[-1]] for f in (.001,.01,.02,.05,.1,.12,.25,.5)}
    if tag in ("D","A","B83","C"):
        for key,z in (("theta",theta),("dtheta",d),("H2",H),("edges",edges)):
            arrays[tag+"_"+key]=z
    ret=dict(angles=H.size,H2=pct(H),sum_H=H.sum(),mass=pct(mass),sum_old=h0.sum(),
             omitted_fraction=(H-h0).sum()/H.sum(),abs_delta=pct(abs(d)),delta_rms=norm(d)/np.sqrt(d.size),
             dtheta_norm=norm(d),dx_norm=norm(dx),du_norm=norm(uq-u),
             dx_per_dtheta=norm(dx)/norm(d),dx_per_du=norm(dx)/norm(uq-u),Jx_per_dtheta=norm(jx)/norm(d),
             tensor_per_dtheta=norm(eq)/norm(d),diag_mHa=np.sqrt(iq[-1])*1.e3,
             independent_uniform_mHa=1000*STEP*math.sqrt(H.sum()/12),
             linear_mHa=1000*math.sqrt(jm2),delta_M_mHa=norm(eq)*1000,nearest_e2=em,
             nearest_extra=math.sqrt(em**2-np.sum(e*e)*1e6),
             tail_fractions_H_and_diagonal=frac,by_angle=edges_data,
             weights=groupstats(u,w,H))
    return ret,H,h0,a


def interventions(u,w,x,edges,e,H,h0):
    """Single negative gradients; common first-order tensor displacement 1 mHa.
    Frozen partner and no fit repair. The exact H W-gradient is differentiated
    through both occurrences of W, including 2(a^T d)^2.
    """
    r,b,c=w.shape
    v=u.reshape(r,b,N)
    dot=v@v.transpose(0,2,1)
    bgrad=np.power(dot,3)@v
    bgrad=(bgrad-np.sum(v*bgrad,axis=2,keepdims=True)*v).reshape(-1,N)
    au=((w@w.swapaxes(-1,-2))*dot)@v
    mass,ad=adjoint(u,edges,2*au.reshape(-1,N))
    th=angles(u,edges)
    z=np.zeros_like(u)
    y=np.zeros_like(u)
    y[:,0]=1.
    for k,(i,j) in enumerate(edges):
        cs,sn=np.cos(th[:,k]),np.sin(th[:,k])
        y[:,i],y[:,j]=y[:,i]*cs,y[:,i]*sn
        z[:,i],z[:,j]=cs*z[:,i]-ad[:,k]*y[:,j],sn*z[:,i]+ad[:,k]*y[:,i]
    # dS/dA times P^T, computed in uncompressed orbital space.
    z=z.reshape(r,b,N)
    hh=mass.sum(axis=1).reshape(r,b,1)
    dg=8*(hh*((w@w.swapaxes(1,2))@(dot*dot))+dot*(z@v.swapaxes(1,2)))
    hg=(dg+dg.swapaxes(1,2))@w
    assert abs(np.sum(hg*w)-4*H.sum())<1.e-7
    grad_l1=np.sign(w)*np.sum(abs(w),axis=1,keepdims=True)
    res={}
    for label,dv,dw in (("Gram_offdiag2",bgrad,None),("W_L1col_squared",None,grad_l1),
                       ("W_L2_squared",None,w),("exact_trace_H_W",None,hg)):
        if dv is None:
            dy=factors(u,dw)
        else:
            dz=((u[:,I]*dv[:,J]+dv[:,I]*u[:,J])*SC).reshape(r,b,D)
            dy=(w.swapaxes(1,2)@dz).reshape(r*c,D)
        a=dy@x.T
        step=.001/math.sqrt(2*np.sum((dy@dy.T)*(x@x.T))+2*np.sum(a*a.T))
        t=unit(u-step*dv) if dv is not None else u
        f=w-step*dw if dw is not None else w
        yy=factors(t,f)
        d=residual(yy)
        hh1=sensitivity(t,f,edges,yy)[0]
        if label=="exact_trace_H_W":
            assert hh1.sum()<H.sum()
        res[label]=dict(step=step,actual_displacement_mHa=1000*norm(d-e),ec_mHa=norm(d)*1000,
                        sum_H=hh1.sum(),uniform_rms_reduction=1-math.sqrt(hh1.sum()/H.sum()),
                        W_F=norm(f),l1_aggregate=norm(np.sum(abs(f),axis=1)),
                        nu_gram=norm(gram(t,f)-np.eye(b)))
    return res


def replay(tag,run,name,probe,arrays):
    # Recompute raw, *shifted* errors at each physical checkpoint.
    path=SRC[run]/"runs"/name
    cstate=state(path/"continuous"/"gap_corrected")
    xc=factors(unit(cstate["u"]),cstate["w"])
    ec=error(xc)
    assert abs(ec-readjson(path/"continuous"/"report.json")["gap_corrected"]["e_c_mHa"])<1.e-7
    if tag in ("D","A"):
        table=SRC[run]/f"submission_base_11_127_{cstate['w'].shape[2]}.npz"
        metadata=readjson(table.with_suffix(".json"))
    else:
        if tag in ("C","B"):
            base=path/"probe"/"candidates"/("probe_"+probe)
        else:
            base=path/"endgame"/"candidates"/("augmented4" if name=="B28" else "null2")
        table=base/"candidate.npz"
        metadata=readjson(base/"dfthc_math.json")
    hashed(table,metadata["archive_sha256"])
    uq,wq,eq,one,off=public_table(table)
    xq=factors(uq,wq)
    e2=error(xq)
    checks=gates(wq,uq,xq,one,off)
    assert abs(e2-1000*metadata["official"]["error_2"])<1.e-7
    assert abs(checks["e1_mHa"]-1000*metadata["official"]["error_1"])<1.e-6
    assert abs(checks["lambda_eff"]-metadata["official"]["lambda_eff"])<1.e-7
    extra=math.sqrt(e2**2-ec**2)
    result=dict(source=run,job=name,shape=list(wq.shape),after=table.relative_to(SOTA).as_posix(),ec=ec,
                e2=e2,extra=extra,other_gates=checks,allowance=math.sqrt(max(0,400-ec*ec)),
                minimum_cut=max(0.,1-math.sqrt(max(0,400-ec*ec))/extra),at_30pct=math.hypot(ec,.70*extra),
                at_8=math.hypot(ec,8.),at_10=math.hypot(ec,10.))
    print("verified",tag,ec,e2,extra,checks,round(time.perf_counter()-START,2),flush=True)
    if probe is None:
        return result
    s=state(path/"probe"/probe)
    u=unit(s["u"])
    w=s["w"]
    edges=s["edges"]
    x=factors(u,w)
    e=residual(x)
    ep=1000*norm(e)
    result["prelock_ec"]=ep
    assert abs(ep-next(row for row in readjson(path/"probe"/"report.json")["trials"] if row["method"]==probe)["e_c_mHa"])<1e-7
    if tag=="C":
        result["fixedU_9x45"]=shrink9(unit(cstate["u"]),cstate["w"])
        print("shrink",result["fixedU_9x45"],flush=True)
    del xc,cstate
    if tag=="B":
        return result
    stats,H,h0,a=spectrum(u,w,edges,x,e,tag,arrays)
    result["prelock"]=stats
    print(tag,"angles",stats["sum_H"],stats["nearest_e2"],stats["dx_per_dtheta"],flush=True)
    _g=stats["weights"]
    print(tag,"weights",_g["global_L2_over_X"],_g["max_individual_over_X"],_g["pct_sign_cancellation"],_g["small_eig_W_fraction"],flush=True)
    if tag in ("D","A","B83"):
        result["waves"]=[]
        prev=ep**2
        frozen=np.zeros_like(H,dtype=bool)
        for k in (80,120,160,240,320):
            v,q,mask,t=wave(path/"lock"/f"turn1_{k}")
            assert np.array_equal(t,edges) and not (frozen&~mask).any()
            y=factors(v,q)
            ew=error(y)
            old=H[mask].sum()/H.sum()
            fraction=mask.mean()
            result["waves"].append(dict(wave=k,locked=int(mask.sum()),fraction=fraction,e2=ew,
                initial_H_fraction=old,sq_increment=ew**2-prev,cumulative_sq=ew**2-ep**2,du=norm(v-u),dw=norm(q-w)))
            frozen,prev=mask,ew**2
        del v,q,y
        assert abs(ew-readjson(path/"lock"/"report.json")["passes"]["SHL320"])<1e-7
        result["late_fraction"]=(ew**2-result["waves"][-2]["e2"]**2)/(ew**2-ep**2)
        result["at_240_budget_20"]=400.-result["waves"][-2]["e2"]**2
        result["SHL_extra"]=math.sqrt(ew**2-ep**2)
        print(tag,"trajectory",[(w1["wave"],w1["e2"]) for w1 in result["waves"]],result["late_fraction"],flush=True)
        if tag in ("D","A"):
            result["regularizers"]=interventions(u,w,x,edges,e,H,h0)
            print(tag,"steps",result["regularizers"],flush=True)
        result["one_row_per_rho"]=reduced(u,w,x,a,H,h0,edges,e)
        print(tag,"relative gain",result["one_row_per_rho"]["reduction_extra"],flush=True)
    if tag in ("D","A","B83","C"):
        df=residual(xq)
        df-=e
        cr=2*np.dot(df.ravel(),e.ravel())*1e6
        displacement=1000*norm(df)
        assert abs(displacement**2+cr+ep**2-e2**2)<1e-6
        result["pre_to_final"]=dict(delta_tensor=displacement,cross_mHa2=cr,extra_mHa=math.sqrt(e2*e2-ep*ep))
        del df
        if tag in ("D","A","B83"):
            result["span_pre"]=span(u,w,x,e)
        del e
        if tag in ("D","A","B83"):
            result["span_final"]=span(uq,wq,xq,residual(xq))
            result["outside_share"]=(result["span_final"]["outside_sq"]-result["span_pre"]["outside_sq"])/(e2**2-ep**2)
            print(tag,"span",result["span_pre"],result["span_final"],result["outside_share"],flush=True)
    return result

def clean(obj):
    if isinstance(obj,np.generic): return obj.item()
    raise TypeError(type(obj))

def main():
    init()
    receipt=dict(scope="VERIFIED: packed symmetric FeMoCo replay and centered restricted tangent. No circuit or salt test.",
                 projected="at_8, at_10, at_30pct, CCX budgets assume stated continuous error or lambda; no retraining inferred",
                 projected_lambda=46.935,quantiles=QLEVELS,step_rad=STEP,numpy=np.__version__,python=sys.version,
                 one_cpu_threads=1,guarded_peak_limit=880_000_000,inputs_sha256=SHA,results={})
    arrays={}
    for tag,run,name,probe in [("C",78,"C","native"),("B",78,"B","both"),("R10",60,"R10",None),
                                ("B26",60,"B26",None),("B28",60,"B28",None),("B83",83,"B","protected"),
                                ("D",78,"D","native"),("A",78,"A","refined")]:
        receipt["results"][tag]=replay(tag,run,name,probe,arrays)
        print(tag,"done",round(time.perf_counter()-START,3),psutil.Process().memory_info().peak_wset,flush=True)
    np.savez("angle_spectra.npz",**arrays)
    with open("angle_spectra.npz","rb") as f:
        receipt["angle_spectra_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    receipt["screen"]=screen()
    print("limits",receipt["screen"]["minimum_rank_by_extra"],flush=True)
    receipt["wall_s"]=time.perf_counter()-START
    receipt["peak_RSS_bytes"]=psutil.Process().memory_info().peak_wset
    assert receipt["peak_RSS_bytes"]<880_000_000 and "torch" not in sys.modules
    Path("receipt.json").write_text(json.dumps(receipt,default=clean,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print("complete",receipt["peak_RSS_bytes"],flush=True)

if __name__=="__main__":
    main()
