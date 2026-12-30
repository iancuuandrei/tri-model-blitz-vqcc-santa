# Modified 2026 by V7-APEX contributors.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
# V4-APEX numerical kernels through Astra72, adapted by V5 for raw CPU replay.
from readback import np, dm, ref, digest, HERE, json, os, sys, load, PINS
from pathlib import Path
import math, time, subprocess, shutil
clock=time.perf_counter
from scipy.optimize import minimize,linear_sum_assignment
import scipy.linalg as la
N=76; I,J=np.tril_indices(N); D=len(I); SC=np.sqrt(1.+(I!=J))
STEP=np.pi/64; AIM=3.914912; BETA=1.e-5
# From apex.py
def pack(h):
    return h[...,I,J]*SC

def unpack(z):
    h = np.empty(z.shape[:-1]+(N,N))
    h[...,I,J] = h[...,J,I] = z/SC
    return h

def proj(u):
    return u[...,I]*u[...,J]*SC

def unit(x):
    return x / np.maximum(1e-30,np.linalg.norm(x,axis=-1,keepdims=True))

def angles(u, edges):
    v = u.copy()
    th = np.empty((len(v),N-1))
    for k in reversed(range(N-1)):
        a,b = edges[k]
        th[:,k] = np.arctan2(v[:,b],v[:,a])
        v[:,a] = np.hypot(v[:,b],v[:,a])
    return th

def words(th):
    return (np.rint(th/STEP).astype(np.int64)%128).astype("u1")

def splitmass(edges):
    m = np.eye(N)
    sub = np.empty((N-1,N))
    for k in reversed(range(N-1)):
        a,b = edges[k]
        m[a] += m[b]
        sub[k] = m[a]
    return sub

def summary(raw,y,w,o,rows=None):
    h = raw.base-unpack(o.ravel()@y)
    ev,v = np.linalg.eigh(h)
    lam=abs(ev).sum()+dm.lambda_h2(w,o)
    g=raw.g0+abs(ev).sum()-ev.sum()+.5*np.sum(o*o)
    l=math.sqrt(max(0.,g*(2*lam-g))) if g>0 else None
    d=dict(E_gap=g,Lambda=lam,lambda_eff=l)
    if rows is not None:
        i,j = linear_sum_assignment(-abs(rows@v))
        d["e1_mHa"] = 1000*np.linalg.norm((rows[i].T*ev[j])@rows[i]-h)
    return d,h

# From quantize.py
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

# From prune.py
def chart_gradient(q,edges,gu):
    th=q.astype(float)*STEP
    c,s=np.cos(th),np.sin(th)
    u=np.zeros((len(q),N))
    u[:,0]=1.
    amp=np.empty_like(th)
    for k,(a,b) in enumerate(edges):
        amp[:,k]=u[:,a]
        u[:,a],u[:,b]=c[:,k]*amp[:,k],s[:,k]*amp[:,k]
    v=gu.copy()
    g=np.empty_like(th)
    for k in reversed(range(N-1)):
        a,b=edges[k]
        g[:,k]=amp[:,k]*(c[:,k]*v[:,b]-s[:,k]*v[:,a])
        v[:,a]=c[:,k]*v[:,a]+s[:,k]*v[:,b]
    return g,amp

# From gauge.py
def gauge(q,edges):
    q=np.asarray(q,np.int64)
    assert q.shape[1]==75 and np.all((q>=0)&(q<128))
    left=np.ones(len(q),bool)
    live=np.zeros((len(q),76),bool)
    live[:,0]=True
    a=np.minimum(q%64,64-q%64)
    for k,(p,c) in enumerate(edges):
        left=live[:,p].copy()
        a[~left,k]=0
        live[:,c]=left & (a[:,k]!=0)
        live[:,p]=left & (a[:,k]!=32)
    signs=np.ones((len(q),76),np.int8)
    out=np.empty(q.shape,dtype=np.uint8)
    for k in range(74,-1,-1):
        p,c=edges[k]
        x=q[:,k]
        s=np.where(x<64,1,-1)
        co=np.where((x>32)&(x<96),-1,1)
        # Input sign derived from the left output unless cos=0. In
        # that case choose the right sign so that the new word is -32.
        h=np.where(a[:,k]==32,-s*signs[:,c],co*signs[:,p])
        out[:,k]=(s*signs[:,c]*h*a[:,k])%128
        signs[:,p]=h
    assert np.array_equal(out>>6,(out>>5)&1)
    return out,signs[:,0]

# From feasible.py
def tax(w):
    a=np.hypot(w,1.e-4)
    ell=a.sum(1)
    signed=w.sum(1)
    return .5*np.sum(ell**2-signed**2),ell[:,None,:]*(w/a)-signed[:,None,:]

class FixedGap:
    """Exact Gram contraction with the residual anchored in FP64."""
    def __init__(self,z,mat):
        self.w0=w=z["W"]
        self.o=z["H2_I"]-w.sum(1)
        self.r,self.b,c=w.shape
        self.u=z["U"].reshape(-1,N)
        p=self.u[:,I]*self.u[:,J]*SC
        y=(w.transpose(0,2,1)@p.reshape(self.r,self.b,-1)).reshape(-1,len(I))
        e=y.T@y-mat
        self.e02=np.vdot(e,e)
        self.k=(p@p.T).reshape(self.r,self.b,self.r,self.b).transpose(0,2,1,3).copy()
        p=p.reshape(self.r,self.b,-1)
        self.lin=(p@e)@p.transpose(0,2,1)
        self.g0=w@w.transpose(0,2,1)
        # Orthogonal right complement of the physical offsets.
        null=np.linalg.qr(self.o[:,:,None],mode="complete")[0][:,:,1:]
        ker=self.k[np.arange(self.r),np.arange(self.r)]
        wq=w@null
        a,self.left=np.linalg.eigh(ker)
        b,right=np.linalg.eigh(wq.transpose(0,2,1)@ker@wq)
        self.right=null@right
        self.l2=a[:,:,None].clip(0)*b[:,None,:].clip(0)
        self.scale=1./np.sqrt(self.l2+.00045)
        self.x0=np.zeros_like(self.l2).ravel()
        self.calls=0

    def transform(self,z):
        return self.w0+self.left@(z.reshape(self.scale.shape)*self.scale)@self.right.transpose(0,2,1)

    def evaluate(self,z):
        w=self.transform(z)
        delta=w@w.transpose(0,2,1)-self.g0
        cov=(self.k@delta[None]@self.k.transpose(0,1,3,2)).sum(1)
        e2sq=self.e02+np.sum((2*self.lin+cov)*delta)
        err_grad=(self.lin+cov)@w
        value,grad=tax(w)
        return w,e2sq,err_grad,value,grad

    def fg(self,z,target,rho):
        self.calls+=1
        w,e2sq,err_grad,v,g=self.evaluate(z)
        excess=max(0.,e2sq-target*target)
        f=.25*e2sq+BETA*v+(.125*rho/target**2)*excess**2
        gw=(1.+rho*excess/target**2)*err_grad+BETA*g
        gz=self.left.transpose(0,2,1)@gw@self.right
        return float(f*1.e6),(gz*self.scale).ravel()*1.e6

def js(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))

def savejson(path, info):
    path.write_text(json.dumps(info, indent=2, default=js, allow_nan=False)+"\n", encoding="utf-8")


def tensor(u, w, tie):
    return (w.transpose(0,2,1) @ proj(u)[tie]).reshape(-1,D)


def decode(q, edges):
    return unit(dm.reconstruct_u_vectors(q.astype(np.float64)/64,edges))


def density(base, apply, start=None, steps=2200, tol=1e-9):
    """Accelerated spectral projection of the gap dual onto [0,2I]."""
    x = pack(1.5*np.eye(N)) if start is None else start.copy()
    last, k, a = x, 0, pack(base)
    for it in range(steps):
        d,v = np.linalg.eigh(unpack(x-(a+apply(x))/7.5))
        z = pack((v*d.clip(0,2)) @ v.T)
        diff = z-last
        if (x-z) @ diff > 0:
            k = 0
        x,last,k = z+(k/(k+3))*diff,z,k+1
        if it>15 and np.linalg.norm(diff)<tol:
            break
    return last

class Raw:
    def __init__(self):
        self.hashes = dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),
                           shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),
                           reference=digest(ref.__file__))
        if self.hashes != PINS:
            raise ValueError(self.hashes)
        self.fixed = ref.load_fixed_shifts()
        self.S = dm.symmetric_from_lower(self.fixed["Hsym_lower"],N).astype(float)
        self.beta = float(self.fixed["H1_I"].item())-np.trace(self.S)/2
        v = ref.load_reference(ref.check_fcidump())
        self.base = v["h1_thc"]-.5*v["electrons"]*self.S+self.beta*np.eye(N)
        self.g0 = ref.UPPER_ENERGY-v["ecore"]+v["electrons"]*self.beta
        self.M = v["tei"][I,J][:,I,J]*SC[:,None]*SC
        h = np.outer(pack(self.S),pack(np.eye(N)))
        self.M += (h+h.T)*.5

    def dual(self):
        self.d = density(self.base,lambda z:self.M@z)
        h = self.base + unpack(self.M@self.d)
        self.gap = self.g0 - 2*np.minimum(np.linalg.eigvalsh(h),0).sum()+.5*self.d@self.M@self.d
        self.tilt = max(0.,2*(self.gap-AIM)/(self.d@self.d))
        self.target = self.M + np.outer(self.d,self.d)*(self.tilt/(self.d@self.d))

    def offsets(self,y,w,start=None,steps=2200):
        d = density(self.base,lambda v:(y@v)@y, self.d if start is None else start,steps)
        return -(y@d).reshape(w.shape[0],-1),d


def layout(r,b):
    if N+r*b>1473: raise ValueError("outside shape envelope")
    return np.arange(r*b).reshape(r,b)

class Checks:
    """A CPU worker loads the checked raw inputs once per trajectory."""
    def __init__(self,log):
        self.log = log
        self.path = log.path/"candidates"
        self.path.mkdir()
        self.process = subprocess.Popen(
            [sys.executable,"-B","-u",str(HERE/"readback.py"),"--stream"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
            env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        self.log("cpu_reader",pid=self.process.pid,parent=os.getpid(),script=digest(HERE/"readback.py"))

    def __enter__(self):
        return self

    def __exit__(self,typ,value,tb):
        self.process.stdin.close()
        if self.process.wait()!=0 and typ is None:
            raise RuntimeError("CPU verification process failed")
        self.process.stdout.close()

    def verify(self,path,local):
        p = self.process
        print(json.dumps(str(path.resolve())),file=p.stdin,flush=True)
        data = p.stdout.readline()
        if not data:
            raise RuntimeError("CPU verification returned no data")
        rec = json.loads(data)
        assert not rec["process"]["torch_imported"] and rec["process"]["pid"]!=os.getpid()
        assert rec["archive_sha256"]==digest(path)
        v = rec["official"]
        diff = {k:abs(v[k]-local[k]) for k in ("Lambda","E_gap","lambda_eff")}
        diff.update({f"e{i}_mHa":abs(v[f"error_{i}"]*1000-local[f"e{i}_mHa"]) for i in (1,2)})
        if max(diff.values())>2.e-7:
            raise ArithmeticError(f"official mismatch {diff}")
        rec["independent_absolute_differences"] = diff
        return rec

    def trial(self,eng,tag,q,w,one=None,o=None):
        raw,tie,edges = eng.raw,eng.tie,eng.edges
        u = decode(q,edges)
        y = tensor(u,w,tie)
        if o is None:
            o,_ = raw.offsets(y,w,steps=400)
        if one is None:
            h = raw.base-unpack(o.ravel()@y)
            one = words(angles(np.linalg.eigh(h)[1].T,edges))
        local,_ = summary(raw,y,w,o,decode(one,edges))
        local["e2_mHa"] = float(1000*np.linalg.norm(y.T@y-raw.M))
        folder = self.path/tag
        folder.mkdir()
        path = folder/"candidate.npz"
        from orientation import frame,plant
        full=frame(np.concatenate([one,q[tie.ravel()]]).astype('u1'),edges,0)[0]
        assert np.all((full>>6)==((full>>5)&1))
        plant(full,edges)
        u=decode(full[N:],edges)
        np.savez(path,brot=np.int64(7),tree_edges=edges.astype("<i8"),
                 angle_words=full,
                 U=u[tie].astype("<f8"),W=w.astype("<f8"),H2_I=(o+w.sum(1)).astype("<f8"),
                 H1_I=np.asarray(raw.fixed["H1_I"],"<f8"),
                 Hsym_lower=np.asarray(raw.fixed["Hsym_lower"],"<f8"))
        rec = self.verify(path,local)
        rec["stage"] = tag
        rec["provisional_one_body"] = False
        savejson(folder/"dfthc_math.json",rec)
        self.log("cpu_checked",phase=tag,metrics=rec["official"],sha256=rec["archive_sha256"],
                 passes=rec["passes_chemistry"],target=rec["target"])
        return rec

