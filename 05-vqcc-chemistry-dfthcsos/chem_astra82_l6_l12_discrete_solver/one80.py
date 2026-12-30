# SPDX-License-Identifier: Apache-2.0
# Excerpts of #78 physics.py, adapted for local CPU-only imports.
from common import *
from scipy.optimize import minimize, linear_sum_assignment
STEP=step; SC=sc
def unpack(z):
    h = np.empty(z.shape[:-1]+(N,N))
    h[...,I,J] = h[...,J,I] = z/SC
    return h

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

def words(t):return (np.rint(t/step).astype(np.int64)%128).astype("u1")
splitmass=support

