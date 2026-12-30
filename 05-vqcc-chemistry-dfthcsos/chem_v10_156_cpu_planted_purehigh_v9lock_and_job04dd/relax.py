# SPDX-License-Identifier: Apache-2.0
# Adapted from #149 cpu_cold. Relax real bases on the pinned raw target, no constraints on angles.
from common150 import *
F=next(w.parent.glob("chem_v10_147_*"))
sys.path.insert(0,str(F))
from chemistry import Chemistry, normalized
C=Chemistry()
M=np.load(F/'M.npy',mmap_mode='r')
m2=sum(np.vdot(M[a:a+100],M[a:a+100]) for a in range(0,len(M),100))
n=76
I,J=np.tril_indices(n)
S=np.where(I==J,1.,np.sqrt(2.))
def pack(u):return u[:,I]*u[:,J]*S
def join(u,z):return np.r_[u.ravel(),z.ravel()]
def split(v):return v[:r*b*n].reshape(r,b,n),v[r*b*n:].reshape(r,b,k)
def retract(x):
    u,q=split(x)
    return join(normalized(u),q)
def log(kind,**data):print(kind,data,g.peak_rss_bytes(),flush=True)
def sha(p):return g.sha256_file(p)

def tensors(u,w):
    y=np.empty((r,k,len(M)))
    for i in range(r):y[i]=w[i].T@pack(u[i])
    return y.reshape(-1,len(M))
def pull(u,w,g):
    gu=np.empty_like(u);gw=np.empty_like(w)
    for i,v in enumerate(g.reshape(r,k,-1)):
        gw[i]=pack(u[i])@v.T
        aux=w[i]@v
        for a in range(0,b,32):
            sl=slice(a,a+32)
            mat=np.empty((len(aux[sl]),n,n))
            mat[:,I,J]=mat[:,J,I]=aux[sl]/S
            gu[i,sl]=2*(mat@u[i,sl,:,None])[:,:,0]
    gu-=u*(gu*u).sum(-1,keepdims=True)
    return join(gu,gw)
def fg2(x,beta):
    u,w=split(x)
    y=tensors(u,w)
    ym=y@M
    k=y@y.T
    z=y@C.d
    err=m2+(k*k).sum()-2*np.vdot(y,ym)
    regular=np.sqrt(w*w+1e-8)
    norm=regular.sum(1)
    mass=w.sum(1)
    tax=.5*((norm+mass)*(norm-mass)).sum()
    tilt=C.tilt
    val=.25*err+beta*tax-.5*tilt*(z@z)
    Gy=k@y-ym
    del ym
    Gy-=tilt*z[:,None]*C.d
    gradient=pull(u,w,Gy)
    split(gradient)[1][:]+=beta*(norm[:,None,:]*w/regular-mass[:,None,:])
    return val,gradient,1000*np.sqrt(max(0,err))
def preconditioner(x):
    u,w=split(x)
    h=w.transpose(0,2,1)@((u@u.transpose(0,2,1))**2)@w
    au=2*(w*(w@h)).sum(-1,keepdims=True)
    aw=h.diagonal(axis1=1,axis2=2)[:,None,:]
    return join(np.broadcast_to(au+.001*au.mean(),u.shape),np.broadcast_to(aw+.00065,w.shape))
def product(u,w,y,k,dx):
    du,dw=split(dx)
    a=np.empty((r,k,len(M)))
    for i in range(r):
        dp=(u[i][:,I]*du[i][:,J]+du[i][:,I]*u[i][:,J])*S
        a[i]=w[i].T@dp+dw[i].T@pack(u[i])
    d=a.reshape(-1,len(M))
    return pull(u,w,(y@d.T)@y+k@d)
def solve(x,beta,nstep,phase,seed,cg=0):
    f,g,err=fg2(x,beta)
    scale=preconditioner(x)
    history=[];alpha=1.
    log('cpu_phase',seed=seed,shape=list(split(x)[1].shape),phase=phase,fit=err,steps=nstep,cg=cg)
    for i in range(nstep):
        u,w=split(x)
        if cg:
            y=tensors(u,w)
            k=y@y.T
            d=np.zeros_like(g)
            residual=g.copy()
            z=residual/scale
            h=residual@z
            for _ in range(cg):
                az=product(u,w,y,k,z)+.006*scale*z
                eta=h/max(z@az,1.e-30)
                d+=eta*z
                residual-=eta*az
                h1=residual@(residual/scale)
                z=z*(h1/h)+residual/scale
                h=h1
            del y,k
        else:
            d=g.copy()
            saved=[]
            for a,b0,sy in reversed(history):
                v=a@d/sy;saved.append(v);d-=v*b0
            d*=alpha/scale
            for a,b0,sy in history:d+=(saved.pop()-b0@d/sy)*a
        du,dw=split(d)
        du-=u*(du*u).sum(-1,keepdims=True)
        slope=g@d
        for j in range(16):
            nxt=retract(x-2.**(-j)*d)
            f1,g1,err1=fg2(nxt,beta)
            if f1<f-.0001*2**(-j)*slope:break
        else:break
        if not cg:
            a,b0=nxt-x,g1-g
            sy=a@b0
            if sy>0:
                history=(history+[(a,b0,sy)])[-6:]
                alpha=np.clip(sy/(b0@(b0/scale)),1.e-6,10.)
            else:history=[];alpha=1.
        x,f,g,err=nxt,f1,g1,err1
        if (i+1)%20==0:log('cpu_progress',seed=seed,phase=phase,step=i+1,fit=err)
    file=Path('chem')/f'cpu_{seed}_{phase}.npz'
    np.savez(file,u=split(x)[0],w=split(x)[1])
    log('cpu_stage_end',seed=seed,stage=phase,fit=err,sha256=sha(file))
    return x


if __name__=="__main__":
    for name in sys.argv[1:]:
        f=np.load(c/name/"candidate.npz")
        r,b,k=f["W"].shape
        x=join(f["U"],f["W"])
        print(name,fg2(x,0)[2],flush=True)
        for stage,it in enumerate([50,55,55]):
            x=solve(x,0.,it,name+"_"+str(stage),156)
        u,z=split(x)
        Y=tensors(u,z)
        ec=1000*np.sqrt(sum(np.sum((Y[:,i:i+128].T@Y-M[i:i+128])**2) for i in range(0,len(M),128)))
        np.savez("chem/relax_"+name+".npz",U=u,W=z,tree_edges=f["tree_edges"],ec=ec)
        print(name,ec,flush=True)
