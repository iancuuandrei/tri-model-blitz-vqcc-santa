# SPDX-License-Identifier: Apache-2.0
"""Single-thread C+4 continuation and projected Gauss-Newton on CPU.
Independent scout when external GPU jobs prevent the full CUDA budget.
"""
from positive123 import *
from chemistry import Chemistry,normalized,rotate,pack as packmat,full,align
from common import save,log
import positive123 as pos
from pathlib import Path
C=Chemistry()
def setc(num):
    global c
    pos.c=c=num
def tensors(u,w):
    y=np.empty((r,c,len(M)))
    for i in range(r):y[i]=w[i].T@pack(u[i])
    return y.reshape(-1,len(M))
def pull(u,w,g):
    gu=np.empty_like(u);gw=np.empty_like(w)
    for i,v in enumerate(g.reshape(r,c,-1)):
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
    a=np.empty((r,c,len(M)))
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
    file=Path('restart')/f'cpu_{seed}_{phase}.npz'
    np.savez(file,u=split(x)[0],w=split(x)[1])
    log('cpu_stage_end',seed=seed,stage=phase,fit=err,sha256=sha(file))
    return x
def reduce_rank(x):
    u,w=split(x)
    k=(u@u.transpose(0,2,1))**2
    d,v=np.linalg.eigh(w.transpose(0,2,1)@k@w)
    # Keep the best 45-dimensional covariance in this sector's span.
    # Align to a subset of the input columns to preserve the positive gauge.
    z=w@v[:,:,-45:]
    w0=np.stack([a[:,np.argsort(-np.linalg.norm(a,axis=0))[:45]] for a in w])
    z=align(z,w0)
    setc(45)
    return join(u,z)
def snap(x,tag,seed):
    u,w=split(x)
    C.prev=None
    wc,o,metrics=C.correct(u,w,iterations=650,spin=100)
    y=tensors(u,wc)
    err=1000*np.linalg.norm(y.T@y-M)
    f=C.fixed
    folder=Path('checkpoints')/tag
    folder.mkdir(exist_ok=True)
    dest=folder/'9_127_45.npz'
    np.savez(dest,U=u,W=wc,H2_I=o,H1_I=np.float64(f['H1_I'].item()),Hsym_lower=f['Hsym_lower'].astype(float))
    data=dict(shape=list(w.shape),stage=tag+'_LM',e_c_mHa=float(err),sha256=sha(dest),seed=seed,**metrics)
    save(dest.with_suffix('.json'),data)
    log('cpu_snap',**data)
def run(seed,tag,steps):
    path=Path(f'restart/cpu_pos_{seed}.npz')
    receipt=[a for a in map(json.loads,Path('cpu_positive.jsonl').read_text().splitlines()) if a['seed']==seed][-1]
    assert receipt['sha256']==sha(path)
    setc(49)
    with np.load(path) as a:x=join(a['u'],a['w'])
    x=solve(x,6e-6,steps,'signed49',seed)
    x=reduce_rank(x)
    x=solve(x,5e-6,steps,'recovery45',seed)
    x=solve(x,2e-6,2,'lm45',seed,6)
    x=solve(x,1e-6,steps,'signed45',seed)
    x=solve(x,7e-7,2,'finish45',seed,8)
    snap(x,tag,seed)
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    for seed in sys.argv[2:]:run(int(seed),'cpu'+seed,int(sys.argv[1]))
