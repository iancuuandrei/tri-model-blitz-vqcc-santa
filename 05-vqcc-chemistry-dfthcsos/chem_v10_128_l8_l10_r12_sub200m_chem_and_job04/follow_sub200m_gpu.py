# SPDX-License-Identifier: Apache-2.0
"""FeMoCo job_04. Seven-bit J=5 follower training and independent replay.
Run with --help inside the Apache #113 kit. No network or Drive mount code.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, sys, json, shutil, hashlib, math
from pathlib import Path
import numpy as np

I,J=np.tril_indices(76)
S=np.where(I==J,1.,np.sqrt(2.))
D=len(I)
STEP=np.pi/64
MASKS={12:(9,11,13),10:(9,11,13,14,15),8:(6,9,10,11,13,14,15)}
AIM=3.914912

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def validate(e):
    if e.shape!=(75,2) or e.dtype.kind not in 'ui':raise ValueError('bad tree shape or dtype')
    seen={0}
    for a,b in e:
        if a not in seen or b in seen or not 0<=b<76:raise ValueError('bad Givens order')
        seen.add(b)
    return e.astype(np.int64)

def decode(x,e):
    y=np.zeros((len(x),76))
    y[:,0]=1.
    for i,(p,c) in enumerate(e):
        t=x[:,i]*STEP
        y[:,c]=y[:,p]*np.sin(t)
        y[:,p]*=np.cos(t)
    return y

def encode(u,e,car=None):
    v=u.copy()
    x=np.empty((len(v),75))
    mass=np.empty_like(x)
    for i in reversed(range(75)):
        p,c=e[i]
        sign=np.where(v[:,p]<0,-1.,1.)
        mid=0 if car is None else 64*car[:,i%5].astype(float)
        x[:,i]=np.arctan2(v[:,c]*sign,abs(v[:,p]))/STEP+mid
        mass[:,i]=v[:,p]**2+v[:,c]**2
        v[:,p]=sign*np.sqrt(mass[:,i])*np.where(mid==0,1,-1)
    return x,mass

def carrier(q):
    return ((q>>5)^(q>>6))&1

def words(x,car=None):
    mid=0 if car is None else 64*car[:,np.arange(75)%5].astype(float)
    return ((np.rint((x-mid+64)%128-64).clip(-32,31)+mid)%128).astype('u1')

def gf_rank(z):
    basis={}
    for col in np.unpackbits(z,axis=1).T:
        x=int.from_bytes(np.packbits(col).tobytes(),'little')
        while x:
            k=x.bit_length()
            if k not in basis:
                basis[k]=x
                break
            x^=basis[k]
    return len(basis)

def audit(q,profile):
    if q.dtype!=np.uint8 or q.shape[1]!=75 or q.max()>127:raise ValueError('bad words')
    a=np.arange(len(q))
    result={}
    for j,(r,masks) in profile.items():
        z=q[:,5*j:5*j+5]^q[:,5*j-5:5*j]
        rank=gf_rank(z^z[a%16]^z[a//16*16]^z[0])
        cnt=0
        for m in masks:
            ix=np.arange(0,len(z)-m,16)[:,None]+[i for i in range(16) if i&m==i]
            if np.bitwise_xor.reduce(z[ix],axis=1).any():raise AssertionError((j,m))
            cnt+=len(ix)
        if rank>r:raise AssertionError((j,rank,r))
        result[j]=dict(rank=rank,checks=cnt,omitted=list(masks),bound=r)
    return result

def syndrome(masks):
    return np.array([sum(1<<i for i,m in enumerate(masks) if t&m==t) for t in range(16)])

def parity_min(c0,c1,masks):
    """Minimum-cost bitplane with every observable mask zero.
    Padded free rows extend the downward-closed legal domain exactly."""
    batch=max(1,180000//(1<<len(masks)))
    if len(c0)>batch:
        return np.vstack([parity_min(c0[i:i+batch],c1[i:i+batch],masks) for i in range(0,len(c0),batch)])
    s=syndrome(masks)
    a=np.arange(1<<len(masks))
    h=np.full((len(c0),len(a)),np.inf)
    h[:,0]=0
    history=[]
    for i,m in enumerate(s):
        x=h+c0[:,i,None]
        y=h[:,a^m]+c1[:,i,None]
        history.append(x>y)
        h=np.minimum(x,y)
    j=np.zeros(len(c0),int)
    z=np.empty(c0.shape,'u1')
    for i in reversed(range(16)):
        z[:,i]=history[i][np.arange(len(j)),j]
        j^=z[:,i].astype(int)*s[i]
    return z

def project_lane(x,prev,weight,d,masks):
    # The low d bits of each XOR are constant inside each bank. This
    # eliminates d mixed dimensions while still allowing pure high terms.
    n=len(x)
    pad=(-n)%16
    def bank(a):return np.pad(a,(0,pad)).reshape(-1,16)
    mid=64*carrier(prev).astype(float)
    a=bank((x-mid+64)%128-64)
    w=bank(weight)
    b=bank(prev&63).astype(int)
    stride=1<<d
    res=np.arange(stride)
    lo=(b[:,:,None]^res)&(stride-1)
    delta=lo+stride*np.rint((a[:,:,None]-lo)/stride).clip(-32//stride,32//stride-1)-a[:,:,None]
    choice=((delta**2*w[:,:,None]).sum(1)).argmin(1)
    low=(b^choice[:,None])&(stride-1)
    options=np.arange(1<<(6-d))
    grid=((options*stride+32)%64-32)
    cost=w[:,:,None]*(low[:,:,None]+grid-a[:,:,None])**2
    z=np.zeros_like(b)
    for bit in reversed(range(6-d)):
        val=(options>>bit)&1
        c0=cost[:,:,val==0].min(2)
        c1=cost[:,:,val==1].min(2)
        old=(b>>(bit+d))&1
        take=parity_min(np.where(old,c1,c0),np.where(old,c0,c1),masks)^old
        z|=take<<bit
        cost[take[:,:,None]!=val]=np.inf
    # Discrete coordinate descent in the ANF nullspace. Each free
    # monomial toggles its whole upper set and preserves all checks.
    for i in reversed(range(16)):
        if i in masks:continue
        ix=np.flatnonzero(np.arange(16)&i==i)
        trial=z[:,ix,None]^options
        costs=(w[:,ix,None]*(low[:,ix,None]+grid[trial]-a[:,ix,None])**2).sum(1)
        z[:,ix]^=costs.argmin(1)[:,None]
    return ((mid+(low+grid[z]).ravel()[:n])%128).astype('u1')

def depths(r,cost):
    if r not in (12,14,16,20):raise ValueError('unsupported rank')
    d=np.full(5,(30-r)//5)
    d[np.argsort(cost.sum(0),kind='stable')[:(30-r)%5]]+=1
    return d

def project(x,q,cost,profile):
    q=q.copy()
    for j,(r,masks) in sorted(profile.items()):
        if not 1<=j<=14 or any(m<1 or m>15 for m in masks) or len(set(masks))!=len(masks):
            raise ValueError('invalid transition or mask')
        ds=depths(r,cost[:,5*j:5*j+5])
        for i,d in enumerate(ds,5*j):
            q[:,i]=project_lane(x[:,i],q[:,i-5],cost[:,i],int(d),masks)
    audit(q,profile)
    return q

def pack(h):return h[...,I,J]*S
def full(x):
    h=np.empty((*x.shape[:-1],76,76))
    h[...,I,J]=h[...,J,I]=x/S
    return h

def proj(u):return u[...,I]*u[...,J]*S

def factors(u,w):
    y=np.empty((len(w),w.shape[2],D))
    for j in range(len(w)):y[j]=w[j].T@proj(u[j])
    return y.reshape(-1,D)

def energy(y,path):
    m=np.load(path,mmap_mode='r')
    err=0.
    for t in range(0,D,160):
        delta=y[:,t:t+160].T@y
        delta-=m[t:t+160]
        err+=np.einsum('ij,ij',delta,delta)
    return float(1000*np.sqrt(err))

def snap_eval(o,y,w,rows,base,g0,grad=False):
    from scipy.optimize import linear_sum_assignment
    o=o.ravel()
    h=base-full(o@y)
    ev,v=np.linalg.eigh(h)
    idx=linear_sum_assignment(-abs(rows@v))[1]
    ev=ev[idx]
    p=proj(rows)
    err=ev@p-pack(h)
    b=w.sum(1).ravel()+o
    ell=abs(w).sum(1).ravel()
    lam=abs(ev).sum()+.25*np.sum((ell+abs(b))**2)
    gap=g0-2*np.minimum(ev,0).sum()+.5*(o@o)
    le=math.sqrt(max(0.,gap*(2*lam-gap)))
    st=dict(e1=float(np.linalg.norm(err)*1000),Lambda=float(lam),gap=float(gap),lambda_eff=le)
    if not grad:return st
    diag=y@proj(v[:,idx].T).T
    gg=o+2*diag[:,ev<0].sum(1)
    gl=-diag@np.sign(ev)+.5*(ell*np.sign(b)+b)
    return st,err,y-diag@p,gg,((lam-gap)*gg+gap*gl)/max(le,1e-20)

def snap(o,y,w,rows,base,g0,steps=4,slack=.01,allow_off_gap=True):
    """Damped equality-constrained Gauss-Newton in copy offsets (#126)."""
    args=(y,w,rows,base,g0)
    def retract(a):
        for _ in range(6):
            h=base-full(a@y)
            ev,v=np.linalg.eigh(h)
            gap=g0-2*np.minimum(ev,0).sum()+.5*(a@a)
            if abs(AIM-gap)<2e-10:break
            neg=v[:,ev<0]
            g=a+2*y@pack(neg@neg.T)
            d=(AIM-gap)*g/max(g@g,1e-24)
            a=a+d/max(1.,np.linalg.norm(d)/.35)
        return a
    z=o.ravel().copy()
    initial=snap_eval(z,*args)
    cand=retract(z)
    cs=snap_eval(cand,*args)
    if abs(cs['gap']-AIM)<1.e-8 and (cs['lambda_eff']<=initial['lambda_eff']+slack or initial['gap']<3.914898):z=cand
    limit=snap_eval(z,*args)['lambda_eff']+slack
    on_gap=not allow_off_gap or abs(snap_eval(z,*args)['gap']-AIM)<1e-8
    for _ in range(steps):
        st,err,j,g,l=snap_eval(z,*args,True)
        a=j@j.T
        a.flat[::len(z)+1]+=1.e-4
        d,u,v=np.linalg.solve(a,np.column_stack((-j@err,g,l))).T
        if on_gap:
            d=d+u*((st['gap']*-1+AIM-g@d)/max(1e-24,g@u))
        vt=v-u*(g@v)/max(1e-24,g@u) if on_gap else v
        d-=vt*max(0.,l@d+st['lambda_eff']-limit)/max(1e-24,l@vt)
        d/=max(1.,np.linalg.norm(d)/.4)
        for t in (1.,.5,.1,.02,.005):
            a=retract(z+t*d) if on_gap else z+t*d
            s=snap_eval(a,*args)
            valid=abs(s['gap']-AIM)<1e-8 if on_gap else 3.914898<s['gap']<2*s['Lambda']
            if valid and s['e1']<st['e1'] and s['lambda_eff']<=limit:
                z=a
                break
        else:break
    return z.reshape(o.shape),dict(**snap_eval(z,*args),before_snap=initial)
 
def smooth_bits(a,lib=np):
    """C1 extension of the seven binary digits, exact at every integer."""
    x=a[...,None]
    n=lib.floor(x)
    u=x-n
    t=u*u*(3-2*u)
    powers=np.array([1.,2.,4.,8.,16.,32.,64.])
    if lib is not np:powers=lib.as_tensor(powers,device=x.device,dtype=x.dtype)
    return (1-t)*(lib.floor(n/powers)%2)+t*(lib.floor((n+1)/powers)%2)

def soft_parity(x,profile,ds,lib=np):
    """Exact multilinear XOR parity on the continuous bit probabilities.
    Includes a separate bank-purity penalty for the selected rank pivots.
    """
    bits=1-2*smooth_bits(x,lib)
    value=x.sum()*0
    for j,(_,masks) in profile.items():
        transition=bits[:,5*j-5:5*j]*bits[:,5*j:5*j+5]
        for m in masks:
            sub=[i for i in range(16) if i&m==i]
            count=(len(x)+15-m)//16
            if count:
                checks=transition[:count*16:16]
                for i in sub[1:]:checks=checks*transition[i:i+count*16:16]
                value=value+(.5*(1-checks)).sum()
        for lane,d in enumerate(ds[j]):
            # Cost of equality of each selected bit to the bank leader.
            for off in range(1,16):
                a=transition[off::16,lane,:d]
                value=value+(.5*(1-a*transition[::16,lane,:d][:len(a)])).sum()
    return value

def parse_profile(spec,order,rank,level):
    if spec:
        raw=json.loads(spec)
        p={}
        for k,item in raw.items():
            r,l=item
            p[int(k)]=(int(r),tuple(l) if isinstance(l,list) else MASKS[int(l)])
    else:p={int(j):(rank,MASKS[level]) for j in order.split(',')}
    for k,(r,m) in p.items():
        if not 1<=k<=14 or r not in (12,14,16,20) or len(set(m))!=len(m) or any(type(i)!=int or not 1<=i<=15 for i in m):
            raise ValueError('bad profile')
    if not p:raise ValueError('empty profile')
    return p

def atomic(path,**values):
    t=path.with_suffix('.partial.npz')
    np.savez(t,**values)
    t.replace(path)

def mirror(path,dest):
    if not dest:return
    dest.mkdir(parents=True,exist_ok=True)
    for f in sorted(path.iterdir(),key=lambda f:f.name=='progress.npz'):
        if f.is_file() and '.partial' not in f.name and f.suffix in ('.npz','.json','.npy'):
            target=dest/f.name
            if target.exists() and sha(target)==sha(f):continue
            tmp=dest/(f.name+'.partial')
            shutil.copyfile(f,tmp)
            if sha(tmp)!=sha(f):raise IOError('mirror mismatch')
            tmp.replace(target)

def input_arrays(source,tree,ctx):
    with np.load(source,allow_pickle=False) as f:
        candidate='angle_words' in f
        e=validate(f['tree_edges' if candidate else 'edges'])
        if tree and tree.exists() and not np.array_equal(e,np.load(tree)):raise ValueError('tree mismatch')
        if int(f['brot' if candidate else 'bits'])!=7:raise ValueError('requires seven-bit input')
        if candidate:
            w=f['W'].astype(float)
            o=f['H2_I'].astype(float)-w.sum(1)
            q=f['angle_words']
            if q.dtype!=np.uint8 or q.shape!=(76+w.shape[0]*w.shape[1],75) or q.max()>127:
                raise ValueError('bad table')
            x=q.astype(float)
            car=carrier(q[:,:5])
            if not np.array_equal(carrier(q),np.tile(car,(1,15))):raise ValueError('carrier must repeat across batches')
            if not np.allclose(decode(x[76:],e).reshape(*w.shape[:2],76),f['U'],atol=1.e-12,rtol=0.):
                raise ValueError('decoded U mismatch')
        else:
            w=f['w'].astype(float)
            a=f['theta'].reshape(-1,75).astype(float)/STEP
            if f['frozen'].size!=a.size:raise ValueError('bad fine4 checkpoint')
            c=np.asarray(f['carrier'],dtype='u1').reshape(len(a),5)
            if np.any(c>1):raise ValueError('bad carrier')
            car=np.vstack((np.zeros((76,5),'u1'),c))
            car[64:76]=c[0]
            y=factors(decode(a,e).reshape(*w.shape[:2],76),w)
            o=-(y@ctx['d']).reshape(len(w),-1)
            eig=np.linalg.eigh(ctx['base']-full(o.ravel()@y))[1].T
            x=np.vstack((encode(eig,e,car[:76])[0],a))
    if not np.all(car==car[np.arange(len(car))//16*16]):
        raise ValueError('carrier varies in bank')
    if x.shape!=(76+np.prod(w.shape[:2]),75) or o.shape!=(len(w),w.shape[2]) or not all(np.isfinite(a).all() for a in (x,w,o)):
        raise ValueError('bad dimensions or values')
    return x,e,w,o,car

def gpu_solve(t,M,x,e,w,car,profile,niter,save,start=0):
    """Whitened full-objective LBFGS, parity continuation and discrete PSD sweeps."""
    cast=lambda a:t.as_tensor(a,device=M.device,dtype=M.dtype)
    i,j=t.tril_indices(76,76,device=M.device)
    scale=cast(S)
    def forward(a):
        u=[None]*76
        u[0]=t.ones_like(a[:,0])
        sn,cs=t.sin(a*STEP),t.cos(a*STEP)
        for k,(p,c) in enumerate(e):
            u[c]=u[p]*sn[:,k]
            u[p]=u[p]*cs[:,k]
        y=t.stack(u,dim=1).reshape(*w.shape[:2],76)
        return y[...,i]*y[...,j]*scale
    def prices(a,b):
        u=decode(a,e)
        _,mass=encode(u,e,car)
        us=u[76:].reshape(*b.shape[:2],76)
        gg=b.transpose(0,2,1)@((us@us.transpose(0,2,1))**2)@b
        mass[76:]*=(4*((b@gg)*b).sum(2)).reshape(-1,1)
        return mass.clip(1.e-14)
    def numpy(a):return a.detach().cpu().numpy()
    m=prices(x,w)
    ds={j:depths(r,m[:,5*j:5*j+5]).tolist() for j,(r,_) in profile.items()}
    center=cast(car[:,np.arange(75)%5].astype(float)*64)
    xx=cast((x-center.cpu().numpy()+64)%128-64)
    ww=cast(w)
    # Small deterministic displacement avoids the stationary integer grid.
    if not start:xx=xx+.035*t.sin(t.arange(xx.numel(),device=M.device,dtype=M.dtype).view_as(xx))
    for it in range(start,niter,20):
        local=cast(prices(numpy(xx+center),numpy(ww)))
        sx=(local+.001*local.mean()).rsqrt().clamp_max(2.e4)
        sw=1/(ww.square().sum(1,keepdim=True)+.001).sqrt()
        a=t.zeros_like(xx,requires_grad=True)
        b=t.zeros_like(ww,requires_grad=True)
        opt=t.optim.LBFGS([a,b],lr=.5,max_iter=min(20,niter-it),history_size=12,
            line_search_fn='strong_wolfe',tolerance_change=1.e-16,tolerance_grad=1.e-12)
        rate=10.**(-9+5*(it+1)/max(1,niter))
        def closure():
            opt.zero_grad()
            v=(xx+a*sx).clamp(-32,31)+center
            p=forward(v[76:])
            z=((ww+b*sw).mT@p).flatten(0,1)
            delta=t.addmm(M,z.T,z,beta=-1.)
            loss=delta.square().sum()+rate*(soft_parity(v,profile,ds,t)+.1*t.sin(math.pi*v).square().sum())
            if not t.isfinite(loss):raise FloatingPointError('nonfinite objective')
            loss.backward()
            return loss
        opt.step(closure)
        xx=(xx+a.detach()*sx).clamp(-32,31)
        ww=ww+b.detach()*sw
        save(min(it+20,niter),numpy(xx+center),numpy(ww))
    x=numpy(xx+center)
    m=prices(x,numpy(ww))
    q=project(x,words(x,car),m,profile)
    p=forward(cast(q[76:]))
    eye=t.eye(w.shape[1],device=M.device,dtype=M.dtype)
    L=t.linalg.cholesky(p@p.mT+eye*1e-12)
    z=t.linalg.solve_triangular(L,p,upper=False)
    target=(z@M)@z.mT
    corr=z[:,None]@z[None].mT
    v=L.mT@ww
    ref=v.clone()
    h=corr@v
    for _ in range(12):
        for k in range(len(w)):
            a=h[k].transpose(0,1).flatten(1)
            eig,basis=t.linalg.eigh(target[k]+v[k]@v[k].T-a@a.T)
            v[k]=basis[:,-w.shape[2]:]*eig[-w.shape[2]:].clamp_min(0).sqrt()
            h[:,k]=corr[:,k]@v[k]
    left,_,right=t.linalg.svd(v.mT@ref,full_matrices=False)
    ww=t.linalg.solve_triangular(L.mT,v@(left@right),upper=True)
    return q,numpy(ww)


def raw(path,kit):
    # The unmodified N^4 replay belongs on the Colab host.
    sys.path.insert(0,str(kit))
    from dfthcsos.scoreinfra import reference as ref,dfthc_math as dm
    pins=json.loads((kit/'raw_replay.json').read_text())['inputs']
    for k,item in dict(FCIDUMP=ref.PACKAGED_FCIDUMP,shifts=ref.PACKAGED_FIXED_SHIFTS,checker=dm.__file__,parser=ref.__file__).items():
        if sha(item)!=pins[k]:raise ValueError('bad replay digest '+k)
    f=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(f['Hsym_lower'],76).astype(float)
    beta=float(f['H1_I'])-.5*np.trace(s)
    data=ref.load_reference(ref.check_fcidump())
    with np.load(path,allow_pickle=False) as z:
        w=z['W']
        out=dm.evaluate_dfthc_angle_words(z['angle_words'],w,z['H2_I']-w.sum(1),s,beta,data,
                brot=7,tree_edges=z['tree_edges'],energy_upper=ref.UPPER_ENERGY)
    return dict(pass_chem=bool(out['gap_in_domain'] and out['E_gap']>3.914898 and out['Lambda']>49 and
          max(out['error_1'],out['error_2'])<=.020),metrics={k:float(v) if math.isfinite(v) else None for k,v in out.items()},digest=sha(path))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path,help='turbo run folder or candidate.npz / state.npz')
    cli.add_argument('--kit',type=Path,default=Path(__file__).resolve().parent)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--mirror',type=Path,help='optional pre-mounted filesystem destination')
    cli.add_argument('--mirror-seconds',type=float,default=600.)
    cli.add_argument('--order',default='14,12,10,8,6,4,2,13,11,9,7,5,3,1')
    cli.add_argument('--rank',type=int,default=16)
    cli.add_argument('--level',type=int,default=10)
    cli.add_argument('--profile',help='ordered JSON object, e.g. {"14":[16,10],"11":[12,[9,11,13]]}')
    cli.add_argument('--cascade',default='1,2,4,6,8,10,12,14')
    cli.add_argument('--iters',type=int,default=400)
    cli.add_argument('--snap-steps',type=int,default=30)
    cli.add_argument('--stop-e2',type=float,default=25.,help='mHa stop threshold. Use inf for an unrestricted cascade')
    args=cli.parse_args()
    import time
    p=parse_profile(args.profile,args.order,args.rank,args.level)
    stages=[int(k) for k in args.cascade.split(',') if int(k)<=len(p)]
    if not stages or stages!=sorted(set(stages)) or min(stages)<1 or min(args.iters,args.snap_steps)<0:
        cli.error('invalid cascade or iteration count')
    src=args.input.resolve()
    if src.is_dir():src=src/('candidate.npz' if (src/'candidate.npz').exists() else 'state.npz')
    kit=args.kit.resolve()
    out=args.out.resolve()
    if out==src.parent or out==kit or (args.mirror and args.mirror.resolve() in (kit,out,src.parent)):
        cli.error('use a separate job output and mirror directory')
    out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(kit))
    from dfthcsos.scoreinfra import reference as ref
    fixed=ref.load_fixed_shifts()
    mp=kit/'M.npy'
    pins=json.loads((kit/'inputs.json').read_text())
    if sha(mp)!=pins['packed_sha256'] or sha(kit/'context.npz')!=pins['context_sha256']:
        raise ValueError('packed target or context digest mismatch')
    key=hashlib.sha256(json.dumps([sha(src),sha(__file__),pins['packed_sha256'],list(p.items()),stages,args.iters,args.snap_steps]).encode()).hexdigest()
    with np.load(kit/'context.npz',allow_pickle=False) as ctx:
        x,e,w,o,car=input_arrays(src,src.parent/'tree.npy',ctx)
        base,g0=ctx['base'],float(ctx['g0'])
    progress=out/'progress.npz'
    index=iteration=0
    if progress.exists():
        with np.load(progress,allow_pickle=False) as z:
            if str(z['key'])!=key:raise ValueError('resume configuration differs')
            index,iteration=int(z['index']),int(z['iteration'])
            x,w,o=z['x'],z['w'],z['o']
            if bool(z['stopped']) and float(z['e2'])>args.stop_e2:
                print('Already stopped by e2 guard',flush=True)
                return
    elif any(out.iterdir()):raise ValueError('output directory already contains unrelated files')
    if index==len(stages):return
    import torch as t
    if not t.cuda.is_available():raise RuntimeError('A100 Colab job only. Use test_follow_sub200m_cpu.py for CPU tests.')
    M=t.tensor(np.load(mp,mmap_mode='r'),device='cuda',dtype=t.float64)
    last=time.monotonic()
    def save(it,a,b,done=False,err=0.):
        nonlocal last
        atomic(progress,key=key,index=index+int(done),iteration=it,x=a,w=b,o=o,stopped=err>args.stop_e2,e2=err)
        if done or time.monotonic()-last>=args.mirror_seconds:
            mirror(out,args.mirror)
            last=time.monotonic()
    for index in range(index,len(stages)):
        k=stages[index]
        profile=dict(list(p.items())[:k])
        save(iteration,x,w)
        q,w=gpu_solve(t,M,x,e,w,car,profile,args.iters,save,iteration)
        iteration=0
        check=audit(q,profile)
        x=q.astype(float)
        u=decode(x,e)
        u2=u[76:].reshape(*w.shape[:2],76)
        y=factors(u2,w)
        o,info=snap(o,y,w,u[:76],base,g0,args.snap_steps)
        path=out/f'follower_{k:02}.npz'
        atomic(path,angle_words=q,tree_edges=e,brot=np.int64(7),U=u2,W=w,H2_I=o+w.sum(1),**fixed)
        report=raw(path,kit)
        report.update(k=k,offset=info,audit=check,source=sha(src),key=key)
        tmp=path.with_suffix('.partial.json')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
        tmp.replace(path.with_suffix('.json'))
        print(json.dumps(report),flush=True)
        e2=report['metrics']['error_2']*1000
        save(0,x,w,True,e2)
        if e2>args.stop_e2:break
if __name__=='__main__':main()
