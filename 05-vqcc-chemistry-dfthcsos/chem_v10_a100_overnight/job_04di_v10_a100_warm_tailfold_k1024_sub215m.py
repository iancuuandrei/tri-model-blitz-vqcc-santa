# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #165, job 04de v2. Modified from #163/04de and Apache-2.0 #146.
One Colab A100 wave. Requires the standard v9 data and official dfthcsos
package, NumPy/SciPy and, on A100 only, PyTorch. No private helper imports.
FP32 optimization, FP64 residual checks, chemistry initialization and replay.
Run --smoke --cpu locally. Every submitted candidate uses one tied dictionary.
"""
from __future__ import annotations
import os,sys,atexit,ctypes as ct,argparse,hashlib,math,json,time
from pathlib import Path
assert __debug__
import concurrent.futures,shutil,subprocess,threading,traceback
SCRIPT=Path(__file__).resolve()
COLAB=Path('/content/titan_7bbe6381f300/colab_v9_sub200m')
DRIVE=Path('/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m/checkpoints/7bbe6381f300')
ROOT=COLAB if COLAB.is_dir() and '--smoke' not in sys.argv else SCRIPT.parent
JOB='V10_job04di_warm_tailfold_k1024_sub215m'
WAVES=(
    ('K1024_9_127_48','K1024_11_95_37','K1024_12_95_34'),
    ('K1024_13_95_31','K1024_11_111_39','K1024_15_95_27'),
)
TASKS=sum(WAVES,())
PREVIOUS=('V10_seeds','V10_job04dd_planted_purehigh_sub235m',
          'V10_job04df_v9lock_repaired_gentle_m24',
          'V10_job04db_strict_fp32_sub243m','V10_job04e_prefix_relax_l12_sub235m',
          'V10_job04c_deep_b111_b127_b95','V10_job04b_b95_b111_sota_killer','A')
WARM_SECONDS,PINNED_SECONDS,LOCK_SECONDS=300,2100,1000
def budgets(K):
    # All 6 K=1024 layouts have ZERO H1 collisions and tail-protecting masks.
    return (2700,300)
GATE,AIM=20.5,3.914906
ETAS=(1.2e-6,3e-7,1e-7)
os.environ.update(TITAN_TF32='0',NVIDIA_TF32_OVERRIDE='0',TORCH_ALLOW_TF32_CUBLAS_OVERRIDE='0')
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
CPU='--cpu' in sys.argv or '--smoke' in sys.argv
if CPU:
    os.environ['CUDA_VISIBLE_DEVICES']=''
    class NoGpu:
        def find_spec(self,name,*args):
            if name.split('.')[0] in ('torch','cupy','cuda'):raise ImportError(name)
    sys.meta_path.insert(0,NoGpu())
if os.name=='nt':
    if not CPU:raise SystemExit('Use --smoke --cpu on Windows')
    k32=ct.windll.kernel32;proc=ct.c_void_p(-1)
    if not k32.SetProcessWorkingSetSizeEx(proc,ct.c_size_t(1048576),ct.c_size_t(185000000),4):raise ct.WinError()
    def memory():
        lo,hi,flag=ct.c_size_t(),ct.c_size_t(),ct.c_ulong()
        assert k32.GetProcessWorkingSetSizeEx(proc,ct.byref(lo),ct.byref(hi),ct.byref(flag))
        assert flag.value&4 and hi.value<=185000000
        buf=(ct.c_size_t*11)()
        assert ct.windll.psapi.GetProcessMemoryInfo(proc,buf,ct.sizeof(buf))
        assert buf[1]<=220000000 and not {'torch','cupy','cuda'}.intersection(sys.modules)
        return dict(pid=os.getpid(),argv=sys.argv,cap_requested=185000000,cap_effective=hi.value,peak_rss_bytes=buf[1],torch_imported=False,cuda_imported=False,cupy_imported=False,threads=1)
    def finish():
        (ROOT/'logs').mkdir(exist_ok=True)
        with (ROOT/'logs/peak.jsonl').open('a') as f:print(json.dumps(memory()),file=f)
    atexit.register(finish)
    memory()
    (ROOT/'logs').mkdir(exist_ok=True)
    os.environ["TEMP"]=os.environ["TMP"]=str(ROOT/"logs")
else:
    def memory():
        import resource
        return dict(peak_rss_bytes=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch_imported='torch' in sys.modules)
import numpy as np
BETA=3e-7
STEP=math.pi/64
M_SHA='2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e'
FCI_SHA='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,**data):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:np.savez(f,**data)
    tmp.replace(path)
def dump(path,d):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(path)
TAIL_MASKS={
    1219:899,   # K1024_9_127_48  (hi=195, fmin=768, protects core r<5/9, warm 12.48 mHa!)
    1121:929,   # K1024_11_95_37  (hi= 97, fmin=896, protects core r<8/11, 238.3M DENSE!)
    1216:896,   # K1024_12_95_34  (hi=192, fmin=768, protects core r<7/12, 238.4M DENSE!)
    1311:929,   # K1024_13_95_31  (hi=287, fmin=672, protects core r<6/13, 237.7M DENSE!)
    1297:959,   # K1024_11_111_39 (hi=273, fmin=687, protects core r<5/11, warm 13.21 mHa!)
    1501:929,   # K1024_15_95_27  (hi=477, fmin=512, protects core r<4/15, warm 13.16 mHa!)
}
GL_OPS={
    (1024,A):tuple((10,i) for i in reversed(range(10)) if (m>>i)&1)
    for A,m in TAIL_MASKS.items()
}
def gl_ops(K,A):
    return GL_OPS[K,A]
def address(K,A):
    ops=gl_ops(K,A)
    a=np.arange(A,dtype=np.int64)
    for j,i in ops:a^=((a>>j)&1)<<i
    ids=a&(K-1)
    assert ids.max()<K and len(set(ids[:76]))==76
    return ids
def counts(n):
    mid=max(500,int(round(.18*n)))
    schedule=np.rint(np.r_[np.geomspace(12,mid,310),np.geomspace(mid+1,n,190)]).astype(int)
    for i in range(1,len(schedule)):schedule[i]=max(schedule[i-1]+1,schedule[i])
    assert schedule[309]==mid and len(schedule)==500 and schedule[-1]==n and min(np.diff(schedule))>0
    return schedule
def decode(q,edges):
    u=np.zeros((len(q),76));u[:,0]=1.
    for j,(a,b) in enumerate(edges):
        angle=q[:,j]*STEP
        u[:,b]=u[:,a]*np.sin(angle);u[:,a]*=np.cos(angle)
    return u
def chart(u,edges,car):
    # Reverse merges choose a sign on each incoming wire. A row sign leaves uu^T unchanged.
    v=u.astype(float).copy();t=np.zeros((len(v),75))
    for j in reversed(range(75)):
        a,b=edges[j];s=np.where(v[:,a]<0,-1.,1.)
        angle=np.arctan2(s*v[:,b],abs(v[:,a]))/STEP
        flip=angle>=31.5
        mid=car[:,j%5].astype(int)
        t[:,j]=angle-64*flip+64*mid
        v[:,a]=np.hypot(v[:,a],v[:,b])*s*np.where(flip,-1.,1.)*(1-2*mid)
    return t
def canonical(q,edges):
    rng=np.random.default_rng(len(q)+160)
    car=rng.integers(2,size=((len(q)+15)//16,5),dtype='u1')[np.arange(len(q))>>4]
    orig=decode(q,edges)
    z=(np.rint(chart(orig,edges,car)).astype(int)%128).astype('u1')
    assert np.max(abs(abs(np.sum(orig*decode(z,edges),axis=1))-1))<2e-12
    assert np.array_equal(((z>>5)^(z>>6))&1,car[:,np.arange(75)%5])
    return z
class Model:
    """Shared ndarray/CUDA analytic Jacobian. Every occurrence contributes to the same dictionary gradient."""
    def __init__(self,xp,edge,d,W,ix,M,cpu=False):
        self.xp=xp;self.cpu=cpu;self.shape=W.shape
        self.n=d.shape[1];self.k=len(d);self.nth=self.k*(self.n-1)
        self.M=M
        self.ix=self.index(ix.reshape(-1))
        i,j=np.tril_indices(self.n);self.i=self.index(i);self.j=self.index(j)
        self.s=self.array(np.where(i==j,1.,np.sqrt(2.)))
        self.width=len(i)
        self.levels=[]
        lvl=np.zeros(self.n,int)
        for t,(a,b) in enumerate(edge):
            z=lvl[a];lvl[a]=lvl[b]=z+1
            if len(self.levels)<=z:self.levels.append([])
            self.levels[z].append((t,a,b))
        self.levels=[tuple(self.index(v) for v in np.asarray(level).T) for level in self.levels]
        self.active=self.array(np.ones((self.k,self.n-1)))
        self.guide=self.active*0
        self.pinned=0
        self.beta=BETA
    def index(self,a):
        return np.asarray(a,dtype='i8') if self.cpu else self.xp.as_tensor(a,device='cuda',dtype=self.xp.long)
    def array(self,a):
        return np.asarray(a,dtype='f4') if self.cpu else self.xp.as_tensor(a,device='cuda',dtype=self.xp.float32)
    def host(self,a):return a.copy() if self.cpu else a.detach().cpu().numpy()
    def copy(self,a):return a.copy() if self.cpu else a.clone()
    def join(self,a,b):
        cat=np.concatenate if self.cpu else self.xp.cat
        return cat((a.reshape(-1),b.reshape(-1)))
    def split(self,x):return x[:self.nth].reshape(self.k,-1),x[self.nth:].reshape(self.shape)
    def scatter(self,a):
        z=self.xp.zeros_like(a[:1]).repeat(self.k,axis=0) if self.cpu else a.new_zeros((self.k,a.shape[-1]))
        if self.cpu:np.add.at(z,self.ix,a)
        else:z.scatter_add_(0,self.ix[:,None].expand_as(a),a)
        return z
    def forward(self,th):
        xp=self.xp
        u=self.array(np.zeros((self.k,self.n))) if self.cpu else th.new_zeros((self.k,self.n))
        u[:,0]=1
        amp=xp.zeros_like(th);c=xp.cos(th);s=xp.sin(th)
        for t,a,b in self.levels:
            v=u[:,a];amp[:,t]=v
            u[:,a]=v*c[:,t];u[:,b]=v*s[:,t]
        return u,amp,c,s
    def state(self,x):
        th,w=self.split(x)
        d,amp,c,s=self.forward(th)
        z=d[:,self.i]*d[:,self.j]*self.s
        p=z[self.ix].reshape(self.shape[0],self.shape[1],self.width)
        y=(w.swapaxes(-1,-2)@p).reshape(-1,self.width)
        return th,w,d,amp,c,s,p,y
    def jvp(self,st,v):
        _,w,d,amp,c,s,p,y=st
        dt,dw=self.split(v);dt=dt*self.active
        du=self.xp.zeros_like(d)
        for t,a,b in self.levels:
            g=du[:,a];z=amp[:,t]*dt[:,t]
            du[:,a]=g*c[:,t]-z*s[:,t];du[:,b]=g*s[:,t]+z*c[:,t]
        dp=((du[:,self.i]*d[:,self.j]+d[:,self.i]*du[:,self.j])*self.s)[self.ix].reshape(p.shape)
        return (dw.swapaxes(-1,-2)@p+w.swapaxes(-1,-2)@dp).reshape(y.shape)
    def adjoint(self,st,g):
        th,w,d,amp,c,s,p,y=st
        a=g.reshape(self.shape[0],self.shape[2],self.width)
        gw=p@a.swapaxes(-1,-2)
        f=self.scatter((w@a).reshape(-1,self.width))/self.s
        matrix=np.empty((self.k,self.n,self.n),'f4') if self.cpu else w.new_empty((self.k,self.n,self.n))
        matrix[:,self.i,self.j]=f;matrix[:,self.j,self.i]=f
        gd=2*(matrix@d[:,:,None])[:,:,0]
        gt=self.xp.zeros_like(th)
        for t,a,b in reversed(self.levels):
            x=gd[:,a];z=gd[:,b]
            gt[:,t]=amp[:,t]*(c[:,t]*z-s[:,t]*x)
            gd[:,a]=c[:,t]*x+s[:,t]*z
        return self.join(gt*self.active,gw)
    def d64(self,z):
        return z.astype(np.float64,copy=False) if self.cpu else z.double()
    def clipmin(self,z,a):
        return np.maximum(z,a) if self.cpu else z.clamp_min(a)
    def fg(self,x):
        st=self.state(x);th,w,*_,y=st
        # Form BOTH sides in double before subtraction. M=None only for the
        # zero-target smoke, where the smaller Gram gives the identical norm.
        Y=self.d64(y)
        if self.M is None:
            assert self.cpu
            E=Y@Y.T
            gy=E@Y
        else:
            E=Y.T@Y
            E-=self.M
            gy=Y@E
        g=self.adjoint(st,self.array(gy))
        gt,gw=self.split(g)
        soft=self.xp.sqrt(w*w+1e-8);norm=soft.sum(1);m=w.sum(1)
        gw+=self.beta*(norm[:,None,:]*w/soft-m[:,None,:])
        W=self.d64(w)
        a=self.xp.sqrt(W*W+1e-8).sum(1)
        val=.25*(E*E).sum()+.5*self.beta*((a+W.sum(1))*(a-W.sum(1))).sum()
        val+=(self.guide*self.xp.sin(64*self.d64(th))**2).sum()/4096
        gt+=self.guide*self.xp.sin(128*th)/64*self.active
        return float(val),g,st
    def grams(self,st):
        _,w,d,amp,*_=st
        u=d[self.ix].reshape(*self.shape[:2],self.n)
        ov=u@u.swapaxes(-1,-2)
        K=ov**2
        G=w.swapaxes(-1,-2)@K@w
        G=(G+G.swapaxes(-1,-2))*.5
        mass=self.clipmin((w*(w@G)).sum(-1),0)
        return u,ov,K,G,mass
    def eye(self,n):
        return np.eye(n,dtype='f4') if self.cpu else self.xp.eye(n,device=self.M.device,dtype=self.xp.float32)
    def metric(self,st,diagonal=False):
        # SPD on active coordinates. Pinned coordinates always stay zero.
        _,w,d,amp,*_=st
        _,_,K,G,mass=self.grams(st)
        h=2*self.scatter(mass.reshape(-1,1))*amp**2
        dg=G.diagonal(axis1=1,axis2=2) if self.cpu else G.diagonal(dim1=1,dim2=2)
        base=dg[:,None,:]+.00065
        if not diagonal:
            def inv(a,ridge):
                L=self.xp.linalg.cholesky(a+ridge*self.eye(a.shape[1]))
                if self.cpu:
                    T=np.linalg.inv(L)
                    return T.swapaxes(-1,-2)@T
                return self.xp.cholesky_inverse(L)
            left,right=inv(K,.002),inv(G,.00065)
        def apply(v):
            dt,dw=self.split(v)
            return self.join(self.active*dt/(h+1e-8),dw/base if diagonal else left@dw@right)
        # Use the same LM system for both preconditioners.
        damping=self.join(h+1e-8,self.xp.ones_like(w)*base)
        return apply,damping
    def regularizer(self,st,clamp=True):
        th,w=st[:2]
        s=self.xp.sqrt(w*w+1e-8)
        d=w/s
        curv=s.sum(1)[:,None,:]*1e-8/(s*s*s)
        angle=2*self.guide*self.xp.cos(128*th)*self.active
        if clamp:angle=self.clipmin(angle,0)
        def hv(v):
            dt,dw=self.split(v)
            # Exact smooth beta Hessian, including both rank-one terms.
            return self.join(angle*dt,self.beta*(curv*dw+d*(d*dw).sum(1)[:,None,:]-dw.sum(1)[:,None,:]))
        return hv
    def normal(self,st,damping,mu):
        y=st[-1];yy=y@y.T
        penalty=self.regularizer(st)
        # The sole negative W term is -beta 11'. Shift by beta*B I
        # and retain strictly positive LM damping also on flat directions.
        ridge=mu*damping
        self.split(ridge)[1][:]+=self.beta*self.shape[1]
        def hv(v):
            dy=self.jvp(st,v)
            return self.adjoint(st,(y@dy.T)@y+yy@dy)+penalty(v)+ridge*v
        return hv
    def pcg(self,g,hv,pre,cg,tol=1.e-5):
        r=-g;z=pre(r);v=self.copy(z);rho=r@z;h=0*g
        limit=max(1e-26,tol*tol*float(g@g))
        steps=0
        for _ in range(cg):
            Hv=hv(v)
            den=float(v@Hv)
            if not math.isfinite(den) or den<=1e-30:break
            eta=rho/den;h+=eta*v;r-=eta*Hv
            steps+=1
            if float(r@r)<=limit:break
            z=pre(r);nr=r@z
            v=z+nr/rho*v;rho=nr
        return h,steps
    def lm(self,x,cg=18,mu=.003):
        f,g,st=self.fg(x)
        pre,damping=self.metric(st)
        h,_=self.pcg(g,self.normal(st,damping,mu),pre,cg)
        for k in range(10):
            q=x+(2.**-k)*h
            if self.fg(q)[0]<f:return q
        return x

    def lbfgs(self,x,n,deadline=math.inf,diagonal=False,trace=None):
        f,g,st=self.fg(x);pre,_=self.metric(st,diagonal);history=[]
        for _ in range(n):
            if time.monotonic()>=deadline:break
            v=self.copy(g);alphas=[]
            for a,b,ab in reversed(history):
                alpha=(a@v)/ab;alphas.append(alpha);v-=alpha*b
            v=pre(v)
            for a,b,ab in history:v+=a*(alphas.pop()-(b@v)/ab)
            slope=float(g@v)
            if not math.isfinite(slope) or slope<=0:
                v=pre(g);history=[];slope=float(g@v)
                if not math.isfinite(slope) or slope<=0:break
            for k in range(16):
                q=x-(2.**-k)*v;fn,gn,_=self.fg(q)
                if fn<f-.0001*(2.**-k)*slope:break
            else:break
            a=q-x;b=gn-g;ab=a@b
            if float(ab)>1e-19:history=(history+[(a,b,ab)])[-12:]
            x,f,g=q,fn,gn
            if trace is not None:trace.append(float(np.linalg.norm(g)))
        return x
    def pin(self,x,ids,q):
        assert self.pinned==0 and q.shape==(76,75) and len(set(ids))==76
        rows=self.index(ids)
        self.split(x)[0][rows]=self.array(q.astype(float)*STEP)
        self.active[rows]=0
        self.pinned=q.size
        self.hrows=rows
        self.hangles=self.copy(self.split(x)[0][rows])
        self.hvectors=self.copy(self.forward(self.split(x)[0])[0][rows])
        self.check_pin(x)
    def check_pin(self,x):
        if not self.pinned:return
        assert not bool(self.active[self.hrows].any())
        th=self.split(x)[0]
        for cur,ref in [(th[self.hrows],self.hangles),(self.forward(th)[0][self.hrows],self.hvectors)]:
            if self.cpu:assert cur.tobytes()==ref.tobytes()
            else:assert self.xp.equal(cur.view(self.xp.int32),ref.view(self.xp.int32))
    def schur(self,st):
        """Per-group Schur diagonal in the H2 GN metric, summed over uses.
        Eliminate the span of every local W block. Cross-group normal
        couplings are omitted, so this is not the global inverse diagonal.
        """
        _,w,d,amp,c,s,*_=st
        u,ov,K,G,mass=self.grams(st)
        r,b,_=self.shape
        # Simultaneously differentiate every tree rotation on used slots.
        ix=self.ix
        if self.cpu:
            used,back=np.unique(ix,return_inverse=True)
            c,s,amp=c[used],s[used],amp[used]
        else:back=ix
        jac=amp[:,:,None]*self.eye(self.n-1)[None,:,:]
        du=(np.zeros((len(amp),self.n,self.n-1),'f4') if self.cpu else
            w.new_zeros((len(amp),self.n,self.n-1)))
        for t,a,bits in self.levels:
            v=du[:,a,:];z=jac[:,t,:]
            du[:,a,:]=v*c[:,t,None]-z*s[:,t,None]
            du[:,bits,:]=v*s[:,t,None]+z*c[:,t,None]
        # dP_iÂ·P_j = 2 (u_iÂ·u_j)(du_iÂ·u_j).  Project dP off span(P).
        J=du[back].swapaxes(-1,-2).reshape(r,b*(self.n-1),self.n)
        cross=(J@u.swapaxes(1,2)).reshape(r,b,self.n-1,b)
        cross*=2*ov[:,:,None,:]
        L=self.xp.linalg.cholesky(K+1.e-5*self.eye(b))
        rhs=cross.reshape(r,-1,b).swapaxes(1,2)
        proj=(np.linalg.solve(L,rhs) if self.cpu else self.xp.linalg.solve_triangular(L,rhs,upper=False))
        removed=(proj*proj).sum(1).reshape(r,b,self.n-1)
        J=J.reshape(r,b,self.n-1,self.n)
        norm=2*((J*J).sum(-1)*(u*u).sum(-1)[:,:,None]+(J*u[:,:,None,:]).sum(-1)**2)
        local=mass[:,:,None]*self.clipmin(norm-removed,0)
        return self.scatter(local.reshape(-1,self.n-1))
    def grid_choice(self,th,g,h):
        v=th/STEP
        lo=self.xp.floor(v);hi=self.xp.ceil(v)
        def cost(q):
            delta=q*STEP-th
            return delta*(g+.5*h*delta)
        return self.xp.where(cost(hi)<cost(lo),hi,lo)
    def freeze(self,x,target):
        _,grad,st=self.fg(x)
        th=st[0]
        # The guide is a continuation device. Price projection by the
        # physical objective, without the temporary guide gradient.
        g=self.split(grad)[0]-self.guide*self.xp.sin(128*th)/64*self.active
        h=self.schur(st)
        q=self.grid_choice(th,g,h)
        dist=abs(th/STEP-q)
        prio=h*self.clipmin(1.025-2*dist,.005)**.67
        n=target+self.pinned-int((1-self.active).sum())
        assert 0<n<=int(self.active.sum())
        if self.cpu:
            prio=np.where(self.active>0,prio,-1)
            take=np.argpartition(-prio.ravel(),n-1)[:n];cut=max(float(prio.ravel()[take].min()),1e-20)
        else:
            vals,take=self.xp.topk(prio.masked_fill(self.active==0,-1).reshape(-1),n,sorted=False)
            cut=vals.min().clamp_min(1e-20)
        th.reshape(-1)[take]=(q.reshape(-1)[take]%128)*STEP
        self.active.reshape(-1)[take]=0
        rate=min(.078,max(.00045,.004*(target/(self.nth-self.pinned)/.02)**.74))
        self.guide=rate*h*(h/(h+cut))**3*self.active
    def unlock(self,x):
        self.check_pin(x)
        assert self.pinned and not bool(self.active.any())
        self.active[:]=1
        self.active[self.hrows]=0
        self.guide*=0
        _,g,st=self.fg(x)
        h=self.schur(st)
        gt=self.split(g)[0]
        # Predicted gain of a bounded continuous correction around the grid.
        step=self.xp.minimum(abs(gt)/(h+1e-12),self.xp.ones_like(h)*STEP)
        gain=step*(abs(gt)-.5*h*step)
        n=round(.15*(self.nth-self.pinned))
        if self.cpu:
            take=np.argpartition(-np.where(self.active>0,gain,-1).ravel(),n-1)[:n]
        else:
            take=self.xp.topk(gain.masked_fill(self.active==0,-1).reshape(-1),n,sorted=False).indices
        self.active[:]=0
        self.active.reshape(-1)[take]=1
        self.check_pin(x)
        return n

def relock(model,x,short=False):
    first=model.copy(x)
    f0=model.fg(first)[0]
    n=model.unlock(x)
    x=model.lbfgs(x,3 if short else 120)
    x=model.lm(x,cg=4 if short else 64,mu=.0004)
    total=model.nth-model.pinned
    steps=3 if short else 32
    for target in np.linspace(total-n,total,steps+1,dtype=int)[1:]:
        model.freeze(x,int(target))
        x=model.lbfgs(x,2 if short else 18)
        model.check_pin(x)
    assert not bool(model.active.any())
    f1=model.fg(x)[0]
    return (x if f1<f0 else first),dict(unlocked=n,stages=steps,initial=f0,trial=f1,accepted=f1<f0)



# ---- Portable FeMoCo chemistry adapted from #146 (Apache-2.0) ----
# Modified for #113 portable execution. Adapted by #106 from #101 physics,
# weights94, fit96. Modified 2026 by V7-APEX contributors.
# Copyright 2026 V2-APEX contributors
# V4-APEX numerical kernels through Astra72, adapted by V5 for raw CPU replay.
# Modified #92, math and symbolic replay excerpts. Changes #82, #85, #92.
import types
N=76
I,J=np.tril_indices(N)
D=len(I)
SC=SCALE=sc=np.sqrt(1.+(I!=J))
def configure_physics():
    global dm,ref,cp,minimize,linear_sum_assignment,la
    from dfthcsos.scoreinfra import dfthc_math as dm,reference as ref,costs_prepare as cp
    from scipy.optimize import minimize,linear_sum_assignment
    import scipy.linalg as la
    pins={'FCIDUMP': 'e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd', 'shifts': '7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87', 'checker': 'ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8', 'parser': 'a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39', 'costs': '7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da'}
    for key,path in dict(FCIDUMP=ref.PACKAGED_FCIDUMP,shifts=ref.PACKAGED_FIXED_SHIFTS,
                         checker=dm.__file__,parser=ref.__file__,costs=cp.__file__).items():
        assert digest(path)==pins[key],key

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

def physics_words(th):
    return (np.rint(th/STEP).astype(np.int64)%128).astype("u1")

def splitmass(edges):
    m = np.eye(N)
    sub = np.empty((N-1,N))
    for k in reversed(range(N-1)):
        a,b = edges[k]
        m[a] += m[b]
        sub[k] = m[a]
    return sub

def physics_summary(raw,y,w,o,rows=None):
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
    return physics_words(th)

def polish_one(h,q,edges,rounds=10,protected=None):
    """Monotonic one-body coordinate and within-row pair search."""
    gen=np.random.default_rng(411)
    q=q.copy()
    rows=physics_decode(q,edges)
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
            if protected is not None:
                mid=64*(((q[j,col]>>5)^(q[j,col]>>6))&1).astype(int)
                illegal=(q[j,col].astype(int)+turn-mid+64)%128-64
                delta[protected[col]|(illegal< -32)|(illegal>31)]=np.inf
            two=delta[:,None]+delta+4*(prod@d.T)
            two[col[:,None]==col]=np.inf
            pair=np.unravel_index(two.argmin(),two.shape)
            moves=[pair,(int(delta.argmin()),)] if two[pair]<delta.min() else [(int(delta.argmin()),)]
            for move in moves:
                trial=q[j].astype(int)
                for idx in move:
                    trial[col[idx]]+=turn[idx]
                trial=(trial%128).astype("u1")
                if protected is not None:
                    if not np.array_equal(trial[protected],q[j,protected]):continue
                    if np.any((((trial>>5)^(trial>>6)^(q[j]>>5)^(q[j]>>6))&1)):continue
                updated=rows.copy()
                updated[j]=physics_decode(trial[None],edges)[0]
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

def physics_decode(q,edges):return unit(dm.reconstruct_u_vectors(q.astype(float)/64,edges))
def tensor(u,w):
    return (w.transpose(0,2,1)@proj(u).reshape(*w.shape[:2],-1)).reshape(-1,D)
def exact_refit(u,w,M,sweeps=2):
    """For each rho solve min ||R-P^T W W^T P||_F over rank <= C, PSD, exactly on span(P)."""
    r,b,c=w.shape;w=w.copy();us=u.reshape(r,b,N)
    K=(u@u.T)**2;K=K.reshape(r,b,r,b).transpose(0,2,1,3)
    P=(us[:,:,I]*us[:,:,J]*sc).copy(order='C')
    proj=(P.reshape(-1,len(I))@M).reshape(P.shape)@P.transpose(0,2,1)
    del P
    for _ in range(sweeps):
        for h in range(r):
            a,V=np.linalg.eigh(K[h,h]);live=a>max(a)*1.e-11
            B=V[:,live]/np.sqrt(a[live])
            cross=K[h]@w;cross[h]=0
            X=cross.transpose(1,0,2).reshape(b,-1)
            L=B.T@(proj[h]-X@X.T)@B
            d,Z=np.linalg.eigh(.5*(L+L.T))
            new=B@(Z[:,-c:]*np.sqrt(d[-c:].clip(0)))
            if new.shape[1]<c:new=np.pad(new,((0,0),(0,c-new.shape[1])))
            # Orthogonal alignment to the old copy frame, invariant to physical error.
            l,_,rt=np.linalg.svd(new.T@K[h,h]@w[h])
            w[h]=new@(l@rt)
    return w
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
class Coupled:
    def __init__(self,raw,z):
        self.raw=raw
        self.f=f=FixedGap(z,raw.M)
        self.w0=f.w0
        self.o=f.o
        self.r,self.b,self.c=self.w0.shape
        self.vs=proj(f.u)
        self.one=physics_decode(z['angle_words'][:76],z['tree_edges'])
        self.p1=proj(self.one)
        self.grid=z['angle_words']
        self.ker=f.k[np.arange(self.r),np.arange(self.r)]
        self.K=self.w0.transpose(0,2,1)@self.ker@self.w0
        self.z=z
        self.x0=np.zeros(self.w0.size+self.o.size)
    def metric(self,alpha,damp):
        ev,L=np.linalg.eigh(self.ker)
        # Approximate smooth curvature of the eigenvalue reconstruction and W^T P.
        sp,R=np.linalg.eigh(self.K+alpha*self.o[:,:,None]*self.o[:,None,:])
        self.L=L
        self.R=R
        self.scale=1./np.sqrt(np.maximum(0,ev[:,:,None])*np.maximum(0,sp[:,None,:])+damp)
        g,V=np.linalg.eigh(self.K)
        self.O=V/np.sqrt(alpha*np.maximum(0,g[:,None,:])+.003)
    def decode_state(self,x):
        dx=x[:self.w0.size].reshape(self.w0.shape)
        raww=self.w0+self.L@(dx*self.scale)@self.R.transpose(0,2,1)
        o=self.o+(self.O@x[self.w0.size:].reshape(self.r,self.c,1))[:,:,0]
        return raww,o
    def evaluate(self,x,weight=4.,cut=.01950,eta=1.e-6,eps=1.e-5,output=False):
        f=self.f
        raww,o=self.decode_state(x)
        v=(raww@o[:,:,None])[:,:,0]
        base=self.raw.base-unpack(v.ravel()@self.vs)
        e,ev,U,vals,perm=matched(base,self.one)
        err1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=self.p1@pack(e)
        sign=np.sign(ev)
        rem=AIM-self.raw.g0-abs(ev).sum()+ev.sum()
        if rem<10:return 1.e20,np.zeros_like(x)
        sq=(o*o).sum(axis=1,keepdims=True)
        a=o/sq
        rho=np.sqrt(.5*sq.sum()/rem)
        wh=raww+(rho-1.)*v[:,:,None]*a[:,None,:]
        oh=o/rho
        delta=wh@wh.transpose(0,2,1)-f.g0
        cov=self.cov_gpu(delta) if hasattr(self,"cov_gpu") else (f.k@delta[None]@f.k.transpose(0,1,3,2)).sum(1)
        e2sq=f.e02+np.sum((2*f.lin+cov)*delta)
        gw=(f.lin+cov)@wh
        if output:return wh,oh,dict(e1=err1*1000,e2=np.sqrt(e2sq)*1000,rho=rho,
                          lam=np.sqrt(AIM*(2*(np.abs(ev).sum()+dm.lambda_h2(wh,oh))-AIM)))
        absw=np.hypot(wh,eps)
        b=wh.sum(1)+oh
        ab=np.hypot(b,eps)
        m=absw.sum(1)+ab
        gh=.5*eta*m*b/ab
        gw+=.5*eta*m[:,None,:]*(wh/absw)+gh[:,None,:]
        lam_smooth=np.abs(ev).sum()+.25*np.sum(m*m)
        excess=max(0.,err1-cut)
        price=.25*e2sq+.5*weight*excess**2+eta*(lam_smooth-283.)
        ga=(gw.transpose(0,2,1)@v[:,:,None])[:,:,0]
        drho=np.sum(ga*a)-np.sum(gh*o)/rho**2
        w1=weight*excess/max(err1,1.e-14)
        # d rho / d g_spectral = rho/(2 rem). d g_spectral / d v = -P(sign-1).
        eig=-w1*adj-eta*sign-drho*rho/(2*rem)*(sign-1.)
        dv=(self.vs@pack(w1*e+(U*eig)@U.T)).reshape(v.shape)
        dv+=(rho-1.)*(gw@a[:,:,None])[:,:,0]
        go=gh/rho+drho*rho*o/sq.sum()+(raww.transpose(0,2,1)@dv[:,:,None])[:,:,0]
        go+=(rho-1.)*(ga-2.*a*(o*ga).sum(1,keepdims=True))/sq
        gw+=dv[:,:,None]*o[:,None,:]
        gx=(self.L.transpose(0,2,1)@gw@self.R)*self.scale
        gz=self.O.transpose(0,2,1)@go[:,:,None]
        return float(price*1.e6),np.concatenate((gx.ravel(),gz.ravel()))*1.e6

def fit(x,q,w,o,num,alpha,eta,cut):
    z=dict(U=physics_decode(q[N:],x.e),W=w,H2_I=o+w.sum(1),tree_edges=x.e,angle_words=q)
    model=Coupled(x,z)
    model.metric(alpha,.0004)
    if not CPU and os.getenv("COUPLED_GPU","0")=="1":
        import torch as T
        K=T.as_tensor(model.f.k,device="cuda")
        def cov_gpu(delta):
            d=T.as_tensor(delta,device="cuda")
            return ((K@d[None])@K.mT).sum(1).cpu().numpy()
        model.cov_gpu=cov_gpu
    def fg(t):return model.evaluate(t,alpha,cut,eta,8.e-6)
    sol=minimize(fg,model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=num,maxls=24,maxcor=14,ftol=1.e-14,gtol=1.e-9))
    w,o,_=model.evaluate(sol.x,output=True)
    wt,ot=rotate(w,o,iters=100)
    return wt,ot,dict(iterations=sol.nit,evals=sol.nfev,stop=str(sol.message),alpha=alpha,eta=eta,cut=cut)





co=types.SimpleNamespace(unpack=unpack,pack=pack,tensor=tensor,exact_refit=exact_refit,
        one_grid=one_grid,polish_one=polish_one,absorb_one=absorb_one,soften=soften,
        gap_retract=gap_retract,decode=physics_decode,summary=physics_summary,fit=fit)
full=unpack
def fixed():
    f=ref.load_fixed_shifts()
    s=full(f['Hsym_lower'].astype(np.float32).astype(float)*SCALE)
    return f,s,float(f['H1_I'])-.5*np.trace(s)
def lambda_h2(w,o):
    return float(.25*np.sum((abs(w).sum(1)+abs(o+w.sum(1)))**2))
def density(base,op,seed=None,n=2200):
    p=old=pack(1.5*np.eye(N)) if seed is None else seed
    h=pack(base)
    age=0
    for i in range(n):
        d,v=np.linalg.eigh(full(p-(op(p)+h)/7.5))
        x=pack((v*d.clip(0,2))@v.T)
        dx=x-old
        if dx@dx<1e-18 and i>15:break
        if (p-x)@dx>0:age=0
        p=x+age/(age+3)*dx
        old=x
        age+=1
    return x

def normalized(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
def tr(x):return x.swapaxes(-1,-2)
def initial_rotate(w,o,n=160):
    # Orthogonal gradient steps with polar normalization, decreasing smoothing.
    x=np.concatenate((w,(o+w.sum(1))[:,None,:]),axis=1)
    def energy(x):return np.sum(np.abs(x).sum(axis=1)**2,axis=1)
    rate=np.full(len(x),.001)
    eye=np.eye(w.shape[-1])
    val=energy(x)
    for it in range(n):
        eps=10**(-4-4*it/n)
        q=np.sqrt(x*x+eps*eps)
        g=tr(x)@(x/q*q.sum(axis=1,keepdims=True))
        skew=rate[:,None,None]*(g-tr(g))
        z=x@np.linalg.solve(eye+skew,eye-skew)
        f=energy(z)
        take=f<val
        x[take]=z[take]
        val[take]=f[take]
        rate=np.where(take,np.minimum(.05,1.3*rate),.48*rate)
        if max(rate)<1e-14:break
    return x[:,:-1],x[:,-1]-x[:,:-1].sum(1)
class Chemistry:
    def __init__(self,bundle):
        with np.load(bundle/'context.npz',allow_pickle=False) as z:
            self.base,self.d,self.g0,self.gap=(z[k] for k in ('base','d','g0','gap'))
        self.fixed,self.s,self.beta=fixed()
        self.prev=None
        self.tilt=2*max(float(self.gap)-AIM,0)/float(self.d@self.d)**2
    def correct(self,u,w,iterations=650,spin=100):
        y=tensor(u,w)
        d=density(self.base,lambda x:(y@x)@y,self.d if self.prev is None else self.prev,n=iterations)
        self.prev=d
        o=-(y@d).reshape(len(w),-1)
        vals=np.linalg.eigvalsh(self.base-full(o.ravel()@y))
        fixedgap=self.g0-2*np.minimum(vals,0).sum()
        initial=fixedgap+.5*np.sum(o*o)
        if fixedgap<AIM:
            # Leave o @ y invariant and change only the offset-parallel mode.
            direction=normalized(o)
            factor=np.sqrt(.5*np.sum(o*o)/(AIM-fixedgap))
            w=w+(factor-1)*(w@direction[...,None])*direction[:,None,:]
            o=o/factor
        w,o=initial_rotate(w,o,spin)
        y=tensor(u,w)
        vals=np.linalg.eigvalsh(self.base-full(o.ravel()@y))
        lam=np.abs(vals).sum()+lambda_h2(w,o)
        gap=self.g0-2*np.minimum(vals,0).sum()+.5*np.sum(o*o)
        return w,o,dict(E_gap=float(gap),initial_gap=float(initial),Lambda=float(lam),lambda_eff=math.sqrt(gap*(2*lam-gap)))

def resource(shape,eff,bits=7):
    r,b,c=shape
    g=cp.SpinFreeData_V1(N=76,R=r,B=b,C=c,chi=10,beta=bits)
    p=[g.outer_state_prep_qubit_cost(),g.inner_state_prep_qubit_cost()]
    Q=5*bits+sum(int(x['persistent']) for x in p)+max(128-5*bits-(75+r*b).bit_length(),*(int(x['temporary']) for x in p))
    T=int(g.outer_state_prep()+g.inner_state_prep()+g.givens_rotations())
    return dict(Q=Q,T_nl=T,J=5,assumed_max_width=128,
                max_pass_ccx={str(n):math.ceil(.5*(n*1e6/eff/Q-T))-1 for n in (195,200,218,230,232,238)} if math.isfinite(eff) and eff>0 else {})
def replay_many(paths):
    assert digest(ref.PACKAGED_FCIDUMP)==FCI_SHA
    memory()
    records=[]
    raw=ref.load_reference(ref.check_fcidump())
    f=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(f['Hsym_lower'],76).astype(float)
    beta=float(f['H1_I'].item())-.5*np.trace(s)
    for path in paths:
        path=Path(path)
        with np.load(path,allow_pickle=False) as z:
            w=z['W'];bits=int(z['brot'])
            m=dm.evaluate_dfthc_angle_words(z['angle_words'],w,z['H2_I']-w.sum(1),s,beta,raw,
                brot=bits,tree_edges=z['tree_edges'],energy_upper=ref.UPPER_ENERGY)
        passed=bool(m['gap_in_domain'] and max(m['error_1'],m['error_2'])<=.020 and m['Lambda']>49 and m['E_gap']>3.914898)
        report=dict(path=str(path),sha256=digest(path),chemistry_pass=passed,
            metrics={k:(float(v) if math.isfinite(v) else None) for k,v in m.items()},
            resources=resource(w.shape,m['lambda_eff'],bits))
        dump(path.with_suffix('.raw.json'),report)
        records.append(report)
        print(json.dumps(report),flush=True)
    return records

def replay(path):return replay_many([path])[0]

def event(out,kind,**fields):
    line=json.dumps(dict(time=time.time(),task=out.name,kind=kind,**fields),allow_nan=False)
    with (out/'events.jsonl').open('a',encoding='utf-8') as f:f.write(line+'\n')
    print(line,flush=True)

def layout(tag):
    K,r,b,c=map(int,tag[1:].split('_'))
    idx=address(K,76+r*b)
    ix=idx[76:].reshape(r,b)
    assert all(len(set(row))==b for row in ix) and len(set(idx))==K
    if K==1024:
        assert not set(idx[:76]).intersection(ix.flat) and len(set(ix.flat))==K-76
        mask=1024+TAIL_MASKS[len(idx)]
        v=np.arange(len(idx))
        assert np.array_equal(idx,np.minimum(v,v^mask))
    else:assert len(set(ix.flat))==K
    return K,(r,b,c),idx

def check_gather(words,idx,q):
    # Independent scalar implementation of the reversible m-bit GL(m,2) CNOT sequence and projection.
    K,A=len(words),len(idx)
    m=(A-1).bit_length()
    ops=gl_ops(K,A)
    def transform(a):
        for j,i in ops:a^=((a>>j)&1)<<i
        return a
    full=[transform(a) for a in range(1<<m)]
    assert sorted(full)==list(range(1<<m))
    ids=np.asarray(full[:A])&(K-1)
    assert np.array_equal(ids,idx) and np.array_equal(q,words[ids])
    assert words.shape==(K,75) and words.dtype==np.uint8 and words.max()<128
    return ids

def packed(U,W):
    I,J=np.tril_indices(76)
    return (W.transpose(0,2,1)@(U[:,:,I]*U[:,:,J]*np.sqrt(1.+(I!=J)))).reshape(-1,len(I))

def physical(D,W,idx):
    return D[idx[76:]].reshape(*W.shape[:2],76)

def directions(z):
    if 'tree_edges' in z and 'angle_words' in z:
        return decode(z['angle_words'][76:],z['tree_edges']).reshape(*z['W'].shape[:2],76)
    return z['U' if 'U' in z else 'u'].astype(float)

def merge(K,idx,U,W):
    # Tail-protecting warm-start fold:
    # 1) Sort groups descending by 2-body energy so heaviest core groups stay 100% private.
    # 2) Hungarian-match colliding tail columns (a>=K) to private vectors at their target slots.
    # 3) Sign-invariant weighted principal direction per bucket + span refit.
    R,B,C=W.shape
    U0=U.astype(float).copy();W0=W.astype(float).copy()
    P=U0[:,:,I]*U0[:,:,J]*SC
    gn=np.array([np.linalg.norm((W0[r].T@P[r]).T@(W0[r].T@P[r])) for r in range(R)])
    order=np.argsort(-gn)
    U0=U0[order];W0=W0[order]
    ix=idx[76:].reshape(R,B)
    earlier={76+r*B+b:U0[r,b] for r in range(R) for b in range(B) if 76+r*B+b<K}
    for r in range(R):
        hc=[b for b in range(B) if 76+r*B+b>=K]
        if not hc:continue
        tg=[int(ix[r,b]) for b in hc]
        m=len(hc);cost=np.zeros((m,m))
        for ii,b in enumerate(hc):
            wb=float(np.sum(W0[r,b]**2))
            for jj,t in enumerate(tg):
                if t in earlier:
                    cost[ii,jj]=-abs(float(np.dot(U0[r,b],earlier[t])))*wb
        ri,cj=linear_sum_assignment(cost)
        Ut,Wt=U0[r,hc].copy(),W0[r,hc].copy()
        for ii,jj in zip(ri,cj):
            U0[r,hc[jj]]=Ut[ii];W0[r,hc[jj]]=Wt[ii]
    u=U0.reshape(-1,76)
    g=np.sum(W0**2,axis=2).ravel()
    D=np.empty((K,76))
    for j in range(K):
        rows=np.flatnonzero(idx[76:]==j)
        if not len(rows):
            D[j]=np.eye(76)[j]
            continue
        m=u[rows]*np.sqrt(np.maximum(g[rows,None],1e-20))
        D[j]=np.linalg.svd(m,full_matrices=False)[2][0]
    return D,refit_span(D[ix],U0,W0)

def refit_span(U,X,W):
    return np.linalg.solve((U@U.swapaxes(1,2))**2+1e-7*np.eye(U.shape[1]),
                           (U@X.swapaxes(1,2))**2@W)

def balanced():
    return np.asarray([(i,i+s) for s in (1,2,4,8,16,32,64) for i in range(s) if i+s<76])

def valid_tree(ed):
    seen={0}
    if ed.shape!=(75,2) or ed.dtype.kind not in 'iu':return False
    for p,c in ed:
        if p not in seen or c in seen or not 0<=c<76:return False
        seen.add(c)
    return True

def candidates(root,backup,shape):
    name='_'.join(map(str,shape))
    for base in (backup,root/'runs'):
        if base is None:continue
        for sub in PREVIOUS:
            sdir=base/sub
            if not sdir.is_dir():continue
            folder=sdir/name
            if folder.is_dir():
                yield from sorted(folder.glob('continuous/*.npz'))
                yield from sorted(folder.glob('*.npz'))
            yield from sorted(sdir.glob(name+'*.npz'))
            for d in sorted(sdir.glob(name+'_*')):
                if d.is_dir():
                    yield from sorted(d.glob('*.npz'))
                    yield from sorted(d.glob('continuous/*.npz'))
    yield root/'checkpoints'/(name+'.npz')
    yield root/'checkpoints/100.npz'

def initialize(root,backup,tag,out,M,co):
    K,shape,idx=layout(tag)
    src=None
    best=math.inf
    trees=[]
    for p in candidates(root,backup,shape):
        if p.name.casefold()=="guarded.npz" or p.resolve().name.casefold()=="guarded.npz" or not p.is_file():continue
        try:
            with np.load(p,allow_pickle=False) as z:
                if 'tree_edges' in z and valid_tree(z['tree_edges']):trees.append(z['tree_edges'].astype(int))
                w=z['W' if 'W' in z else 'w'].astype(float)
                if w.shape!=shape:continue
                u=directions(z)
                if u.shape!=(*shape[:2],76):continue
                u/=np.linalg.norm(u,axis=-1,keepdims=True)
                y=packed(u,w)
                ec=1000*float(np.linalg.norm(y.T@y-M))
                if ec<best:best,U,W,src=ec,u,w,str(p)
        except Exception as exc:event(out,'fixture_skipped',path=str(p),reason=str(exc))
    for name in ('T167_refined','T_phys_spectral_bal','T167_archived','T212_refined','T212_native'):
        p=root/'trees'/(name+'.npy')
        if not p.is_file():continue
        try:
            e=np.load(p,allow_pickle=False)
            if valid_tree(e):trees.append(e.astype(int))
        except Exception as exc:event(out,'tree_skipped',reason=str(exc))
    trees.append(balanced())
    if src is None and shape[1]==95:
        # Cross-shape same-B=95 warm-start: take top-R highest-energy groups from best B=95 checkpoint!
        for donor in ((15,95,29),(15,95,27),(14,95,31),(14,95,29)):
            for p in candidates(root,backup,donor):
                if p.name.casefold()=='guarded.npz' or not p.is_file():continue
                try:
                    with np.load(p,allow_pickle=False) as z:
                        w=z['W' if 'W' in z else 'w'].astype(float)
                        if w.shape!=donor:continue
                        u=directions(z)
                        if u.shape!=(*donor[:2],76):continue
                        u/=np.linalg.norm(u,axis=-1,keepdims=True)
                        P0=u[:,:,I]*u[:,:,J]*SC
                        gn=np.array([np.linalg.norm((w[r].T@P0[r]).T@(w[r].T@P0[r])) for r in range(donor[0])])
                        top=np.argsort(-gn)[:shape[0]]
                        ut=u[top].copy()
                        wt=w[top].copy()
                        if wt.shape[2]<shape[2]:
                            wt=np.pad(wt,((0,0),(0,0),(0,shape[2]-wt.shape[2])))
                        elif wt.shape[2]>shape[2]:
                            wt=wt[:,:,:shape[2]].copy()
                        ec=1000*float(np.linalg.norm(packed(ut,wt).T@packed(ut,wt)-M))
                        if ec<best:best,U,W,src=ec,ut,wt,f'xshape({donor}):{p}'
                except Exception:pass
    if src is None:
        # Seed the strongest symmetric modes with their rank-one spectral projectors.
        # Complete each dictionary bank by an independent orthogonal frame.
        rng=np.random.default_rng(163+K+sum(shape))
        modes=np.linalg.eigh(M)[1][:,-math.ceil(K/76):].T[::-1]
        frames=[]
        for i,h in enumerate(co.unpack(modes)):
            ev,v=np.linalg.eigh(h)
            frame=v[:,np.argsort(-abs(ev))].T
            frame[48:]=np.linalg.qr(rng.standard_normal((28,28)))[0]@frame[48:]
            frames.extend(frame)
        D=np.asarray(frames[:K])
        # Do not strand the strongest spectral frame in H1-only slots.
        if K==1024:D=np.roll(D,76,axis=0)
        W=np.zeros(shape)
        src='spectral_orthogonal'
    else:
        D,W=merge(K,idx,U,W)
    # Block PSD solves initialize W even for shapes with no checkpoint.
    U=physical(D,W,idx)
    W=co.exact_refit(U.reshape(-1,76),W,M,sweeps=6)
    # A zero column has identically zero derivative. Give it a small nonzero seed.
    empty=np.linalg.norm(W,axis=1)<1e-10
    W+=np.random.default_rng(K).normal(0,1e-4,W.shape)*empty[:,None,:]
    event(out,'initialized',source=src,source_mHa=best if math.isfinite(best) else None,trees=len(trees))
    return D,W,idx,trees,src

def inverse(D,ed):
    th=chart(D,ed,np.zeros((len(D),5),'u1'))
    assert np.max(abs(abs(np.sum(decode(th,ed)*D,axis=1))-1))<2e-10
    return th*STEP

def export(out,fixed,ed,idx,words,W,o,free=None):
    q=words[idx].copy()
    check_gather(words,idx,q)
    if free is not None:q[:76]=free
    rows=decode(q[76:],ed).reshape(*W.shape[:2],76)
    save(out,angle_words=q,W=W,H2_I=o+W.sum(1),tree_edges=ed,U=rows,
         brot=np.int64(7),Hsym_lower=fixed['Hsym_lower'],H1_I=fixed['H1_I'],decoupled_h1=free is not None)

def dictionary(out,ed,idx,words,W,o):
    save(out/'dictionary.npz',D=decode(words,ed),words=words,tree_edges=ed,ids=idx,
         gl_ops=np.asarray(gl_ops(len(words),len(idx)),dtype=np.int64),
         ix=idx[76:].reshape(W.shape[:2]),H=idx[:76],W=W,H2_I=o+W.sum(1),decoupled_h1=False)
    with np.load(out/'candidate.npz',allow_pickle=False) as a,np.load(out/'dictionary.npz',allow_pickle=False) as b:
        check_gather(b['words'],b['ids'],a['angle_words'])
        for key in ('tree_edges','W','H2_I'):assert np.array_equal(a[key],b[key])

def frozen_words(model,x,ed,idx):
    model.check_pin(x)
    assert not bool(model.active.any())
    v=model.host(model.split(x)[0]).astype(float)/STEP
    ticks=np.rint(v).astype(int)
    assert np.max(abs(v-ticks))<.001
    words=canonical(ticks,ed)
    check_gather(words,idx,words[idx])
    return words

def choose_h1(raw,co,U,W,o,trees,out):
    # Portable grid + coordinate optimization on the selected eigensystem.
    y=packed(U,W)
    h=raw.base-co.unpack(o.ravel()@y)
    ev,V=np.linalg.eigh(h)
    V=V.T
    def trial(ed):
        q=(np.rint(inverse(V,ed)/STEP).astype(int)%128).astype('u1')
        rows=decode(q,ed)
        return float(np.linalg.norm((rows.T*ev)@rows-h)),ed,q
    loss,ed,q=min(map(trial,trees),key=lambda z:z[0])
    q=co.one_grid(h,ed)
    h=raw.base-co.unpack(o.ravel()@y)
    q,rows,err=co.polish_one(h,q,ed,rounds=12)
    if err>.016:
        o=co.absorb_one(raw,y,W,o,rows,cut=.01590)
        h=raw.base-co.unpack(o.ravel()@y)
        q,rows,err=co.polish_one(h,q,ed,rounds=10)
    event(out,'h1_quantized',initial_round_mHa=1000*loss,pin_mHa=1000*float(err),target_met=bool(err<=.016))
    return ed,q,o,h,1000*float(err)

def prepare_pin(raw,co,U,W,o,trees,out):
    y=co.tensor(U,W)
    best=None
    for kappa in (.4,.75,1.5):
        z=co.soften(raw,y,o,kappa)
        wt,ot=co.gap_retract(raw,y,W,z)
        ed,q,ot,h,err=choose_h1(raw,co,U,wt,ot,trees,out)
        if best is None or err<best[-1]:best=ed,q,wt,ot,h,err
        if err<=16:break
    return best

def sync_dir(src,dst):
    if dst is None:return
    # Only the parent writes the mirror, including the periodic snapshots.
    # Publish summary last. An interrupted write cannot replace a complete file.
    files=sorted(src.rglob('*'),key=lambda p:(p.name=='summary.json',p.name=='result.json',str(p)))
    for p in files:
        if p.name.casefold()=='guarded.npz' or p.is_symlink() or not p.is_file() or p.suffix not in ('.npz','.json','.jsonl','.npy'):continue
        target=dst/p.relative_to(src)
        target.parent.mkdir(exist_ok=True,parents=True)
        if target.is_file() and target.stat().st_size==p.stat().st_size and digest(target)==digest(p):continue
        tmp=target.with_name(target.name+'.'+str(os.getpid())+'.syncing')
        if p.suffix=='.jsonl':
            data=p.read_bytes()
            tmp.write_bytes(data[:data.rfind(b'\n')+1])
        else:shutil.copyfile(p,tmp)
        tmp.replace(target)

def summary(workers):
    return dict(job=JOB,workers=workers,waves=[list(w) for w in WAVES],strict_fp32=True,
                phase_seconds={str(K):dict(warm_s=budgets(K)[0],pinned_s=budgets(K)[1]) for K in (1024,)},
                beta=BETA,gate_mHa=GATE,lock_stages=500,
                target_gap=AIM,tasks={})

def record(root,info,tag,rec):
    info['tasks'][tag]=rec
    info['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    dump(root/'summary.json',info)

def queue(workers,backup):
    root=ROOT/'runs'/JOB
    root.mkdir(exist_ok=True,parents=True)
    dst=backup/JOB if backup else None
    info=summary(workers)
    dump(root/'summary.json',info)
    guard=threading.Lock()
    stop=threading.Event()
    def mirror(final=False):
        with guard:
            for i in range(3):
                try:
                    sync_dir(root,dst)
                    return
                except OSError as exc:
                    print('SYNC ERROR',exc,flush=True)
                    if i==2:
                        if final:raise
                        return
                    time.sleep(2**i)
    def periodic():
        while not stop.wait(300):mirror()
    def launch(tag):
        start=time.monotonic()
        cmd=[sys.executable,'-B','-u',str(SCRIPT),'--worker',tag]+(['--backup',str(backup)] if backup else [])
        print('START',tag,flush=True)
        rc=subprocess.call(cmd,cwd=ROOT)
        path=root/tag/'result.json'
        try:
            rec=json.loads(path.read_text())
            if rec['tag']!=tag or (rc and rec['status']!='error'):raise ValueError('worker did not finalize')
        except (OSError,ValueError,KeyError) as exc:
            rec=dict(tag=tag,status='error',reason=str(exc))
        return tag,dict(rec,rc=rc,elapsed_s=round(time.monotonic()-start,2))
    t=threading.Thread(target=periodic,daemon=True)
    t.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for wave in WAVES:
                jobs={pool.submit(launch,tag):tag for tag in wave}
                for future in concurrent.futures.as_completed(jobs):
                    try:tag,rec=future.result()
                    except Exception as exc:
                        tag=jobs[future]
                        rec=dict(tag=tag,status='error',rc=-1,reason=repr(exc))
                    record(root,info,tag,rec)
                    print('DONE',tag,rec['status'],rec.get('e_c_pinned_mHa'),flush=True)
                    mirror()
    finally:
        stop.set()
        t.join()
        mirror(final=True)
    if any(v['rc'] or v['status']=='error' for v in info['tasks'].values()):raise SystemExit(1)

def numerics():
    rng=np.random.default_rng(165)
    # A small correlated projectors system with a nonzero, double-precision
    # target. Compare actual LM normals with the same damping, RHS and stop.
    n=10;b=12;c=3;k=12
    edge=[(i,i+s) for s in (1,2,4,8) for i in range(s) if i+s<n]
    ix=np.arange(b)[None,:]
    th=rng.normal(.55,.21,(k,n-1)).astype('f4')
    W=rng.normal(0,.075,(1,b,c)).astype('f4')
    W[:,:,1]+=.8*W[:,:,0]
    W[0,0,2]=3.e-5
    J=n*(n+1)//2
    T=rng.standard_normal((4,J))*.01
    z=Model(np,edge,np.empty((k,n)),W,ix,T.T@T,True)
    x=z.join(th,W)
    z.guide[:]=rng.uniform(.0001,.001,th.shape)
    f,g,st=z.fg(x)
    E=st[-1].astype(float).T@st[-1].astype(float)-z.M
    wd=W.astype(float);td=th.astype(float)
    expected=.25*np.vdot(E,E)+.5*BETA*np.sum(np.hypot(wd,.0001).sum(1)**2-wd.sum(1)**2)
    expected+=np.sum(z.guide*np.sin(64*td)**2)/4096
    assert abs(expected-f)<1e-14
    def reggrad(x):
        t,w=z.split(x.astype(float));s=np.hypot(w,.0001)
        return z.join(z.guide*np.sin(128*t)/64*z.active,BETA*(s.sum(1)[:,None,:]*w/s-w.sum(1)[:,None,:]))
    a,bv=rng.standard_normal((2,len(x))).astype('f4')
    h=1e-8
    fd=(reggrad(x.astype(float)+h*a.astype(float))-reggrad(x.astype(float)-h*a.astype(float)))/(2*h)
    analytic=z.regularizer(st,clamp=False)(a)
    def rel(u,v):return float(np.linalg.norm(u-v)/max(np.linalg.norm(u),np.linalg.norm(v),1e-30))
    errors=[rel(i,j) for i,j in zip(z.split(fd),z.split(analytic))]
    assert max(errors)<2e-5,errors
    clamped=z.split(z.regularizer(st)(np.ones_like(x)))[0]
    assert np.min(clamped)>=0 and np.any(clamped==0) and np.any(clamped>0)
    pre,damp=z.metric(st)
    hv=z.normal(st,damp,.003)
    def symmetry(fn):
        lhs=float(a.astype(float)@fn(bv));rhs=float(bv.astype(float)@fn(a))
        return abs(lhs-rhs)/max(abs(lhs),abs(rhs),1.e-20)
    sym=[symmetry(fn) for fn in (pre,z.regularizer(st),hv)]
    assert max(sym)<2e-4,sym
    matrix=np.column_stack([pre(v) for v in np.eye(len(x),dtype='f4')]).astype(float)
    normal=np.column_stack([hv(v) for v in np.eye(len(x),dtype='f4')]).astype(float)
    spd=[float(np.linalg.eigvalsh(.5*(A+A.T))[0]) for A in [matrix,normal]]
    assert min(spd)>0,spd
    # Direct Schur elimination on the explicit symmetric-projector coordinates.
    u,ov,K,G,mass=z.grams(st)
    P=st[-2][0].astype(float)
    sch=z.schur(st)
    projected=[]
    for i in range(len(th)):
        def project(t):
            d=np.zeros(n);d[0]=1.
            for ang,(p,q) in zip(t[i],edge):
                d[p],d[q]=d[p]*math.cos(ang),d[p]*math.sin(ang)
            return d[z.i]*d[z.j]*np.where(z.i==z.j,1.,np.sqrt(2.))
        for j in range(n-1):
            dt=np.zeros_like(td);dt[i,j]=2.e-4
            dP=(project(td+dt)-project(td-dt))/(4.e-4)
            cross=P@dP
            projected.append(mass[0,i]*(dP@dP-cross@np.linalg.solve(P@P.T+1e-5*np.eye(len(P)),cross)))
    sr=rel(sch.ravel(),np.asarray(projected))
    assert sr<.002,sr
    # Evaluate the common W-only reduced LM system after grid closure.
    z.active[:]=0
    f,g,st=z.fg(x)
    pcg={}
    for diagonal in (True,False):
        pre,damp=z.metric(st,diagonal)
        hv=z.normal(st,damp,.003)
        direction,steps=z.pcg(g,hv,pre,500,tol=1.e-4)
        residual=float(np.linalg.norm(hv(direction)+g)/np.linalg.norm(g))
        pcg['diagonal' if diagonal else 'kronecker']=dict(steps=steps,relative_residual=residual)
        assert residual<1.1e-4,pcg
    print('PCG',pcg,'Hessian',errors,sym,spd,'Schur',sr,flush=True)
    assert pcg['kronecker']['steps']<pcg['diagonal']['steps']
    traces={}
    for diag,key in [(True,'diagonal'),(False,'kronecker')]:
        fs=[]
        z.lbfgs(x.copy(),64,diagonal=diag,trace=fs)
        traces[key]=fs
    target=.001*float(np.linalg.norm(g))
    lbfgs={key:next((i for i,v in enumerate(fs,1) if v<=target),None) for key,fs in traces.items()}
    print('LBFGS',target,lbfgs,flush=True)
    assert 0<lbfgs['kronecker']<lbfgs['diagonal']
    v=np.array([.40,.60,-.40,1.],dtype='f4')*STEP
    grad=np.array([-1,1,1,0],dtype='f4')*STEP
    q=z.grid_choice(v,grad,np.ones_like(v))
    assert np.array_equal(q,[1,0,-1,1])
    return dict(pcg=pcg,lbfgs=lbfgs,lbfgs_grad_target=target,lbfgs_grad_trace=traces,iteration_ratio=pcg['diagonal']['steps']/pcg['kronecker']['steps'],
                guide_fd_relative=errors[0],beta_fd_relative=errors[1],symmetry_relative=sym,
                min_eig_preconditioner=spd[0],min_eig_lm=spd[1],schur_relative=sr,
                fp64_objective_difference=abs(f-expected),gradient_rounding=q.tolist())
def smoke(bundle,backup):
    base=ROOT.parent/'chem_v10_160_cpu_gl11_dict_sub190m_breakthrough'/'chem'
    tag=TASKS[2]
    root=ROOT/'smoke'/JOB
    dest=(backup or ROOT/'smoke'/'mirror')/JOB
    assert dest.resolve()!=root.resolve() and not dest.resolve().is_relative_to(root.resolve())
    out=root/tag
    out.mkdir(exist_ok=True,parents=True)
    os.environ['TITAN_OUTPUT']=str(out)
    os.environ['COUPLED_GPU']='0'
    rng=np.random.default_rng(165)
    checks={}
    for task in TASKS:
        K,(r,b,c),idx=layout(task)
        words=rng.integers(128,size=(K,75),dtype='u1')
        check_gather(words,idx,words[idx])
        schedule=counts((K-76)*75)
        ix=idx[76:].reshape(r,b)
        pairs=np.zeros((K,K),bool)
        pairs[ix[:,:,None],ix[:,None,:]]=True
        shared=np.isin(ix,idx[:76])
        hrows=int(shared.sum())
        assert (hrows==0)==(K==1024)
        checks[task]=dict(A=len(idx),K=K,shape=[r,b,c],within_group_collisions=0,
                          h1_h2_shared_slots=len(set(idx[:76]).intersection(ix.flat)),h2_occurrences_on_h1=hrows,
                          gl_ops=gl_ops(K,len(idx)),permutation_size=1<<(len(idx)-1).bit_length(),
                          ordered_pairs=int(pairs.sum()),gathered=len(idx),exact_gather=True,unique_h2_ids=len(np.unique(ix)),
                          free_angles=int(schedule[-1]),stage310=int(schedule[309]))
    print('LAYOUTS',checks,flush=True)
    tests=numerics()
    K,shape,idx=layout(tag)
    with np.load(base/'base_11_127_37.npz',allow_pickle=False) as z:f=dict(z)
    with np.load(base/'A_1024_14_95_29.npz',allow_pickle=False) as z:
        D,W=z['D'].astype(float),z['W'].astype(float)
        o=z['H2_I']-W.sum(1)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    raw=Chemistry(bundle)
    fw=f['W'].astype(float)
    fo=f['H2_I']-fw.sum(1)
    ed,q,wt,ot,h,pin_err=prepare_pin(raw,co,directions(f),fw,fo,[f['tree_edges'].astype(int)],out)
    assert pin_err<=16
    raw.M=np.load(bundle/'M.npy',mmap_mode='r')
    raw.e=ed
    test_grid=np.vstack((q,f['angle_words'][76:])).astype('u1')
    test_grid.setflags(write=False)
    grid_digest=hashlib.sha256(test_grid.tobytes()).hexdigest()
    fit_trials=[]
    for eta in ETAS:
        wt,ot,meta=co.fit(raw,test_grid,wt,ot,2,14.,eta,.01925)
        assert hashlib.sha256(test_grid.tobytes()).hexdigest()==grid_digest
        stats,_=co.summary(raw,co.tensor(directions(f),wt),wt,ot,co.decode(q,ed))
        assert abs(stats['E_gap']-AIM)<1e-8
        fit_trials.append(dict(eta=eta,iterations=int(meta['iterations']),gap=float(stats['E_gap']),e1_mHa=float(stats['e1_mHa'])))
    print('CONTROL',fit_trials,flush=True)
    # Exercise shared H2 dictionary derivatives with actual K1024 tail-folded slices + zero H1 collisions!
    _,sh,ids=layout(TASKS[0])
    ix=ids[76:].reshape(sh[:2])
    assert not np.isin(ix,ids[:76]).any()
    # Pick colliding pair of slices from group 6 and group 8 (tail-folded onto [768..962])
    hi_r=sh[0]-1
    target_slot=int(ix[hi_r,0])
    lo_r,lo_c=map(int,np.argwhere(ix[:hi_r]==target_slot)[0])
    lo_c=min(lo_c,sh[1]-12)
    sample=np.stack([ix[0,:12],ix[lo_r,lo_c:lo_c+12],ix[hi_r,:12],ix[1,:12]])
    assert len(np.unique(sample))<sample.size
    assert not np.isin(sample,ids[:76]).any()
    W0=W[:4,:12,:2].astype('f4').copy()
    W0*=.1/np.linalg.norm(W0)
    z=Model(np,ed,D[:1024],W0,sample,None,True)
    x=z.join(z.array(inverse(D[:1024],ed)),W0)
    def dot_check():
        st=z.state(x)
        a=z.array(rng.standard_normal(len(x)))
        b=z.array(rng.standard_normal(st[-1].shape))
        lhs=float(np.sum(z.jvp(st,a)*b,dtype=float))
        rhs=float(a.astype(float)@z.adjoint(st,b))
        rel=abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-30)
        assert rel<2e-5,(lhs,rhs,rel)
        return dict(lhs=lhs,rhs=rhs,relative=rel)
    free_dot=dot_check()
    z.pin(x,ids[:76],q)
    tied_dot=dot_check()
    f0=z.fg(x)[0]
    x=z.lm(x,5)
    z.check_pin(x)
    f1=z.fg(x)[0]
    x=z.lbfgs(x,5)
    z.check_pin(x)
    f2=z.fg(x)[0]
    print('OBJECTIVES',f0,f1,f2,flush=True)
    assert f2<f1<f0
    for j,target in enumerate(counts(z.nth-z.pinned),1):
        z.freeze(x,int(target))
        z.check_pin(x)
        assert int(z.active.sum())==z.nth-z.pinned-target
        if j%100==0:print('LOCK',j,flush=True)
    x,second=relock(z,x,short=True)
    assert second['unlocked']==round(.15*(1024-76)*75) and z.active.sum()==0
    tiny=frozen_words(z,x,ed,ids)
    assert np.max(1-abs((decode(tiny[ids[:76]],ed)*decode(q,ed)).sum(1)))<1e-12
    del z,x
    control=out/'control.npz'
    save(control,**f)
    p=out/'candidate.npz'
    # Separate real-size K1024_12_95_34 serialization fixture using tail-protecting mask=896.
    W_fix=np.pad(W[:12],((0,0),(0,0),(0,5)))
    o_fix=np.pad(o[:12],((0,0),(0,5)))
    D[idx[:76]]=decode(q,ed)
    words=canonical(np.rint(inverse(D,ed)/STEP).astype(int),ed)
    export(p,f,ed,idx,words,W_fix,o_fix)
    dictionary(out,ed,idx,words,W_fix,o_fix)
    with np.load(p,allow_pickle=False) as z:blob=dict(z)
    with np.load(out/'dictionary.npz',allow_pickle=False) as z:
        ids=check_gather(z['words'],idx,blob['angle_words'])
        table=z['words']
    blob['angle_words']=np.stack([table[int(i)] for i in ids])
    path=out/'roundtrip.npz'
    save(path,**blob)
    ctrl,r0,r1=replay_many([control,p,path])
    assert ctrl['chemistry_pass']
    drift=1000*max(abs(r0['metrics'][name]-r1['metrics'][name]) for name in ('error_1','error_2'))
    assert drift==0 and r0['metrics']==r1['metrics']
    assert not {'torch','cupy','cuda'}.intersection(sys.modules) and os.environ['CUDA_VISIBLE_DEVICES']==''
    event(out,'smoke_complete',drift_mHa=drift)
    rec=dict(tag=tag,status='smoke',control=ctrl,compressed=r0,roundtrip=r1,drift_mHa=drift,
             address_checks=checks,stages=500,pinned_rows=76,pin_bitwise_checks=502,control_pin_mHa=pin_err,
             control_fit_trials=fit_trials,numerics=tests,second_pass=second,lock_layout=TASKS[2],
             free_adjoint=free_dot,pinned_adjoint=tied_dot,objective=[f0,f1,f2],memory=memory())
    dump(out/'result.json',rec)
    info=summary(3)
    record(root,info,tag,rec)
    sync_dir(root,dest)
    sync_dir(root,dest)
    for path in root.rglob('*'):
        if path.is_file():assert digest(path)==digest(dest/path.relative_to(root))
    assert json.loads((dest/'summary.json').read_text())==json.loads(json.dumps(info))
    assert not list(dest.rglob('*.syncing'))
    rec.update(memory=memory(),atomic_sync=True,exact_summary=True,backup=str(dest),script_sha256=digest(SCRIPT))
    dump(ROOT/'smoke_results.json',rec)
    print('SMOKE PASS',drift,rec['memory'],flush=True)


def audit(model,x,M,ed,idx):
    # Rebuild projectors and factors from the angles in double precision.
    # Do not just cast an already rounded FP32 residual to double.
    th,w=model.split(x)
    W=model.host(w).astype(float)
    D=decode(model.host(th).astype(float)/STEP,ed)
    y=packed(physical(D,W,idx),W)
    ec=1000*float(np.linalg.norm(y.T@y-M))
    if not math.isfinite(ec):raise ArithmeticError('nonfinite H2 residual')
    return ec,D,W

def descent(model,x,M,ed,idx,seconds,phase,out):
    start=time.monotonic()
    stop=start+seconds
    nextlog=start
    cycle=0
    best=math.inf
    mu=.002
    model.beta=BETA
    while True:
        now=time.monotonic()
        if now>=nextlog or now>=stop:
            model.check_pin(x)
            ec,D,W=audit(model,x,M,ed,idx)
            if ec<best:
                best=ec
                best_x=model.copy(x)
                save(out/('cont_'+phase+'.npz'),D=D,W=W,U=physical(D,W,idx),tree_edges=ed,
                     H=idx[:76],ix=idx[76:].reshape(W.shape[:2]),ids=idx,e_c_mHa=ec,
                     **{'e_c_'+phase+'_mHa':ec})
            event(out,phase,elapsed_s=round(now-start,2),cycle=cycle,mu=mu,e_c_mHa=ec,best_mHa=best,beta=model.beta,**{'e_c_'+phase+'_mHa':ec})
            nextlog+=30.
            if now>=stop:break
        x=model.lbfgs(x,72,deadline=stop)
        if time.monotonic()>=stop:continue
        trial=model.lm(x,cg=48 if cycle<8 else 96,mu=mu)
        mu=min(.05,mu*3) if trial is x else max(2e-5,mu*.82)
        x=trial
        cycle+=1
    model.beta=BETA
    return best_x,best

def lock(model,x,M,ed,idx,out):
    # v9_lock in dictionary coordinates. A physical-row Lock would destroy
    # equality when several address rows use the same dictionary slot.
    start=time.monotonic()
    end=start+.90*LOCK_SECONDS
    nextlog=start
    free=model.nth-model.pinned
    for j,target in enumerate(counts(free),1):
        model.freeze(x,int(target))
        # Pace the local solves to the remaining wall budget. Even if behind,
        # finish all 500 stages, including a final fixed-grid weight polish.
        now=time.monotonic()
        portion=max(0.,end-now)/(501-j)
        deadline=now+max(.1,portion)
        x=model.lbfgs(x,640 if j==500 else 220,deadline=math.inf if j==500 else deadline)
        if j in (1,83,166,250,333,400,450,499):x=model.lm(x,cg=48,mu=.0004)
        model.check_pin(x)
        if time.monotonic()>=nextlog or j==500:
            ec,_,_=audit(model,x,M,ed,idx)
            event(out,'v9_lock',elapsed_s=round(time.monotonic()-start,2),stage=j,
                  locked_free=int(target),beta=model.beta,e2_mHa=ec)
            nextlog=time.monotonic()+30
            save(out/'lock.npz',x=model.host(x),active=model.host(model.active),
                 guide=model.host(model.guide),stage=j,tree_edges=ed,ids=idx)
    x,stats=relock(model,x)
    event(out,'second_pass',**stats)
    save(out/'relock.npz',x=model.host(x),active=model.host(model.active),tree_edges=ed,ids=idx)
    return frozen_words(model,x,ed,idx),model.host(model.split(x)[1]).astype(float)

def fit_tied(raw,co,words,idx,W,pinned_h,out,steps=380):
    ed=raw.e
    q=words[idx].copy()
    q.setflags(write=False)
    rows=co.decode(q[:76],ed)
    U=co.decode(q[76:],ed).reshape(*W.shape[:2],76)
    raw.prev=None
    W,o,_=raw.correct(U,W)
    y=co.tensor(U,W)
    # After W drift, fit the *old* H1 matrix in the new factor span.
    # Also test the fresh physical offset. Angles never participate in fit.
    rhs=co.pack(raw.base-pinned_h)-o.ravel()@y
    delta=np.linalg.solve(y@y.T+1e-5*np.eye(len(y)),y@rhs)
    choices=[]
    def screen(w,z):
        Y=co.tensor(U,w)
        m,_=co.summary(raw,Y,w,z,rows)
        m['e2_mHa']=1000*np.linalg.norm(Y.T@Y-raw.M)
        m={k:float(v) for k,v in m.items()}
        assert all(math.isfinite(v) for v in m.values())
        return m
    def key(m):
        a,b=m['e1_mHa'],m['e2_mHa']
        valid=m['E_gap']>3.914898 and m['Lambda']>49 and m['E_gap']<2*m['Lambda']
        return (not valid,max(a,b)>20,a>19.5,max(a-19.5,b-20,0),m['lambda_eff'],max(a,b))
    def consider(w,z,label):
        m=screen(w,z)
        choices.append((key(m),w.copy(),z.copy(),m))
        event(out,'tied_fit',trial=label,**m)
    for k in (0.,.5,1.):
        z=o+k*delta.reshape(o.shape)
        z=co.absorb_one(raw,y,W,z,rows,cut=.01915)
        wt,ot=co.gap_retract(raw,y,W,z)
        consider(wt,ot,'offset_'+str(k))
    _,w,o,_=min(choices,key=lambda a:a[0])
    for eta in ETAS:
        w,o,_=co.fit(raw,q,w,o,steps,14.,eta,.01925)
        check_gather(words,idx,q)
        consider(w,o,eta)
    _,w,o,m=min(choices,key=lambda a:a[0])
    return w,o,m

def worker(tag,out,backup):
    import torch as t
    t.set_num_threads(1)
    t.set_default_dtype(t.float32)
    t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    assert not t.is_autocast_enabled() and not t.backends.cuda.matmul.allow_tf32
    if not t.cuda.is_available() or 'A100' not in t.cuda.get_device_name(0):
        raise RuntimeError('A100 CUDA runtime required')
    os.environ['COUPLED_GPU']='1'
    K,shape,idx=layout(tag)
    warm,pinned=budgets(K)
    rec=dict(tag=tag,K=K,shape=list(shape),A=len(idx),strict_fp32=True,verified_circuits=False,
             gate_mHa=GATE,warm_s=warm,pinned_s=pinned,continuous_s=warm+pinned,beta=BETA,lock_stages=500)
    event(out,'start',gpu=t.cuda.get_device_name(0),**rec)
    raw=Chemistry(ROOT)
    raw.M=M=np.load(ROOT/'M.npy',mmap_mode='r')
    D,W,idx,trees,rec['source']=initialize(ROOT,backup,tag,out,M,co)
    target=t.as_tensor(np.array(M,dtype='f8'),device='cuda')
    def make(D,W,ed):
        model=Model(t,ed,D,W,idx[76:],target)
        x=model.join(model.array(inverse(D,ed)),model.array(W))
        assert x.dtype==t.float32 and target.dtype==t.float64
        return model,x
    ed=trees[0]
    model,x=make(D,W,ed)
    x,ec=descent(model,x,M,ed,idx,warm,'h2only',out)
    rec['e_c_h2only_mHa']=ec
    event(out,'continuous_done',e_c_h2only_mHa=ec)
    _,D,W=audit(model,x,M,ed,idx)
    U=physical(D,W,idx)
    W,o,_=raw.correct(U,W)
    ed,q,W,o,pinned_h,pin_error=prepare_pin(raw,co,U,W,o,trees,out)
    rec.update(pin_e1_mHa=pin_error,pin_target_met=pin_error<=16,free_rows=K-76)
    # Preserve the old Y as far as the new spans allow, then free all W.
    D[idx[:76]]=decode(q,ed)
    if K==512:W=refit_span(physical(D,W,idx),U,W)
    else:assert np.array_equal(physical(D,W,idx),U)
    model,x=make(D,W,ed)
    model.pin(x,idx[:76],q)
    save(out/'pin.npz',words=q,h1_prime=pinned_h,tree_edges=ed,ids=idx,offset=o)
    x,rec['e_c_pinned_mHa']=descent(model,x,M,ed,idx,pinned,'pinned',out)
    model.check_pin(x)
    event(out,'pinned_done',e_c_pinned_mHa=rec['e_c_pinned_mHa'],threshold_mHa=GATE)
    if rec['e_c_pinned_mHa']>GATE:
        event(out,'gate_skip',e_c_pinned_mHa=rec['e_c_pinned_mHa'],threshold_mHa=GATE)
        return dict(rec,status='skipped_pinned_gate',locked=False)
    words,W=lock(model,x,M,ed,idx,out)
    assert np.max(1-abs((decode(words[idx[:76]],ed)*decode(q,ed)).sum(1)))<1e-12
    raw.e=ed
    W,o,metrics=fit_tied(raw,co,words,idx,W,pinned_h,out)
    p=out/'candidate.npz'
    export(p,raw.fixed,ed,idx,words,W,o)
    dictionary(out,ed,idx,words,W,o)
    result=replay(p)
    rec.update(status='locked',locked=True,decoupled_h1=False,metrics=metrics,raw=result,
               e1_target_met=result['metrics']['error_1']<=.0195,exact_gather=True,etas=list(ETAS),target_gap=AIM)
    # The control only replaces H1. Preserve the final W, offsets and H2 words.
    Y=co.tensor(physical(decode(words,ed),W,idx),W)
    H=raw.base-co.unpack(o.ravel()@Y)
    free=co.one_grid(H,ed)
    free,_,_=co.polish_one(H,free,ed,rounds=14)
    ctrl=out/'candidate_decoupled_h1.npz'
    export(ctrl,raw.fixed,ed,idx,words,W,o,free)
    rec['diagnostic']=dict(decoupled_h1=True,raw=replay(ctrl))
    event(out,'complete',chemistry_pass=result['chemistry_pass'],**metrics)
    return rec

def main():
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument('--worker',choices=TASKS)
    cli.add_argument('--workers',type=int,choices=(1,2,3),default=3)
    cli.add_argument('--backup',type=Path)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--cpu',action='store_true')
    args,_extra=cli.parse_known_args()
    if args.smoke!=args.cpu or (args.smoke and args.worker):cli.error('Use --smoke --cpu together, without --worker')
    bundle=ROOT
    if CPU and not (bundle/'M.npy').is_file():
        bundle=ROOT.parent/'chem_v10_146_rtx5050_r9_r8_lowA_sub243m'

    official=ROOT.parent.parent/'data/official/verifiers'
    if CPU and official.is_dir():sys.path.insert(0,str(official))
    assert digest(bundle/'M.npy')==M_SHA
    assert digest(bundle/'context.npz')=='187b9b05959e58025ad0fe229fcb65898e440381f77fe4f4fa36ed9469054c30'
    configure_physics()
    if args.smoke:return smoke(bundle,args.backup)
    backup=args.backup or (DRIVE if ROOT==COLAB or DRIVE.is_dir() else None)
    if args.worker:
        out=ROOT/'runs'/JOB/args.worker
        out.mkdir(exist_ok=True,parents=True)
        os.environ['TITAN_OUTPUT']=str(out)
        try:
            rec=worker(args.worker,out,backup)
        except Exception as exc:
            event(out,'error',reason=repr(exc),traceback=traceback.format_exc())
            dump(out/'result.json',dict(tag=args.worker,status='error',reason=repr(exc)))
            raise
        dump(out/'result.json',rec)
        return
    queue(args.workers,backup)

if __name__=='__main__':main()
