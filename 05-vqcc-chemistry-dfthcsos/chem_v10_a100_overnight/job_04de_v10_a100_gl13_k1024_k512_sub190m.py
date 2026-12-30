# SPDX-License-Identifier: Apache-2.0
"""04dc0. Strict FP32 shared-dictionary FeMoCo queue job, derived from #160 and 04db.
Run without arguments on Colab. Windows only supports --smoke --cpu.
Every H1 and H2 occurrence is gathered from a single 7-bit car5 dictionary.
Only the explicitly decoupled diagnostic is exempt. No circuit submission.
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
JOB='V10_job04de_gl13_k1024_k512_sub190m'
WAVES=(('K1024_14_95_29','K512_80_95_5','K512_60_127_7'),)
TASKS=sum(WAVES,())
PREVIOUS=('V10_job04db_strict_fp32_sub243m','V10_job04e_prefix_relax_l12_sub235m',
          'V10_job04c_deep_b111_b127_b95','V10_job04b_b95_b111_sota_killer')
CONT_SECONDS,RELAX_SECONDS,LOCK_SECONDS=2400,300,1000
GATE,AIM=16.5,3.914906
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
        assert flag.value&4 and hi.value<=215000000
        buf=(ct.c_size_t*11)()
        assert ct.windll.psapi.GetProcessMemoryInfo(proc,buf,ct.sizeof(buf))
        assert buf[1]<=220000000 and 'torch' not in sys.modules
        return dict(pid=os.getpid(),argv=sys.argv,cap_requested=185000000,cap_effective=hi.value,peak_rss_bytes=buf[1],torch_imported=False)
    def finish():
        (ROOT/'logs').mkdir(exist_ok=True)
        with (ROOT/'logs/peak.jsonl').open('a') as f:print(json.dumps(memory()),file=f)
    atexit.register(finish)
else:
    def memory():
        import resource
        return dict(peak_rss_bytes=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch_imported='torch' in sys.modules)
import numpy as np
BETA=5e-7
STEP=math.pi/64
M_SHA='2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e'
FCI_SHA='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,**data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,**data)
    tmp.replace(path)
def dump(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(path)
GL_OPS={
    (512,7696):((1,5),(9,0),(12,3),(1,7),(9,11),(9,1),(3,4),(10,2),(9,11),(0,3),(4,8),(1,7),(2,4),(1,11),(4,0),(10,9),(12,7),(9,5),(2,4),(0,12),(4,2),(3,7),(9,12),(12,9),(8,3),(11,6),(4,5)),
    (512,7676):((5,6),(4,3),(1,6),(8,10),(10,6),(9,12),(7,9),(7,6),(7,8),(7,11),(5,8),(6,12),(1,4),(2,8),(1,2),(12,7),(8,1),(6,2),(7,4),(3,5),(6,5),(5,10),(6,9),(7,5),(12,10),(11,12),(12,3),(11,1),(6,12),(9,0),(0,1),(2,3),(8,1),(4,2),(8,12),(7,2),(6,8),(3,10),(8,6)),
}
def gl_ops(K,A):
    k=(K-1).bit_length()
    if (K,A) in GL_OPS:return GL_OPS[(K,A)]
    if K not in (512,1024) or not 76<=A<=2048:raise ValueError((K,A))
    return tuple((j,i) for j in range(k,11) for i in [4+(j-k)%3,(j-k)%4])
def address(K,A):
    ops=gl_ops(K,A)
    a=np.arange(A,dtype=np.int64)
    for j,i in ops:a^=((a>>j)&1)<<i
    ids=a&(K-1)
    assert ids.max()<K and len(set(ids[:76]))==76
    return ids
def counts(n):
    schedule=np.rint(np.r_[np.geomspace(12,15000,310),np.geomspace(15001,n,190)]).astype(int)
    for i in range(1,len(schedule)):schedule[i]=max(schedule[i-1]+1,schedule[i])
    assert len(schedule)==500 and schedule[-1]==n and min(np.diff(schedule))>0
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
    def fg(self,x):
        st=self.state(x);th,w,*_,y=st
        E=y.T@y-self.M;g=self.adjoint(st,y@E)
        gt,gw=self.split(g)
        soft=self.xp.sqrt(w*w+1e-8);norm=soft.sum(1);m=w.sum(1)
        val=.25*(E*E).sum()+.5*self.beta*((norm+m)*(norm-m)).sum()
        gw+=self.beta*(norm[:,None,:]*w/soft-m[:,None,:])
        val+=(self.guide*self.xp.sin(64*th)**2).sum()/4096
        gt+=self.guide*self.xp.sin(128*th)/64*self.active
        return float(val),g,st
    def metric(self,st):
        _,w,d,amp,*_=st
        u=d[self.ix].reshape(self.shape[0],self.shape[1],self.n)
        H=w.swapaxes(-1,-2)@(u@u.swapaxes(-1,-2))**2@w
        mass=self.scatter((w*(w@H)).sum(-1).reshape(-1,1))
        h=2*self.xp.abs(mass)*amp**2
        diag=H.diagonal(axis1=1,axis2=2) if self.cpu else H.diagonal(dim1=1,dim2=2)
        return h,self.join(self.active/(h+1e-8),self.xp.ones_like(w)/(diag[:,None,:]+.00065))
    def lm(self,x,cg=18,mu=.003):
        # E = Y'Y-M. J_E' J_E / 2 applied matrix-free in factor coordinates.
        f,g,st=self.fg(x);y=st[-1]
        _,pre=self.metric(st)
        r=-g;z=pre*r;v=self.copy(z);rho=r@z;h=0*g
        yy=y@y.T
        for _ in range(cg):
            dy=self.jvp(st,v)
            hv=self.adjoint(st,(y@dy.T)@y+yy@dy)+mu*v/(pre+1e-12)
            den=float(v@hv)
            if not math.isfinite(den) or den<=1e-24:break
            eta=rho/den;h+=eta*v;r-=eta*hv;z=pre*r
            nr=r@z
            if float(nr)<1e-22:break
            v=z+nr/rho*v;rho=nr
        for k in range(10):
            q=x+(2.**-k)*h
            if self.fg(q)[0]<f:return q
        return x
    def lbfgs(self,x,n,deadline=math.inf):
        f,g,st=self.fg(x);_,pre=self.metric(st);history=[]
        for _ in range(n):
            if time.monotonic()>=deadline:break
            v=self.copy(g);alphas=[]
            for a,b,ab in reversed(history):
                alpha=(a@v)/ab;alphas.append(alpha);v-=alpha*b
            v*=pre
            for a,b,ab in history:v+=a*(alphas.pop()-(b@v)/ab)
            slope=float(g@v)
            if not math.isfinite(slope) or slope<=0:
                v=pre*g;history=[];slope=float(g@v)
                if not math.isfinite(slope) or slope<=0:break
            for k in range(16):
                q=x-(2.**-k)*v;fn,gn,_=self.fg(q)
                if fn<f-.0001*(2.**-k)*slope:break
            else:break
            a=q-x;b=gn-g;ab=a@b
            if float(ab)>1e-19:history=(history+[(a,b,ab)])[-12:]
            x,f,g=q,fn,gn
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
    def freeze(self,x,target):
        # v9_lock priority and guide applied exactly once per unique dictionary angle.
        h,_=self.metric(self.state(x));th,_=self.split(x)
        v=th/STEP;q=v.round();dist=abs(v-q)
        if self.cpu:
            prio=np.where(self.active>0,h*np.maximum(1.025-2*dist,.005)**.67,-1)
            n=target+self.pinned-int((1-self.active).sum())
            assert 0<n<=self.nth-self.pinned
            take=np.argpartition(-prio.ravel(),n-1)[:n];cut=max(float(prio.ravel()[take].min()),1e-20)
        else:
            prio=(h*(1.025-2*dist).clamp_min(.005)**.67).masked_fill(self.active==0,-1)
            n=target+self.pinned-int((1-self.active).sum())
            assert 0<n<=self.nth-self.pinned
            vals,take=self.xp.topk(prio.reshape(-1),n,sorted=False);cut=vals.min().clamp_min(1e-20)
        th.reshape(-1)[take]=(q.reshape(-1)[take]%128)*STEP
        self.active.reshape(-1)[take]=0
        rate=min(.078,max(.00045,.004*(target/(self.nth-self.pinned)/.02)**.74))
        self.guide=rate*h*(h/(h+cut))**3*self.active
def replay_many(paths):
    import raw_check
    assert digest(raw_check.ref.PACKAGED_FCIDUMP)==FCI_SHA
    memory()
    raw_check.run(paths)
    records=[]
    for path in paths:
        r=json.loads(path.with_suffix('.raw.json').read_text())
        assert r['sha256']==digest(path)
        records.append(r)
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
    assert all(len(set(row))==b for row in ix) and len(set(ix.flat))==K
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
    # Sign-invariant weighted principal direction of each bucket's projector sum.
    ix=idx[76:].reshape(W.shape[:2])
    u=U.reshape(-1,76)
    g=np.sum(W**2,axis=2).ravel()
    D=np.empty((K,76))
    for j in range(K):
        rows=np.flatnonzero(idx[76:]==j)
        m=u[rows]*np.sqrt(np.maximum(g[rows,None],1e-20))
        D[j]=np.linalg.svd(m,full_matrices=False)[2][0]
    return D,refit_span(D[ix],U,W)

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
            folder=base/sub/name
            if not folder.is_dir():continue
            yield from sorted(folder.glob('continuous/*.npz'))
            yield from sorted(folder.glob('*.npz'))
    yield root/'checkpoints/100.npz'

def initialize(root,backup,tag,out,M,co):
    K,shape,idx=layout(tag)
    src=None
    best=math.inf
    trees=[]
    for p in candidates(root,backup,shape):
        if not p.is_file():continue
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

def choose_h1(raw,co,U,W,o,trees,out,rounds=260):
    # Score real fixture trees on the actual one-body eigensystem. If the
    # native annealer is absent, use portable grid + coordinate optimization.
    y=packed(U,W)
    h=raw.base-co.unpack(o.ravel()@y)
    ev,V=np.linalg.eigh(h)
    V=V.T
    def trial(ed):
        q=(np.rint(inverse(V,ed)/STEP).astype(int)%128).astype('u1')
        rows=decode(q,ed)
        return float(np.linalg.norm((rows.T*ev)@rows-h)),ed,q
    loss,ed,q=min(map(trial,trees),key=lambda z:z[0])
    try:
        from joint_tree_1body import solve_one
        from shared_residue import plan
        import onebody_residue
        binary='moves.dll' if os.name=='nt' else 'moves.so'
        if not Path(onebody_residue.__file__).with_name(binary).is_file():raise FileNotFoundError(binary)
        q,o,_=solve_one(h,ed,np.zeros((76,5),int),plan(0,levels=[]),W,o,y,raw.g0,
                        bits=7,seed=163,rounds=rounds,limit=46.99998)
        q=(np.asarray(q,dtype=int)%128).astype('u1')
    except (ImportError,OSError,ArithmeticError,ValueError,RuntimeError,AssertionError) as exc:
        event(out,'portable_one_body',reason=str(exc))
        q=co.one_grid(h,ed)
    h=raw.base-co.unpack(o.ravel()@y)
    q,rows,err=co.polish_one(h,q,ed,rounds=12)
    if err>.016:
        o=co.absorb_one(raw,y,W,o,rows,cut=.01590)
        h=raw.base-co.unpack(o.ravel()@y)
        q,rows,err=co.polish_one(h,q,ed,rounds=10)
    event(out,'h1_quantized',initial_round_mHa=1000*loss,pin_mHa=1000*float(err),target_met=bool(err<=.016))
    return ed,q,o,h,1000*float(err)

def prepare_pin(raw,co,U,W,o,trees,out,rounds=260):
    y=co.tensor(U,W)
    best=None
    for kappa in (.4,.75,1.5):
        z=co.soften(raw,y,o,kappa)
        wt,ot=co.gap_retract(raw,y,W,z)
        ed,q,ot,h,err=choose_h1(raw,co,U,wt,ot,trees,out,rounds=rounds)
        if best is None or err<best[-1]:best=ed,q,wt,ot,h,err
        if err<=16:break
    return best

def sync_dir(src,dst):
    if dst is None:return
    # Only the parent writes the mirror, including the periodic snapshots.
    # Publish summary last. An interrupted write cannot replace a complete file.
    files=sorted(src.rglob('*'),key=lambda p:(p.name=='summary.json',p.name=='result.json',str(p)))
    for p in files:
        if p.is_symlink() or not p.is_file() or p.suffix not in ('.npz','.json','.jsonl','.npy'):continue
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
                continuous_s=CONT_SECONDS,relax_s=RELAX_SECONDS,gate_mHa=GATE,lock_stages=500,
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
                    print('DONE',tag,rec['status'],rec.get('e_c_h2only_mHa'),flush=True)
                    mirror()
    finally:
        stop.set()
        t.join()
        mirror(final=True)
    if any(v['rc'] or v['status']=='error' for v in info['tasks'].values()):raise SystemExit(1)

def smoke(bundle):
    import coupled as co
    from chemistry import Chemistry
    base=ROOT.parent/'chem_v10_160_cpu_gl11_dict_sub190m_breakthrough'/'chem'
    tag='K512_14_95_29'
    root=ROOT/'smoke'/JOB
    dest=ROOT/'smoke'/'mirror'/JOB
    out=root/tag
    out.mkdir(exist_ok=True,parents=True)
    os.environ['TITAN_OUTPUT']=str(out)
    os.environ['COUPLED_GPU']='0'
    co.AIM=AIM
    rng=np.random.default_rng(163)
    checks={}
    for task in TASKS:
        K,(r,b,c),idx=layout(task)
        words=rng.integers(128,size=(K,75),dtype='u1')
        check_gather(words,idx,words[idx])
        schedule=counts((K-76)*75)
        checks[task]=dict(A=len(idx),K=K,shape=[r,b,c],within_group_collisions=0,h1_collisions=0,
                          gathered=len(idx),unique_h2_ids=len(np.unique(idx[76:])),free_angles=int(schedule[-1]))
    K,shape,idx=layout(tag)
    with np.load(base/'base_11_127_37.npz',allow_pickle=False) as z:f=dict(z)
    with np.load(base/'A_512_14_95_29.npz',allow_pickle=False) as z:
        D,W=z['D'].astype(float),z['W'].astype(float)
        assert np.array_equal(z['ix'].ravel(),idx[76:]) and np.array_equal(z['H'],idx[:76])
        o=z['H2_I']-W.sum(1)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    raw=Chemistry()
    # Test the pin solver on a real passing control with physical offsets.
    fw=f['W'].astype(float)
    fo=f['H2_I']-fw.sum(1)
    ed,q,wt,ot,h,pin_err=prepare_pin(raw,co,directions(f),fw,fo,[f['tree_edges'].astype(int)],out,rounds=20)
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
    ix=idx[76:].reshape(shape[:2])
    sample=np.array([ix[0,:12],ix[-1,:12],ix[0,:12],idx[:12]])
    W0=W[:4,:12,:2].astype('f4').copy()
    W0*=.1/np.linalg.norm(W0)
    z=Model(np,ed,D,W0,sample,np.zeros((2926,2926),'f4'),True)
    x=z.join(z.array(inverse(D,ed)),W0)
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
    z.pin(x,idx[:76],q)
    tied_dot=dot_check()
    f0=z.fg(x)[0]
    x=z.lm(x,5)
    z.check_pin(x)
    f1=z.fg(x)[0]
    x=z.lbfgs(x,5)
    z.check_pin(x)
    f2=z.fg(x)[0]
    assert f2<f1<f0
    for j,target in enumerate(counts(z.nth-z.pinned),1):
        z.freeze(x,int(target))
        z.check_pin(x)
        assert int(z.active.sum())==z.nth-z.pinned-target
    words=frozen_words(z,x,ed,idx)
    assert np.max(1-abs((decode(words[idx[:76]],ed)*decode(q,ed)).sum(1)))<1e-12
    del z,x
    control=out/'control.npz'
    save(control,**f)
    p=out/'candidate.npz'
    export(p,f,ed,idx,words,W,o)
    dictionary(out,ed,idx,words,W,o)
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
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']==''
    event(out,'smoke_complete',drift_mHa=drift)
    rec=dict(tag=tag,status='smoke',control=ctrl,compressed=r0,roundtrip=r1,drift_mHa=drift,
             address_checks=checks,stages=500,pinned_rows=76,pin_bitwise_checks=502,control_pin_mHa=pin_err,control_fit_trials=fit_trials,
             free_adjoint=free_dot,pinned_adjoint=tied_dot,objective=[f0,f1,f2],memory=memory())
    dump(out/'result.json',rec)
    info=summary(3)
    record(root,info,tag,rec)
    sync_dir(root,dest)
    sync_dir(root,dest)
    for path in root.rglob('*'):
        if path.is_file():assert digest(path)==digest(dest/path.relative_to(root))
    assert json.loads((dest/'summary.json').read_text())==info
    assert not list(dest.rglob('*.syncing'))
    rec.update(memory=memory(),atomic_sync=True,exact_summary=True,torch_imported='torch' in sys.modules)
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
    # Pure H2 expressivity measurement. The v9 weight penalty starts at lock.
    model.beta=0.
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
                     **({'e_c_h2only_mHa':ec} if phase=='h2only' else {}))
            event(out,phase,elapsed_s=round(now-start,2),cycle=cycle,mu=mu,e_c_mHa=ec,best_mHa=best)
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
    end=start+LOCK_SECONDS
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
    import coupled as co
    from chemistry import Chemistry
    t.set_num_threads(1)
    t.set_default_dtype(t.float32)
    t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    assert not t.is_autocast_enabled() and not t.backends.cuda.matmul.allow_tf32
    if not t.cuda.is_available() or 'A100' not in t.cuda.get_device_name(0):
        raise RuntimeError('A100 CUDA runtime required')
    os.environ['COUPLED_GPU']='1'
    co.AIM=AIM
    K,shape,idx=layout(tag)
    rec=dict(tag=tag,K=K,shape=list(shape),A=len(idx),strict_fp32=True,verified_circuits=False,
             gate_mHa=GATE,continuous_s=CONT_SECONDS,relax_s=RELAX_SECONDS,lock_stages=500)
    event(out,'start',gpu=t.cuda.get_device_name(0),**rec)
    raw=Chemistry()
    raw.M=M=np.load(ROOT/'M.npy',mmap_mode='r')
    D,W,idx,trees,rec['source']=initialize(ROOT,backup,tag,out,M,co)
    target=t.as_tensor(M.astype('f4'),device='cuda')
    def make(D,W,ed):
        model=Model(t,ed,D,W,idx[76:],target)
        x=model.join(model.array(inverse(D,ed)),model.array(W))
        assert x.dtype==target.dtype==t.float32
        return model,x
    ed=trees[0]
    model,x=make(D,W,ed)
    x,ec=descent(model,x,M,ed,idx,CONT_SECONDS,'h2only',out)
    rec['e_c_h2only_mHa']=ec
    event(out,'continuous_done',e_c_h2only_mHa=ec)
    if ec>GATE:
        event(out,'gate_skip',e_c_h2only_mHa=ec,threshold_mHa=GATE)
        return dict(rec,status='skipped_h2_gate',locked=False)
    _,D,W=audit(model,x,M,ed,idx)
    U=physical(D,W,idx)
    W,o,_=raw.correct(U,W)
    ed,q,W,o,pinned_h,pin_error=prepare_pin(raw,co,U,W,o,trees,out)
    rec.update(pin_e1_mHa=pin_error,pin_target_met=pin_error<=16,free_rows=K-76)
    # Preserve the old Y as far as the new spans allow, then free all W.
    D[idx[:76]]=decode(q,ed)
    W=refit_span(physical(D,W,idx),U,W)
    model,x=make(D,W,ed)
    model.pin(x,idx[:76],q)
    save(out/'pin.npz',words=q,h1_prime=pinned_h,tree_edges=ed,ids=idx,offset=o)
    x,rec['e_c_pinned_mHa']=descent(model,x,M,ed,idx,RELAX_SECONDS,'pinned',out)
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
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--worker',choices=TASKS)
    cli.add_argument('--workers',type=int,choices=(1,2,3),default=3)
    cli.add_argument('--backup',type=Path)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--cpu',action='store_true')
    args,_extra=cli.parse_known_args()
    if args.smoke!=args.cpu or (args.smoke and args.worker):cli.error('Use --smoke --cpu together, without --worker')
    bundle=ROOT
    if CPU and not (bundle/'raw_check.py').is_file():
        bundle=ROOT.parent/'chem_v10_146_rtx5050_r9_r8_lowA_sub243m'
    sys.path.insert(0,str(bundle))
    official=ROOT.parent.parent/'data/official/verifiers'
    if CPU and official.is_dir():sys.path.insert(0,str(official))
    assert digest(bundle/'M.npy')==M_SHA
    assert digest(bundle/'context.npz')=='187b9b05959e58025ad0fe229fcb65898e440381f77fe4f4fa36ed9469054c30'
    if args.smoke:return smoke(bundle)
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
