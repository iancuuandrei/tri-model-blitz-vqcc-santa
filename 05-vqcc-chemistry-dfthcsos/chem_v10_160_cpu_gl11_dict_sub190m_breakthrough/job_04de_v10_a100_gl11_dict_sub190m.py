# SPDX-License-Identifier: Apache-2.0
"""04de. Compressed DFTHC research job, one process, one Colab A100.
Run --bundle <standard v9 raw_check and M directory> --seed <A_* or cont_* npz>
    --fixture <real 7-bit candidate with tree_edges> [--decouple-h1].
If --seed is omitted, initialize by merging --fixture's projectors and refitting W.
No Drive access or submission. Results are local. Only raw_check can mark chemistry passing.
Windows: --smoke --cpu only. The shared NumPy test path never loads a GPU framework.
"""
from __future__ import annotations
import os,sys,atexit,ctypes as ct,argparse,hashlib,math,json,time
from pathlib import Path
assert __debug__
ROOT=Path(__file__).resolve().parent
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
def address(K,A):
    k=(K-1).bit_length()
    if K not in (256,512,768,1024) or A>2048:raise ValueError((K,A))
    ops=[(8,10),(10,8),(8,10),(8,9),(9,8),(8,9),(10,6)] if K==768 else [(j,i) for j in range(k,11) for i in [4+(j-k)%3,(j-k)%4]]
    a=np.arange(A)
    for j,i in ops:a^=(a>>j&1)<<i
    ids=a%(1<<k)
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
def start_data(args,fixture):
    e=fixture['tree_edges'].astype(int)
    if args.seed:
        with np.load(args.seed,allow_pickle=False) as z:
            d,W=z['D'],z['W'];K=len(d)
            idx=address(K,76+W.shape[0]*W.shape[1])
            assert np.array_equal(idx[76:].reshape(W.shape[:2]),z['ix']) and np.array_equal(idx[:76],z['H'])
    else:
        W=fixture['W'].copy();K=args.K
        idx=address(K,76+W.shape[0]*W.shape[1])
        u=decode(fixture['angle_words'][76:],e)
        g=np.sum(W**2,axis=2).ravel()
        d=np.zeros((K,76));tot=np.zeros(K)
        for i in np.argsort(-g):
            j=idx[76+i]
            d[j]+=np.where(d[j]@u[i]<0,-g[i],g[i])*u[i];tot[j]+=g[i]
        misses=np.where(tot==0)[0];d[misses]=u[np.argsort(-g)[:len(misses)]]
        d/=np.linalg.norm(d,axis=1)[:,None]
        # Fit each old factor in its assigned dictionary span.
        for r,ix in enumerate(idx[76:].reshape(W.shape[:2])):
            b=len(ix);U=d[ix];X=u[r*b:(r+1)*b]
            W[r]=np.linalg.solve((U@U.T)**2+1e-6*np.eye(b),(U@X.T)**2@W[r])
    assert all(len(set(row))==len(row) for row in idx[76:].reshape(W.shape[:2]))
    return e,d,W,idx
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
        val=.25*(E*E).sum()+.5*BETA*((norm+m)*(norm-m)).sum()
        gw+=BETA*(norm[:,None,:]*w/soft-m[:,None,:])
        val+=(self.guide*self.xp.sin(64*th)**2).sum()/4096
        gt+=self.guide*self.xp.sin(128*th)/64*self.active
        return float(val),g,st
    def metric(self,st):
        _,w,d,amp,*_=st
        u=d[self.ix].reshape(self.shape[0],self.shape[1],self.n)
        H=w.swapaxes(-1,-2)@(u@u.swapaxes(-1,-2))**2@w
        mass=self.scatter((w*(w@H)).sum(-1).reshape(-1,1))
        h=2*mass*amp**2
        diag=H.diagonal(axis1=1,axis2=2) if self.cpu else H.diagonal(dim1=1,dim2=2)
        return h,self.join(self.active/(h+1e-8),self.xp.ones_like(w)/(diag[:,None,:]+.00065))
    def lm(self,x,cg=18,mu=.003):
        # E = Y'Y-M. J_E' J_E / 2 applied matrix-free in factor coordinates.
        f,g,st=self.fg(x);y=st[-1]
        _,pre=self.metric(st)
        r=-g;z=pre*r;v=self.copy(z);rho=r@z;h=0*g
        for _ in range(cg):
            dy=self.jvp(st,v)
            hv=self.adjoint(st,(y@dy.T)@y+(y@y.T)@dy)+mu*v/(pre+1e-12)
            den=float(v@hv)
            if den<=1e-24:break
            eta=rho/den;h+=eta*v;r-=eta*hv;z=pre*r
            nr=r@z
            if float(nr)<1e-22:break
            v=z+nr/rho*v;rho=nr
        for k in range(10):
            q=x+(2.**-k)*h
            if self.fg(q)[0]<f:return q
        return x
    def lbfgs(self,x,n):
        f,g,st=self.fg(x);_,pre=self.metric(st);history=[]
        for _ in range(n):
            v=self.copy(g);alphas=[]
            for a,b,ab in reversed(history):
                alpha=(a@v)/ab;alphas.append(alpha);v-=alpha*b
            v*=pre
            for a,b,ab in history:v+=a*(alphas.pop()-(b@v)/ab)
            slope=float(g@v)
            if not math.isfinite(slope) or slope<=0:
                v=pre*g;history=[];slope=float(g@v)
            for k in range(16):
                q=x-(2.**-k)*v;fn,gn,_=self.fg(q)
                if fn<f-.0001*(2.**-k)*slope:break
            else:break
            a=q-x;b=gn-g;ab=a@b
            if float(ab)>1e-19:history=(history+[(a,b,ab)])[-12:]
            x,f,g=q,fn,gn
        return x
    def freeze(self,x,target):
        # v9_lock priority and guide applied exactly once per unique dictionary angle.
        h,_=self.metric(self.state(x));th,_=self.split(x)
        v=th/STEP;q=v.round();dist=abs(v-q)
        if self.cpu:
            prio=np.where(self.active>0,h*np.maximum(1.025-2*dist,.005)**.67,-1)
            n=target-int((1-self.active).sum())
            take=np.argpartition(-prio.ravel(),n-1)[:n];cut=max(float(prio.ravel()[take].min()),1e-20)
        else:
            prio=(h*(1.025-2*dist).clamp_min(.005)**.67).masked_fill(self.active==0,-1)
            n=target-int((1-self.active).sum())
            vals,take=self.xp.topk(prio.reshape(-1),n,sorted=False);cut=vals.min().clamp_min(1e-20)
        th.reshape(-1)[take]=q.reshape(-1)[take]*STEP
        self.active.reshape(-1)[take]=0
        rate=min(.078,max(.00045,.004*(target/self.nth/.02)**.74))
        self.guide=rate*h*(h/(h+cut))**3*self.active
def replay(path):
    import raw_check
    assert digest(raw_check.ref.PACKAGED_FCIDUMP)==FCI_SHA
    memory()
    raw_check.run([path])
    r=json.loads(path.with_suffix('.raw.json').read_text())
    assert r['sha256']==digest(path)
    return r
def export(out,fixture,edge,idx,ticks,W,offset,free=None):
    words=canonical(ticks,edge)
    a=words[idx].copy()
    if free is not None:a[:76]=free
    rows=decode(a[76:],edge).reshape(*W.shape[:2],76)
    save(out,angle_words=a,W=W,H2_I=offset+W.sum(1),tree_edges=edge,U=rows,
         brot=np.int64(7),Hsym_lower=fixture['Hsym_lower'],H1_I=fixture['H1_I'])
    return words
def smoke(args,f,ed,d,W,idx):
    # Run the same JVP, adjoint, LM, L-BFGS, priority and gather code as the accelerator backend.
    rng=np.random.default_rng(160)
    ix=idx[76:].reshape(W.shape[:2])
    sample=np.array([ix[0,:12],ix[-1,:12],ix[0,:12]])
    W0=np.asarray(W[:3,:12,:2],dtype='f4').copy()
    W0*=.1/np.linalg.norm(W0)
    th=chart(d,ed,np.zeros((len(d),5),'u1'))*STEP
    # The small test contains repeated indices by construction.
    z=Model(np,ed,d,W0,sample,np.zeros((2926,2926),'f4'),True)
    x=z.join(z.array(th),W0)
    st=z.state(x);a=z.array(rng.standard_normal(len(x)));b=z.array(rng.standard_normal(st[-1].shape))
    lhs=float(np.sum(z.jvp(st,a)*b));rhs=float(a@z.adjoint(st,b))
    assert abs(lhs-rhs)<2e-5*max(1.,abs(lhs),abs(rhs))
    f0=z.fg(x)[0];x=z.lm(x,3);f1=z.fg(x)[0];x=z.lbfgs(x,2);f2=z.fg(x)[0]
    assert f2<=f1<=f0 and f2<f0
    for target in counts(z.nth):z.freeze(x,int(target))
    assert not z.active.any()
    ticks=np.rint(z.split(x)[0]/STEP).astype(int)
    assert np.max(abs(z.split(x)[0]/STEP-ticks))<1e-4
    del z,x,st
    # Real uncompressed replay control and a compressed replay through independent serialization.
    ctrl=args.out/'baseline.npz';save(ctrl,**f)
    control=replay(ctrl)
    assert control['chemistry_pass']
    p=args.out/'gather.npz';q=args.out/'roundtrip.npz'
    if args.seed:
        with np.load(args.seed,allow_pickle=False) as seed:off=seed['H2_I']-W.sum(1)
    else:off=f['H2_I']-W.sum(1)
    dictionary=export(p,f,ed,idx,ticks,W,off)
    with np.load(p,allow_pickle=False) as z:blob=dict(z)
    # Construct each 11-bit address independently, without using the vectorized gather.
    ids=address(len(d),2048 if len(d)!=768 else len(idx))[:len(idx)]
    rebuilt=np.stack([dictionary[int(i)] for i in ids])
    assert np.array_equal(rebuilt,blob['angle_words'])
    blob['angle_words']=rebuilt;save(q,**blob)
    r0=replay(p);r1=replay(q)
    drift=max(abs(r0['metrics'][name]-r1['metrics'][name]) for name in ('error_1','error_2'))*1000
    assert drift==0 and 'torch' not in sys.modules
    rec=dict(control=control,compressed=r0,roundtrip=r1,drift_mHa=drift,K=len(d),A=len(idx),stages=500,
             adjoint_check=[lhs,rhs],objective=[f0,f1,f2],memory=memory())
    dump(args.out/'smoke.json',rec);print('SMOKE',drift,memory(),flush=True)
def gpu_main(args,fixture,ed,d,W,idx):
    # The GPU dependency is local to this branch. Disable reduced precision and TF32.
    import torch as t
    t.set_default_dtype(t.float32)
    t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if not t.cuda.is_available() or 'A100' not in t.cuda.get_device_name(0):
        raise RuntimeError('This job targets an A100')
    assert not t.is_autocast_enabled()
    M=t.as_tensor(np.load(args.bundle/'M.npy').astype('f4'),device='cuda')
    model=Model(t,ed,d,W,idx[76:],M)
    zero=np.zeros((len(d),5),'u1')
    start=chart(d,ed,zero)
    assert np.max(abs(abs(np.sum(decode(start,ed)*d,axis=1))-1))<2e-10
    x=model.join(model.array(start*STEP),model.array(W))
    assert x.dtype==M.dtype==t.float32
    first=1
    ck=args.out/'resume.npz'
    if args.resume:
        with np.load(ck,allow_pickle=False) as z:
            assert np.array_equal(ed,z['ed']) and np.array_equal(z['idx'],idx)
            x=model.array(z['x']);model.active=model.array(z['active']);model.guide=model.array(z['guide']);first=int(z['stage'])+1
    def audit(stage):
        y=model.state(x)[-1]
        loss=float(t.linalg.norm(y.T@y-M))*1000
        if not math.isfinite(loss):raise ArithmeticError('Nonfinite H2')
        print(json.dumps(dict(stage=stage,K=len(d),shape=list(W.shape),e2_mHa=loss,beta=BETA,active=int(model.active.sum()))),flush=True)
        save(ck,x=model.host(x),ed=ed,idx=idx,active=model.host(model.active),guide=model.host(model.guide),stage=stage)
    if first==1:
        for i in range(args.continuous):
            x=model.lbfgs(x,72)
            x=model.lm(x,cg=24,mu=max(.0004,.005*.82**i))
            if i%4==3:audit(0)
        audit(0)
    for j,target in enumerate(counts(model.nth),1):
        if j<first:continue
        model.freeze(x,int(target))
        x=model.lbfgs(x,args.steps if j<500 else 480)
        if j in (1,83,166,250,333,400,450,499):x=model.lm(x,cg=36,mu=.0004)
        if j%10==0 or j==1:audit(j)
    assert not bool(model.active.any())
    th,W=model.split(x)
    ticks=np.rint(model.host(th)/STEP).astype(int)
    assert abs(model.host(th)/STEP-ticks).max()<1.e-4
    W=model.host(W).astype(float)
    # FP64 replay boundary. Keep the final discrete D fixed while selecting physical offsets.
    q=canonical(ticks,ed);D=decode(q,ed);U=D[idx[76:]].reshape(*W.shape[:2],76)
    I,J=np.tril_indices(76);S=np.where(I==J,1.,np.sqrt(2.))
    Y=(W.transpose(0,2,1)@(U[:,:,I]*U[:,:,J]*S)).reshape(-1,len(I))
    with np.load(args.bundle/'context.npz',allow_pickle=False) as z:base,den=z['base'],z['d']
    offset=-(Y@den).reshape(W.shape[0],-1)
    free=None
    if args.decouple_h1:
        packed=offset.ravel()@Y
        h=np.zeros((76,76));h[I,J]=h[J,I]=packed/S
        V=np.linalg.eigh(base-h)[1].T
        free=canonical(np.rint(chart(V,ed,np.zeros((76,5),'u1'))).astype(int),ed)
    path=args.out/'candidate.npz'
    export(path,fixture,ed,idx,ticks,W,offset,free)
    save(args.out/'dictionary.npz',D=D,words=q,ix=idx[76:].reshape(W.shape[:2]),H=idx[:76],W=W,H2_I=offset+W.sum(1),decoupled_h1=args.decouple_h1)
    rec=replay(path)
    print(json.dumps(dict(raw=rec,decoupled_h1=args.decouple_h1,verified_circuits=False)),flush=True)
def main():
    parser=argparse.ArgumentParser()
    for flag in ('smoke','cpu','resume','decouple-h1'):parser.add_argument('--'+flag,action='store_true')
    for key in ('bundle','seed','fixture','out'):parser.add_argument('--'+key,type=Path)
    parser.add_argument('--K',type=int,choices=(256,512,1024),default=512)
    parser.add_argument('--continuous',type=int,default=32)
    parser.add_argument('--steps',type=int,default=104)
    args=parser.parse_args()
    if args.cpu!=args.smoke:parser.error('Use --smoke and --cpu together')
    args.bundle=(args.bundle or (ROOT if (ROOT/'raw_check.py').is_file() else ROOT.parent/'chem_v10_147_rtx5050_soft_suffix_prefix_relax_sub243m')).resolve()
    sys.path.insert(0,str(args.bundle))
    official=ROOT.parent.parent/'data/official/verifiers'
    if official.is_dir():sys.path.insert(0,str(official))
    args.out=(args.out or ROOT/('smoke' if CPU else 'job04de_output')).resolve()
    args.out.mkdir(exist_ok=True,parents=True)
    if not args.fixture:args.fixture=ROOT/'chem/base_11_127_37.npz'
    if args.smoke and args.seed is None and (ROOT/'chem/A_512_12_111_33.npz').exists():args.seed=ROOT/'chem/A_512_12_111_33.npz'
    assert digest(args.bundle/'M.npy')==M_SHA
    assert digest(args.bundle/'context.npz')=='187b9b05959e58025ad0fe229fcb65898e440381f77fe4f4fa36ed9469054c30'
    with np.load(args.fixture,allow_pickle=False) as z:f=dict(z)
    memory()
    ed,d,W,idx=start_data(args,f)
    if args.smoke:smoke(args,f,ed,d,W,idx)
    else:gpu_main(args,f,ed,d,W,idx)
if __name__=='__main__':main()

