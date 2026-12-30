# SPDX-License-Identifier: Apache-2.0
"""FeMoCo #130. Local-only A100 worker. Place in queue_parallel/ or the kit root.
Needs only numpy, scipy, CUDA PyTorch, NVRTC, the kit's official dfthcsos
package, M.npy and context.npz, plus the continuous job_02 checkpoints.
Uses one GPU context. No network, mirroring or submission functionality.
Run --check for a CPU input check or --smoke for bounded GPU path tests.
"""
from __future__ import annotations
import os,sys,time,math,hashlib,json,gc,ctypes as ct,argparse,subprocess
from pathlib import Path
if not __debug__:raise SystemExit('Assertions required')
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--root',type=Path,help='Local data kit containing M.npy and dfthcsos')
cli.add_argument('--matrix-dir',type=Path,help='Override read-only matrix and context folder')
cli.add_argument('--seeds',type=Path,help='Local directory containing <shape>.npz')
cli.add_argument('--out',type=Path)
cli.add_argument('--backup',type=Path,help='Accepted for queue compatibility. No files copied.')
cli.add_argument('--workers',type=int,default=1,help='Compatibility option. Execution is serial.')
cli.add_argument('--shapes',nargs='+',choices=['24_63_22','26_63_20'],default=['24_63_22','26_63_20'])
cli.add_argument('--check',action='store_true')
cli.add_argument('--smoke',action='store_true')
args=cli.parse_args()
KIT=args.root or next((p for p in (HERE,HERE.parent,Path.cwd()) if (p/'M.npy').is_file()),HERE)
KIT=KIT.resolve()
DATA=args.matrix_dir.resolve() if args.matrix_dir else KIT
BASE=(args.out or KIT/'runs'/('V10_job04_smoke' if args.smoke else 'V10_job04_followers_first')).resolve()
if '/drive/' in BASE.as_posix().lower():raise RuntimeError('Choose a local runtime directory')
ROOT=BASE
if os.name=='nt':
    if not ct.WinDLL('kernel32').SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(1048576),ct.c_size_t(245*1048576),4):raise ct.WinError()
def peak():
    if os.name=='nt':
        a=(ct.c_size_t*10)()
        if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),a,ct.sizeof(a)):raise ct.WinError()
        return int(a[1])
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
import numpy as np
from scipy.optimize import minimize,linear_sum_assignment
import scipy.linalg as la
sys.path.insert(0,str(KIT))
from dfthcsos.scoreinfra import dfthc_math as dm,reference as ref
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def find_seed(shape):
    cand=[] if not args.seeds else [args.seeds/(shape+'.npz')]
    folder=KIT/'runs'/'V10_cold_deep'/shape/'continuous'
    cand.extend([folder/(shape+'.npz'),folder/(shape+'_high.npz'),KIT/'checkpoints'/(shape+'.npz')])
    for f in cand:
        if f.is_file():return f
    raise FileNotFoundError(f'Provide a continuous {shape}.npz from job_02 with --seeds. Tried {cand}')
def read_seed(shape):
    path=find_seed(shape)
    r,b,c=map(int,shape.split('_'))
    with np.load(path,allow_pickle=False) as z:
        u,w,o=[np.asarray(z[k],dtype=np.float64) for k in ('U','W','H2_I')]
        assert 'angle_words' not in z
    assert u.shape==(r,b,76) and w.shape==(r,b,c) and o.shape==(r,c)
    assert np.isfinite(w).all() and np.isfinite(o).all()
    assert abs(np.linalg.norm(u,axis=2)-1).max()<2.e-8
    return path,u,w,o
def preflight():
    assert sha(DATA/'M.npy')=='2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e'
    assert sha(DATA/'context.npz')=='187b9b05959e58025ad0fe229fcb65898e440381f77fe4f4fa36ed9469054c30'
    M=np.load(DATA/'M.npy',mmap_mode='r')
    assert M.shape==(2926,2926) and not M.flags.writeable
    for shape in args.shapes:
        path,u,w,o=read_seed(shape)
        print(shape,path,sha(path),peak(),flush=True)
preflight()
if args.check:sys.exit(0)
BASE.mkdir(parents=True,exist_ok=True)
for k in ('TEMP','TMP','TMPDIR','CUDA_CACHE_PATH','TORCH_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):os.environ[k]=str(BASE)
os.environ.update(CUDA_CACHE_DISABLE='1',LM_GRAPH='0')
import torch as t
N=76
I,J=np.tril_indices(N)
D=len(I)
TRIL_I,TRIL_J=I,J
SCALE=np.where(I==J,1.,np.sqrt(2.))
STEP=np.pi/64
AIM=AIM_GAP=3.914912
clock=time.monotonic


# Adapted from common.py, Apache-2.0
def save(path,data):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def log(kind,**data):
    rec=dict(time=time.time(),pid=os.getpid(),kind=kind,rss_peak=peak(),**data)
    line=json.dumps(rec,allow_nan=False)
    print(line,flush=True)
    with open(ROOT/'events.jsonl','a') as f:f.write(line+'\n')
def pack(h): return h[...,I,J]*SCALE
def full(z):
    h=np.empty((*z.shape[:-1],N,N))
    h[...,I,J]=h[...,J,I]=z/SCALE
    return h
def density(base,op,seed=None,n=2200):
    # FISTA for the convex occupation-matrix dual, spectral box [0,2].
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
def fixed():
    f=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(f['Hsym_lower'],N).astype(float)
    return f,s,float(f['H1_I'].item())-np.trace(s)/2

# Adapted from device.py, Apache-2.0
def sample():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).strip())
def guard(t=None):
    for i in range(41):
        free=sample() if t is None else t.cuda.mem_get_info()[0]//1048576
        if free>=2400:return free
        if i==40:raise RuntimeError('free VRAM below threshold for 20 min')
        log('pause',free_mib=free)
        time.sleep(30)

# Adapted from chemistry.py, Apache-2.0
def normalized(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
def tr(x):return x.swapaxes(-1,-2)
def align(x,reference):
    l,_,rt=np.linalg.svd(tr(x)@reference,full_matrices=False)
    return x@(l@rt)
def tensor(u,w):
    return (tr(w)@(u[:,:,I]*u[:,:,J]*SCALE)).reshape(-1,D)
def rotate(w,o,n=160):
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
    def __init__(self):
        with np.load(DATA/'context.npz') as z:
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
        w,o=rotate(w,o,spin)
        y=tensor(u,w)
        vals=np.linalg.eigvalsh(self.base-full(o.ravel()@y))
        lam=np.abs(vals).sum()+dm.lambda_h2(w,o)
        gap=self.g0-2*np.minimum(vals,0).sum()+.5*np.sum(o*o)
        return w,o,dict(E_gap=float(gap),initial_gap=float(initial),Lambda=float(lam),lambda_eff=math.sqrt(gap*(2*lam-gap)))
def covariance(u,w,c,M,ns=5):
    """Minimize the exact two-body residual over a rank-c PSD block at a time.
    Whitening converts each subproblem into a truncated symmetric eigensolve.
    M is a CUDA FP64 target. Only projected cross products return to the host.
    """
    import torch as t
    import scipy.linalg as la
    r,b,c0=w.shape
    p=u[:,:,I]*u[:,:,J]*SCALE
    L=np.linalg.cholesky(p@tr(p))
    q=np.linalg.solve(L,p).reshape(-1,D)
    qd=t.as_tensor(q,device='cuda')
    corr=(qd@qd.T).cpu().numpy().reshape(r,b,r,b).transpose(0,2,1,3)
    target=((qd@M).view(r,b,D)@qd.view(r,b,D).mT).cpu().numpy()
    z=tr(L)@w
    ref=z if c0==c else np.stack([a[:,la.qr(a,pivoting=True,mode='economic')[2][:c]] for a in z])
    def best(s):
        d,v=np.linalg.eigh(s)
        return v[...,-c:]*np.sqrt(d[...,None,-c:].clip(0))
    x=best(z@tr(z)) if c!=c0 else z.copy()
    a=corr@x[None,...]
    for _ in range(ns):
        for j in range(r):
            y=a[j].transpose(1,0,2).reshape(b,r*c)
            x[j]=best(target[j]+x[j]@x[j].T-y@y.T)
            a[:,j]=corr[:,j]@x[j]
    return np.linalg.solve(tr(L),align(x,ref))
# Copyright 2026 V1-APEX contributors
# Modified by V2, V5 and V7 APEX contributors. Extracted by #106 from #101.
import torch as t, ctypes as ct, os
from pathlib import Path
CUDA_SRC = r"""
#define D 2926
#define N 76
#define E 75
extern "C" __global__ void products(const double* u,const double* z,const int* tie,
 const int* ij,float* p,float* dp,int rows) {
 int d=blockIdx.x*blockDim.x+threadIdx.x, i=blockIdx.y;
 if(d>=D || i>=rows)return;
 int a=ij[d], b=ij[D+d], r=tie[i]*N;
 double s=a==b?1.:1.4142135623730951;
 double now=u[r+a]*u[r+b], old=z[r+a]*z[r+b];
 p[i*D+d]=(float)(now*s);
 dp[i*D+d]=(float)((now-old)*s);
}
extern "C" __global__ void pull(const double* u,const float* g,const int* idx,
 const int* rev,double* du,int count){
 int r=blockIdx.x, p=blockIdx.y, j=threadIdx.x, lane=j&31;
 const int* ids=rev+4*r;
 float acc=0;
 for(int k=j;k<N;k+=32){
    int d=idx[p*N+k];
    float q=0;
    #pragma unroll
    for(int s=0;s<4;s++){int a=ids[s];if(a>=0)q+=g[a*D+d];}
    acc+=q*(float)u[r*N+k]*(k==p?2.f:1.41421356237f);
 }
 for(int stride=16;stride;stride/=2)acc+=__shfl_down_sync(0xffffffff,acc,stride);
 if(!lane)du[r*N+p]=acc;
}
extern "C" __global__ void reduce_rows(const float* z,const int* rev,float* out){
 int d=blockIdx.x*blockDim.x+threadIdx.x;
 if(d>=D)return;
 int i=blockIdx.y;
 float sum=0;
 #pragma unroll
 for(int j=0;j<4;j++){int r=rev[i*4+j]; if(r>=0)sum+=z[r*D+d];}
 out[i*D+d]=sum;
}
extern "C" __global__ void anchor_residual(const double* e0,const float* x,float* res,double* v) {
 __shared__ float tile[32][33];
 __shared__ double sums[8];
 int i=blockIdx.y*32, j=blockIdx.x*32, a=threadIdx.x, b=threadIdx.y;
 #pragma unroll
 for(int c=b;c<32;c+=8)
    tile[c][a]=(j+c<D && i+a<D)?x[(j+c)*D+i+a]:0;
 __syncthreads();
 double s=0;
 #pragma unroll
 for(int c=b;c<32;c+=8){
    if(i+c<D && j+a<D){
        int k=(i+c)*D+j+a;
        double e=e0[k]+(double)x[k]+(double)tile[a][c];
        res[k]=(float)e;
        s+=e*e;
    }
 }
 for(int stride=16;stride;stride/=2)s+=__shfl_down_sync(0xffffffff,s,stride);
 if(!a)sums[b]=s;
 __syncthreads();
 if(!a && !b){double tot=0; for(int k=0;k<8;k++)tot+=sums[k];v[blockIdx.y*gridDim.x+blockIdx.x]=tot;}
}
// The ordered tree is levelized once. One CTA per orbital direction, with
// FP64 rotations, amplitudes, and the exact reverse product of Jacobians.
extern "C" __global__ void chart(const double* th,const int* edges,const int* levels,
 double* u,double* amp,double* cs,double* sn,int depth){
 __shared__ double v[N];
 int r=blockIdx.x, k=threadIdx.x, t=r*E+k;
 if(k<N)v[k]=k==0;
 double c=0,s=0;
 if(k<E){sincos(th[t],&s,&c);cs[t]=c;sn[t]=s;}
 __syncthreads();
 for(int d=0;d<depth;d++){
   if(k<E && levels[k]==d){
      int a=edges[k*2],b=edges[k*2+1];
      double h=v[a];amp[t]=h;v[a]=c*h;v[b]=s*h;
   }
   __syncthreads();
 }
 if(k<N)u[r*N+k]=v[k];
}
extern "C" __global__ void chart_pull(const double* du,const int* edges,const int* levels,
 const double* amp,const double* cs,const double* sn,double* out,int depth){
 __shared__ double v[N];
 int r=blockIdx.x, k=threadIdx.x, t=r*E+k;
 if(k<N)v[k]=du[r*N+k];
 __syncthreads();
 for(int d=depth-1;d>=0;d--){
    if(k<E && levels[k]==d){
      int a=edges[k*2],b=edges[k*2+1];
      double x=v[a],y=v[b],c=cs[t],s=sn[t];
      out[t]=amp[t]*(c*y-s*x);
      v[a]=c*x+s*y;
    }
    __syncthreads();
 }
}
"""

# #111 permits additional direct-dispatch CUDA kernels under the same runtime.
class Native:
    def __init__(self,src=CUDA_SRC,names=("products","pull","reduce_rows","anchor_residual","chart","chart_pull")):
        # Only the driver and NVRTC distributed with CUDA/PyTorch are needed.
        lib = Path(t.__file__).parent/"lib"
        if os.name=="nt":
            self.rtc=ct.CDLL(str(next(lib.glob("nvrtc64_*_0.dll"))))
            self.drv=ct.WinDLL("nvcuda.dll")
        else:
            major=t.version.cuda.split('.')[0]
            paths=[f'libnvrtc.so.{major}','libnvrtc.so']
            for root in (lib.parent.parent/'nvidia/cuda_nvrtc/lib',lib.parent.parent/'nvidia/cu13/lib',Path('/usr/local/cuda/lib64')):
                paths.extend(map(str,root.glob('libnvrtc.so*')))
            for path in paths:
                try:
                    self.rtc=ct.CDLL(path)
                    break
                except OSError:pass
            else:raise RuntimeError('Missing NVRTC')
            self.drv=ct.CDLL("libcuda.so.1")
        rtc=self.rtc
        prog=ct.c_void_p()
        assert_ok(rtc.nvrtcCreateProgram(ct.byref(prog),src.encode(),b"apex.cu",0,None,None))
        arch="".join(map(str,t.cuda.get_device_capability()))
        opts=(ct.c_char_p*2)(("-arch=sm_"+arch).encode(),b"--std=c++17")
        status=rtc.nvrtcCompileProgram(prog,2,opts)
        if status:
            size=ct.c_size_t()
            rtc.nvrtcGetProgramLogSize(prog,ct.byref(size))
            message=ct.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(prog,message)
            raise RuntimeError(message.value.decode())
        size=ct.c_size_t()
        assert_ok(rtc.nvrtcGetCUBINSize(prog,ct.byref(size)))
        binary=ct.create_string_buffer(size.value)
        assert_ok(rtc.nvrtcGetCUBIN(prog,binary))
        assert_ok(rtc.nvrtcDestroyProgram(ct.byref(prog)))
        self.module=ct.c_void_p()
        assert_ok(self.drv.cuModuleLoadData(ct.byref(self.module),binary))
        self.functions={}
        for name in names:
            fn=ct.c_void_p()
            assert_ok(self.drv.cuModuleGetFunction(ct.byref(fn),self.module,name.encode()))
            self.functions[name]=fn

    def __call__(self,name,grid,block,*args):
        buf=[ct.c_int(a) if isinstance(a,int) else ct.c_void_p(a.data_ptr()) for a in args]
        ptrs=(ct.c_void_p*len(args))(*(ct.addressof(a) for a in buf))
        stream=ct.c_void_p(t.cuda.current_stream().cuda_stream)
        assert_ok(self.drv.cuLaunchKernel(self.functions[name],*grid,1,*block,1,0,stream,ptrs,None))

def assert_ok(code):
    if code:
        raise RuntimeError(f"CUDA error {code}")




# SPDX-License-Identifier: Apache-2.0
"""Two FP32 CUDA kernels for the packed projector differential and its adjoint."""
import ctypes as ct
from pathlib import Path
import torch as t
code=r'''
extern "C" __global__ void diff(const float* u,const float* h,const int* ij,float* z){
    int l=blockIdx.x*256+threadIdx.x, r=blockIdx.y;
    if(l>=2926)return;
    int a=ij[l],i=a/76,j=a%76;
    u+=r*76; h+=r*76;
    z[r*2926+l]=(i==j?1.0f:1.41421356237f)*(u[i]*h[j]+u[j]*h[i]);
}
extern "C" __global__ void adj(const float* u,const float* g,const int* k,float* out){
    int r=blockIdx.y, i=blockIdx.x*8+threadIdx.y, lane=threadIdx.x;
    if(i>=76)return;
    float sum=0;
    for(int j=lane;j<76;j+=32)
        sum+=u[76*r+j]*g[r*2926+k[i*76+j]]*(i==j?2.0f:1.41421356237f);
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane)out[r*76+i]=sum;
}
'''

class Kernels:
    def __init__(self):
        self.launch=Native(code,['diff','adj'])
    def __call__(self,name,u,x,index,out):
        grid,block=((12,u.numel()//76),(256,1)) if name=='diff' else ((10,u.numel()//76),(32,8))
        self.launch(name,grid,block,u.contiguous(),x.contiguous(),index.contiguous(),out)
        return out

# Adapted from lm_engine.py, Apache-2.0
def gpu(x,dtype=t.float64):return t.as_tensor(x,device='cuda',dtype=dtype)
def cpu(x):return x.detach().cpu().numpy()
def unit(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-15)
def tangent(u,h):return h-u*(u*h).sum(-1,True)
def stats():
    return dict(allocated=t.cuda.memory_allocated(),reserved=t.cuda.memory_reserved(),
         max_reserved=t.cuda.max_memory_reserved(),max_allocated=t.cuda.max_memory_allocated())
def flush():
    gc.collect()
    t.cuda.synchronize()
    t.cuda.empty_cache()
class Problem:
    def __init__(self):
        self.chem=chem=Chemistry()
        t.empty(1,device='cuda')
        self.k=Kernels()
        self.M=gpu(np.load(DATA/'M.npy',mmap_mode='r'))
        self.d=gpu(chem.d)
        self.d2=float(chem.d@chem.d)
        self.aim2=2*(float(chem.gap)-AIM)
        self.target=t.addr(self.M,self.d,self.d,alpha=chem.tilt)
        self.i,self.j,self.scale=gpu(I,t.long),gpu(J,t.long),gpu(SCALE)
        sym=np.zeros((N,N),np.int32)
        sym[I,J]=sym[J,I]=np.arange(D)
        self.ij=gpu(I*N+J,t.int32)
        self.sym=gpu(sym,t.int32)
        self.s=gpu(1/SCALE)
        self.fixed=gpu(chem.base)
        self.checkpoint=ROOT/'checkpoints'
        self.checkpoint.mkdir(exist_ok=True,parents=True)
    def project(self,u):
        return u.index_select(-1,self.i)*u.index_select(-1,self.j)*self.scale
    def error(self,u,w):
        y=(w.mT@self.project(u)).reshape(-1,D)
        return float(t.linalg.norm(t.addmm(self.M,y.T,y,beta=-1)))*1000
class LM:
    def __init__(self,prob,u,w,mu=.0001,beta=1e-5,cg=80):
        self.prob=prob
        self.r,self.b,self.c=r,b,c=w.shape
        self.n=r*c
        self.u,self.w=gpu(u),gpu(w)
        self.mu,self.beta,self.cg=mu,beta,cg
        self.accepted=self.attempts=0
        self.graph=None
        def buf(*size):return t.empty(size,device='cuda',dtype=t.float32)
        self.U,self.W,self.P=buf(r,b,N),buf(r,b,c),buf(r,b,D)
        self.Y,self.G=buf(r*c,D),buf(r*c,r*c)
        self.Hw,self.Hu=buf(r,b,c),buf(r,b,1)
        self.L=buf(r*b,c,c)
        self.Pu=buf(r*b,r*b)
        self.R,self.S,self.X=[buf(r*b*(N+c)) for _ in range(3)]
        self.dot=buf(1)
        self.eps=1.e-4
        self.gap_strength=1.
        self.dualY=buf(r*c)
        self.d=prob.d.float()
        self.y2=float(prob.d@prob.M@prob.d)+prob.aim2
        self.lam_penalty=1e-8
        self.trace=gpu(np.where(I==J,1.,0.))
        self.aux=None
        self.last={}
    def split(self,z):
        n=self.u.numel()
        return z[:n].view_as(self.u),z[n:].view_as(self.w)
    def join(self,a,b):return t.cat((a.flatten(),b.flatten()))
    def point(self,u,w):
        q=self.prob
        p=q.project(u)
        y=(w.mT@p).reshape(self.n,D)
        e=t.addmm(q.target,y.T,y,beta=-1.)
        err=t.dot(e.view(-1),e.view(-1))
        yd=y@q.d
        diff=(yd@yd-self.y2)/q.d2
        # The offset is -Yd. The dual witness I-d gives a smooth linearization
        # of ||H1'||_* around the occupied subspace. The constant drops out.
        absw=t.sqrt(w*w+self.eps**2)
        signed=w.sum(1)
        ell=absw.sum(1)
        offset=signed-yd.view_as(signed)
        absb=t.sqrt(offset.square()+self.eps**2)
        tax=.5*((ell-signed)*(ell+signed)).sum()
        lam=.25*(ell+absb).square().sum()+yd@(y@(self.trace-q.d))
        loss=.25*(err+self.gap_strength*diff**2)+self.beta*tax+self.lam_penalty*lam
        return loss,err,p,y,e,yd,diff,absw,signed,ell,offset,absb,tax
    def linearize(self):
        q=self.prob
        u,w=self.u,self.w
        loss,err,p,y,e,yd,diff,absw,signed,ell,off,ab,tax=self.point(u,w)
        gy=y@e
        gy.add_(self.gap_strength*diff/q.d2*yd[:,None]*q.d)
        mult=.5*self.lam_penalty*(ell+ab)
        do=mult*off/ab
        gy+=self.lam_penalty*yd[:,None]*(self.trace-q.d)+(self.lam_penalty*(y@(self.trace-q.d))-do.flatten())[:,None]*q.d
        g=gy.view(self.r,self.c,D)
        gw=p@g.mT+((self.beta*ell+mult)[:,None,:]*(w/absw)+(do-self.beta*signed)[:,None,:])
        h=w@g
        gu=2*((h*q.s).index_select(-1,q.sym.flatten()).view(*u.shape,N)@u.unsqueeze(-1)).squeeze(-1)
        grad=self.join(tangent(u,gu),gw)
        self.U.copy_(u)
        self.W.copy_(w)
        self.Y.copy_(y)
        self.P.copy_(p)
        self.G.copy_(y@y.T)
        self.dualY.copy_(yd)
        # Exact diagonal of the smoothed absolute-value curvature.
        self.curv=((self.beta*ell+mult)[:,None,:]*self.eps**2/absw**3).float()
        self.grad=grad
        self.loss=float(loss)
        self.err=1000*math.sqrt(float(err))
        self.tax=float(tax)
        self.ready=True
    def setup(self):
        u,w,y=self.U,self.W,self.Y
        # Per-weight-row principal block G_rr + (Y_r p_i)(Y_r p_i)^T.
        yy=y.view(self.r,self.c,D)
        gram=yy@yy.mT
        v=self.P@yy.mT
        blocks=gram[:,None]+v.unsqueeze(-1)*v.unsqueeze(-2)
        a=(w@yy).reshape(-1,D)
        uf=u.view(-1,N)
        H=2*(a@a.T)*(uf@uf.T)
        diag=H.diagonal()
        self.Hu.copy_((self.mu*(diag+diag.mean()*.02)).view_as(self.Hu))
        self.Hw.copy_(self.curv+self.mu*(gram.diagonal(dim1=-2,dim2=-1)[:,None,:]+.002))
        blocks.diagonal(dim1=-2,dim2=-1).add_(self.Hw)
        self.L.copy_(t.linalg.inv_ex(blocks.flatten(0,1))[0])
        diag.add_(self.Hu.flatten()+.003*diag+1.e-10)
        self.Pu.copy_(t.linalg.inv_ex(H)[0])
    def normal(self,v):
        q=self.prob
        u,w=self.U,self.W
        du,dw=self.split(v)
        du=tangent(u,du)
        dp=q.k('diff',u,du,q.ij,t.empty_like(self.P))
        dy=t.baddbmm(dw.mT@self.P,w.mT,dp).view(self.n,D)
        # d(Y'Y) = Y' dY + dY' Y. Never form the D-by-D differential.
        g=t.addmm(self.G@dy,self.Y@dy.T,self.Y)
        s=dy@self.d
        g+=(2*self.gap_strength/q.d2**2)*(self.dualY@s)*self.dualY[:,None]*self.d
        g=g.view(self.r,self.c,D)
        gu=q.k('adj',u,(w@g).contiguous(),q.sym,t.empty_like(u))
        return self.join(tangent(u,gu)+self.Hu*du,self.P@g.mT+self.Hw*dw)
    def pre(self,v):
        a,b=self.split(v)
        du=(self.Pu@a.view(-1,N)).view_as(a)
        dw=(self.L@b.reshape(-1,self.c,1)).view_as(b)
        return self.join(tangent(self.U,du),dw)
    def iteration(self):
        h=self.normal(self.S)
        alpha=self.dot/(self.S@h).clamp_min(1.e-35)
        self.X.add_(alpha*self.S)
        self.R.sub_(alpha*h)
        z=self.pre(self.R)
        rz=self.R@z
        self.S.mul_(rz/self.dot.clamp_min(1.e-35)).add_(z)
        self.dot.copy_(rz)
    def solve(self):
        self.setup()
        self.R.copy_(-self.grad)
        self.S.copy_(self.pre(self.R))
        self.dot.copy_(self.R@self.S)
        self.X.zero_()
        if os.getenv('LM_GRAPH','0')=='0':
            for k in range(self.cg):self.iteration()
            return self.X.double()
    def step(self):
        self.attempts+=1
        if not getattr(self,'ready',False):self.linearize()
        h=self.solve()
        u,w=self.split(h)
        norm=float(u.norm(dim=-1).max())
        if not math.isfinite(norm):raise RuntimeError('invalid PCG step')
        lin=-float(self.grad@h)
        pred=.5*(lin+float((self.Hu*u.square()).sum()+((self.Hw-self.curv)*w.square()).sum()))
        frac=min(1.,.35/max(1e-10,norm))
        un,wn=unit(self.u+frac*u),self.w+frac*w
        new=float(self.point(un,wn)[0])
        ratio=(self.loss-new)/max(1e-30,frac*(lin+frac*(pred-lin)))
        accept=ratio>.015 and new<self.loss
        if accept:
            self.u,self.w=un,wn
            self.accepted+=1
            self.ready=False
        self.last=dict(i=self.attempts,ok=self.accepted,fit=self.err,tax=self.tax,beta=self.beta,mu=self.mu,
           gain=ratio,max_row=norm,pred=pred,improve=self.loss-new)
        grow=4. if not accept else (1.7 if ratio<.25 else (.53 if ratio>.82 else 1.))
        self.mu=np.clip(self.mu*grow,1.e-8,20.).item()
        return accept
    def state(self):return cpu(self.u),cpu(self.w)

# Adapted from continuation.py, Apache-2.0
class History:
    def __init__(self,n,m):
        self.ds=t.zeros((m,n),device='cuda',dtype=t.float32)
        self.dg=t.zeros_like(self.ds)
        self.R=t.zeros((m,m),device='cuda',dtype=t.float64)
        self.scale=gpu(1.)
    def clear(self):
        for v in (self.ds,self.dg,self.R):v.zero_()
        self.scale.fill_(1.)
    def insert(self,s,y,metric):
        sy=s@y
        norm=sy.clamp_min(1.e-50).rsqrt()
        a=(s*norm).float()
        b=(y*norm).float()
        K=self.R[1:,1:].clone()
        c=K@(self.ds[1:]@b).double()
        self.R[:-1,:-1].copy_(K)
        self.R[:-1,-1].copy_(-c)
        self.R[-1,-1].fill_(1.)
        for arr,item in [(self.ds,a),(self.dg,b)]:
            arr[:-1].copy_(arr[1:].clone())
            arr[-1].copy_(item)
        self.scale.copy_((sy/(y@metric(y)).clamp_min(1.e-50)).clamp(1.e-5,20.))
        return sy
    def apply(self,g,metric):
        a=self.R@(self.ds@g.float()).double()
        v=self.scale*metric(g-(a.float()@self.dg).double())
        b=self.R.T@(a-(self.dg@v.float()).double())
        return v+(b.float()@self.ds).double()

# Adapted from shared_residue.py, Apache-2.0
def validate(edges):
    edges=np.asarray(edges)
    n=len(edges)+1
    if edges.shape!=(n-1,2) or edges.dtype.kind not in 'iu':
        raise ValueError('integer (parent, child) array required')
    seen={0}
    for p,c in edges:
        if p not in seen or c in seen or not 0<=c<n:
            raise ValueError('invalid tree order or vertex')
        seen.add(c)
    return edges.astype(int)
def chart(rows,edges,carrier=None,bits=7):
    """Inverse rotations. Pick the sign of each incoming subtree from its
    surviving parent. Root sign is immaterial to outer products.
    Return continuous centered angles, squared incoming amplitudes and
    per-angle integer chart centers. An exact endpoint may need clipping.
    """
    edges=validate(edges)
    v=np.array(rows,dtype=float,copy=True)
    if v.shape[-1]!=len(edges)+1:
        raise ValueError('row dimension does not match tree')
    x=np.empty(v.shape[:-1]+(len(edges),))
    strength=np.empty_like(x)
    carrier=np.zeros(5,int) if carrier is None else np.asarray(carrier,int)
    if carrier.shape[-1]!=5 or np.any((carrier<0)|(carrier>1)):
        raise ValueError('need five binary carrier bits')
    mid=np.broadcast_to(carrier[...,np.arange(len(edges))%5],x.shape)*(1<<(bits-1))
    for k in reversed(range(len(edges))):
        p,c=edges[k]
        a,b=v[...,p],v[...,c]
        length=np.hypot(a,b)
        direction=np.where(a<0,-1.,1.)
        x[...,k]=np.arctan2(direction*b,abs(a))*((1<<(bits-1))/np.pi)
        strength[...,k]=length**2
        v[...,p]=length*direction*np.where(mid[...,k]==0,1,-1)
    return x,strength,mid

# Adapted from schur_fast.py, Apache-2.0
def schur_torch(u,w,du,eps=0.,block=16):
    """Batched differentiable CPU/CUDA kernel, dtype/device of u."""
    import torch
    if eps<0: raise ValueError('negative ridge')
    overlap=u@u.mT
    G=overlap.square()
    L=torch.linalg.cholesky(G+eps*torch.eye(u.shape[-2],device=u.device,dtype=u.dtype))
    g2=(w*(w@(w.mT@G@w))).sum(-1)
    result=[]
    for j in range(0,u.shape[-2],block):
        sl=slice(j,j+block)
        d=du[...,sl,:,:]
        cross=2*(d@u.mT.unsqueeze(-3))*overlap[...,sl,None,:]
        n=2*(d.square().sum(-1)*overlap.diagonal(dim1=-2,dim2=-1)[...,sl,None]+
             (d*u[...,sl,None,:]).sum(-1).square())
        a=torch.linalg.solve_triangular(L,cross.flatten(-3,-2).mT,upper=False)
        result.append(2*g2[...,sl,None]*(n-a.square().sum(-2).reshape_as(n)))
    return torch.cat(result,-2)

# Adapted from topology.py, Apache-2.0
def angles(u,edges):
    v=u.copy()
    th=np.empty((*v.shape[:-1],75))
    for k in reversed(range(75)):
        a,b=edges[k]
        th[...,k]=np.arctan2(v[...,b],v[...,a])
        v[...,a]=np.hypot(v[...,a],v[...,b])
    return th
def basis(u,ed):
    # Every active split has two disjoint supports. Derivative = signed
    # subtree rescaling. At a zero child use the levelized recurrence instead.
    a=t.eye(N,device=u.device,dtype=u.dtype).expand(len(u),N,N).clone()
    sn,cs=u.sin(),u.cos()
    deriv=t.empty((len(u),75,N),device=u.device,dtype=u.dtype)
    for k in range(74,-1,-1):
        p,c=ed[k]
        aa,bb=a[:,p],a[:,c]
        deriv[:,k]=cs[:,k,None]*bb-sn[:,k,None]*aa
        a[:,p]=cs[:,k,None]*aa+sn[:,k,None]*bb
    return deriv
def stiffness(th,w,ed,u,amp):
    J=basis(th,ed)*amp[:,:,None]
    return schur_torch(u.view(*w.shape[:2],N),w,J.view(*w.shape[:2],75,N),block=12).reshape(-1,75).clamp_min_(0)

# Adapted from v9_lock.py, Apache-2.0
class Chart:
    def __init__(self,ed):
        self.ed=ed
        self.native=Native()
        self.edges=gpu(ed,t.int32)
        depth=np.zeros(76,int)
        levels=[]
        for a,b in ed:
            levels.append(depth[a])
            depth[a]=depth[b]=depth[a]+1
        self.levels=gpu(levels,t.int32)
        self.depth=int(max(levels)+1)
    def forward(self,th):
        x=th.new_empty((len(th),N))
        aux=[t.empty_like(th) for _ in range(3)]
        self.native('chart',(len(th),1),(96,1),th,self.edges,self.levels,x,*aux,self.depth)
        return x,aux
    def backward(self,g,aux):
        out=t.empty_like(aux[0])
        self.native('chart_pull',(len(g),1),(96,1),g.contiguous(),self.edges,self.levels,*aux,out,self.depth)
        return out
class StageLM(LM):
    """Global matrix-free projected GN using the #104 masked angle JVP in
    normalized tangent coordinates and #105's factor-space normal product."""
    def __init__(self,job,cg=60,mu=.0004):
        th,w=job.split(job.x)
        self.chart=job.chart
        self.th=th.clone()
        u,_=self.chart.forward(th)
        super().__init__(job.p,u.view(job.r,job.b,N),w,mu,job.beta,cg)
        self.active=job.active
        self.eps=job.eps
        self.gap_strength=0.
        self.lam_penalty=0.
    def project(self,h):
        return (self.Proj@h.view(-1,N,1)).view_as(h)
    def linearize(self):
        super().linearize()
        amp=self.chart.forward(self.th)[1][0]
        self.inv=t.where(self.active & (amp.abs()>1.e-7),amp.reciprocal(),0.)
        self.T=basis(self.th,self.chart.ed)*self.inv.ne(0)[:,:,None]
        self.Proj=(self.T.mT@self.T).float()
        g,_=self.split(self.grad)
        g.copy_(self.project(g.float()).double())
    def normal(self,v):
        h=super().normal(v)
        du,dw=self.split(h)
        return self.join(self.project(du),dw)
    def pre(self,v):
        h=super().pre(v)
        du,dw=self.split(h)
        return self.join(self.project(du),dw)
    def step(self):
        if not getattr(self,'ready',False):self.linearize()
        h=self.solve()
        u,w=self.split(h)
        dt=(self.T@u.reshape(-1,N,1)).squeeze(-1)*self.inv
        dt.clamp_(-.18,.18)
        lin=-float(self.grad@h)
        pred=.5*(lin+float((self.Hu*u.square()).sum()+((self.Hw-self.curv)*w.square()).sum()))
        frac=1.
        for _ in range(8):
            th=self.th+frac*dt
            un=self.chart.forward(th)[0].view_as(self.u)
            wn=self.w+frac*w
            loss=float(self.point(un,wn)[0])
            ratio=(self.loss-loss)/max(1e-30,frac*(lin+frac*(pred-lin)))
            if math.isfinite(loss) and ratio>.002 and loss<self.loss:
                self.th,self.u,self.w=th,un,wn
                self.ready=False
                self.mu=max(1e-7,self.mu*(.6 if ratio>.8 else 1.6 if ratio<.25 else 1))
                self.accepted+=1
                return True
            frac*=.5
        self.mu*=6
        return False
class Lock:
    def __init__(self,p,ed,u,w,beta=1.5e-6):
        self.p=p
        self.r,self.b,self.c=r,b,c=w.shape
        self.k=r*c
        self.n=r*b
        self.chart=Chart(ed)
        self.nu=self.n*75
        self.x=self.join(gpu(angles(u.reshape(-1,N),ed)),gpu(w))
        self.hist=History(len(self.x),18)
        self.active=t.ones((self.n,75),device='cuda',dtype=t.bool)
        self.guide=t.zeros_like(self.active,dtype=t.float64)
        self.beta=beta
        self.eps=1.e-4
        self.anchors=self.evals=self.it=self.lm=0
        self.h=None
    def join(self,a,b):return t.cat([a.flatten(),b.flatten()])
    def split(self,z):
        return z[:self.nu].view(-1,75),z[self.nu:].view(self.r,self.b,self.c)
    def state(self):
        th,w=self.split(self.x)
        return cpu(th),cpu(w)
    def anchor(self):
        th,w=self.split(self.x)
        u,aux=self.chart.forward(th)
        self.amp=aux[0]
        self.w0=w
        self.u0=u.view(self.r,self.b,N)
        proj=self.p.project(self.u0)
        self.p0=proj.float()
        y=(w.mT@proj).reshape(-1,D)
        self.y0=y.float()
        self.e0=t.addmm(self.p.target,y.T,y,beta=-1.)
        self.anchors+=1
        return 1000*float(t.linalg.norm(self.e0))
    def metric(self):
        u,w=self.u0,self.w0
        K=(u@u.mT).square()
        G=w.mT@K@w
        mass=((w@G)*w).sum(-1).reshape(-1,1)
        h=mass*self.amp.square()
        self.diag=.5*self.active/h.clamp_min(1.e-8*h.max().clamp_min(1e-12))
        l,vl=np.linalg.eigh(cpu(K))
        g,vg=np.linalg.eigh(cpu(G))
        self.l,self.g=gpu(vl),gpu(vg)
        self.wdiag=gpu(1/(l.clip(0)[:,:,None]*g.clip(0)[:,None,:]+.00065))
    def pre(self,v):
        a,b=self.split(v)
        return self.join(self.diag*a,self.l@((self.l.mT@b@self.g)*self.wdiag)@self.g.mT)
    def fg(self,z):
        self.evals+=1
        th,w=self.split(z)
        p=self.p
        u,aux=self.chart.forward(th)
        u=u.view_as(self.u0)
        dp=p.k('diff',((u+self.u0)*.5).float(),(u-self.u0).float(),p.ij,t.empty_like(self.p0))
        proj=self.p0+dp
        dy=t.baddbmm((w-self.w0).float().mT@proj,self.w0.float().mT,dp).view(-1,D)
        delta=dy.T@(self.y0+.5*dy)
        e=t.empty_like(delta)
        s=(D+31)//32
        blocks=t.empty(s*s,device='cuda',dtype=t.float64)
        self.chart.native('anchor_residual',(s,s),(32,8),self.e0,delta,e,blocks)
        err=blocks.sum()
        g=((self.y0+dy)@e).view(self.r,self.c,D)
        gw=(proj@g.mT).double()
        gu=p.k('adj',u.float(),(w.float()@g).contiguous(),p.sym,t.empty_like(u,dtype=t.float32))
        soft=(w*w+self.eps**2).sqrt()
        norm=soft.sum(1)
        mass=w.sum(1)
        tax=.5*((norm+mass)*(norm-mass)).sum()
        gw+=self.beta*(norm[:,None,:]*w/soft-mass[:,None,:])
        gt=self.chart.backward(gu.double().view(-1,N),aux)
        f=.25*err+self.beta*tax+(self.guide*(64*th).sin().square()).sum()/4096
        gt=(gt+self.guide*(128*th).sin()/64)*self.active
        return f,self.join(gt,gw)
    def solve(self,steps):
        self.hist.clear()
        self.anchor()
        self.metric()
        val,g=self.fg(self.x)
        f=float(val)
        for k in range(steps):
            direction=self.hist.apply(g,self.pre)
            slope=float(direction@g)
            if not math.isfinite(slope) or slope<=0:
                self.hist.clear()
                direction=self.pre(g)
                slope=float(direction@g)
            a=1.
            for j in range(16):
                z=self.x-a*direction
                cost,ng=self.fg(z)
                new=float(cost)
                if new<f-.0001*a*slope:break
                a*=.5
            else:break
            if float(self.hist.insert(z-self.x,ng-g,self.pre))<=0:self.hist.clear()
            self.x,f,g=z,new,ng
            self.it+=1
            if k%160==159:
                self.anchor()
                self.metric()
                val,g=self.fg(self.x)
                f=float(val)
        return k
    def lock(self,target,j):
        th,w=self.split(self.x)
        if self.h is None or j%5==1:
            u,aux=self.chart.forward(th)
            self.h=stiffness(th,w,self.chart.ed,u,aux[0])*.25
            self.prevamp=aux[0].square()
        amp=self.chart.forward(th)[1][0].square()
        h=self.h*((amp+1.e-15)/(self.prevamp+1.e-15)).clamp(.05,20)
        v=th/STEP
        q=v.round()
        priority=(h*(1.025-2*(v-q).abs()).clamp_min(.005)**.67).masked_fill(~self.active,-1)
        more=target-(self.nu-int(self.active.sum()))
        vals,ix=t.topk(priority.flatten(),more,sorted=False)
        self.active.view(-1)[ix]=False
        th.view(-1)[ix]=q.view(-1)[ix]*STEP
        rate=min(.078,max(.00045,.004*(target/self.nu/.02)**.74))
        self.guide=rate*h*(h/(h+vals.min().clamp_min(1.e-20)))**3*self.active
    def polish(self,count,cg):
        lm=StageLM(self,cg)
        for _ in range(count):lm.step()
        self.x=self.join(lm.th,lm.w)
        self.lm+=lm.accepted
    def measure(self):
        th,w=self.state()
        U=dm.reconstruct_u_vectors(th/np.pi,self.chart.ed).reshape(self.r,self.b,N)
        wc,o,m=self.p.chem.correct(U,w,iterations=300,spin=45)
        return dict(e2=self.p.error(gpu(U),gpu(wc)),raw=self.p.error(gpu(U),gpu(w)),**m)
    def checkpoint(self,name,j):
        th,w=self.state()
        active=cpu(self.active)
        assert np.max(abs((th/STEP-np.rint(th/STEP))[~active]),initial=0.)<2e-10
        path=ROOT/'runs'/name
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,theta=th,w=w,active=active,edges=self.chart.ed,stage=j)
        tmp.replace(path.with_suffix('.npz'))

# Adapted from ranks.py, Apache-2.0
def gf2(a):
    rows=np.ascontiguousarray(a,dtype='u1')
    basis={}
    for col in rows.T:
        x=int.from_bytes(np.packbits(col,bitorder='little').tobytes(),'little')
        while x:
            y=x.bit_length()-1
            if y not in basis:
                basis[y]=x
                break
            x^=basis[y]
    return len(basis)
def rank_audit(q):
    assert q.dtype==np.uint8 and q.shape[1]==75 and q.max()<128
    ix=np.arange(len(q))
    carrier=((q>>5)^(q>>6))&1
    cols=int(np.all(carrier==carrier[ix//16*16],axis=0).sum())
    lanes=np.all(carrier==np.tile(carrier[:,:5],(1,15)))
    data=q.reshape(-1,15,5)
    delta=data^np.concatenate((np.zeros_like(data[:,:1]),data[:,:14]),axis=1)
    bits=(((delta[:,:,:,None]>>np.arange(7))&1).astype('u1')).reshape(len(q),15,35)
    stripped=bits.copy()
    stripped[:,:,6::7]^=stripped[:,:,5::7]
    active=[int(np.any(v,axis=0).sum()) for v in stripped.transpose(1,0,2)]
    def ranks(x):return [gf2(v) for v in x.transpose(1,0,2)]
    def mix(m):return bits^bits[ix%m]^bits[ix//m*m]^bits[0]
    return dict(pure_columns=cols,same_lane_carriers=bool(lanes),raw=ranks(bits),
        M16=ranks(mix(16)),M8=ranks(mix(8)),
        active_after_carrier_cx=active,nonzero_wire_positions=[int(sum(np.any(v,axis=0))) for v in bits.transpose(1,0,2)])

# Copyright 2026 V2-APEX contributors. Adapted from coupled.py.

# Adapted from coupled.py, Apache-2.0
def co_unpack(z):
    h = np.empty(z.shape[:-1]+(N,N))
    h[...,I,J] = h[...,J,I] = z/SCALE
    return h
def co_unit(x):
    return x / np.maximum(1e-30,np.linalg.norm(x,axis=-1,keepdims=True))
def co_splitmass(edges):
    m = np.eye(N)
    sub = np.empty((N-1,N))
    for k in reversed(range(N-1)):
        a,b = edges[k]
        m[a] += m[b]
        sub[k] = m[a]
    return sub
def co_summary(raw,y,w,o,rows=None):
    h = raw.base-co_unpack(o.ravel()@y)
    ev,v = np.linalg.eigh(h)
    lam=abs(ev).sum()+dm.lambda_h2(w,o)
    g=raw.g0+abs(ev).sum()-ev.sum()+.5*np.sum(o*o)
    l=math.sqrt(max(0.,g*(2*lam-g))) if g>0 else None
    d=dict(E_gap=g,Lambda=lam,lambda_eff=l)
    if rows is not None:
        i,j = linear_sum_assignment(-abs(rows@v))
        d["e1_mHa"] = 1000*np.linalg.norm((rows[i].T*ev[j])@rows[i]-h)
    return d,h
def co_matched(h,rows):
    ev,v=np.linalg.eigh(h)
    i,j=linear_sum_assignment(-np.abs(rows@v))
    vals=np.empty_like(ev)
    vals[i]=ev[j]
    err=(rows.T*vals)@rows-h
    return err,ev,v,vals,j
def co_polish_one(h,q,edges,rounds=10,protected=None):
    """Monotonic one-body coordinate and within-row pair search."""
    gen=np.random.default_rng(411)
    q=q.copy()
    rows=co_decode(q,edges)
    err,ev,v,vals,order=co_matched(h,rows)
    cost=np.vdot(err,err)
    below=co_splitmass(edges)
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
                offset=(((q[j,col]>>6)^((q[j,col]>>5)&1)).astype(int))*64
                illegal=(q[j,col].astype(int)+turn-offset+64)%128-64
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
                updated=rows.copy()
                updated[j]=co_decode(trial[None],edges)[0]
                er,_,_,val,_=co_matched(h,updated)
                f=float(np.vdot(er,er))
                if f<cost-1.e-12:
                    rows,err,vals,cost=updated,er,val,f
                    q[j]=trial
                    break
        if old-cost<1.e-11:
            break
    return q,rows,math.sqrt(cost)
def co_gap_retract(raw,y,w,o):
    """Scale the offset-parallel part of each group. H and one-body
    matching remain invariant. Re-evaluate the exact physical errors after."""
    val=np.linalg.eigvalsh(raw.base-co_unpack(o.ravel()@y))
    rest=raw.g0+abs(val).sum()-val.sum()
    if rest>=3.91491205:
        return w,o
    ratio=math.sqrt(.5*np.vdot(o,o)/(3.91491205-rest))
    e=co_unit(o)
    dw=(w@e[:,:,None])*e[:,None,:]
    return w+(ratio-1)*dw,o/ratio
def co_chart_gradient(q,edges,gu):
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
def co_decode(q,edges):return co_unit(dm.reconstruct_u_vectors(q.astype(float)/64,edges))
def co_store(x,q,w,o,dest):
    np.savez(dest,brot=np.int64(7),angle_words=q,tree_edges=x.e.astype('<i8'),
        U=co_decode(q[N:],x.e).reshape(*w.shape[:2],N),W=w,H2_I=o+w.sum(1),
        H1_I=x.fixed['H1_I'],Hsym_lower=x.fixed['Hsym_lower'])

# Adapted from absorb.py, Apache-2.0
def cols(j):return slice(j*5,j*5+5)
def decode(x,e):return co_unit(dm.reconstruct_u_vectors(x/64,e))
def snap(x):return np.rint(x).clip(-32,31)
def words(x):return (snap(x).astype(int)%128).astype('u1')
def locked(L):return np.repeat(np.isin(np.arange(15),list(L)),5)
def hamiltonian(p,u,w,o):return p.chem.base-full(o.ravel()@tensor(u,w))
def fit_one(H,x,e,frozen,steps=40):
    # Optimize only free angles of the separate 76 one-body addresses.
    err,ev,V,val,perm=co_matched(H,decode(x,e))
    _,amp=co_chart_gradient(x,e,np.zeros((N,N)))
    scale=np.where(frozen,0.,1/np.maximum(np.abs(amp*val[:,None]),.0003))
    def fun(z):
        a=x+scale*z.reshape(x.shape)
        v=decode(a,e)
        d=(v.T*val)@v-H
        g,_=co_chart_gradient(a,e,2*val[:,None]*(v@d))
        return .5*np.vdot(d,d),(scale*g*STEP).ravel()
    if not frozen.all():
        res=minimize(fun,np.zeros(x.size),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1.e-15,gtol=1.e-10))
        x=x+scale*res.x.reshape(x.shape)
    return x,1000*np.linalg.norm(co_matched(H,decode(x,e))[0])
def source(p,r,order):
    file,u,w,o=read_seed(SEED)
    e=np.array([[0, 36], [0, 2], [36, 37], [0, 21], [2, 13], [36, 43], [37, 59], [0, 26], [2, 8], [13, 19], [21, 33], [36, 39], [37, 44], [43, 61], [59, 68], [0, 12], [2, 3], [8, 9], [13, 17], [19, 35], [21, 22], [26, 27], [33, 41], [36, 49], [37, 38], [39, 50], [43, 54], [44, 47], [59, 60], [61, 64], [68, 71], [0, 7], [2, 6], [3, 5], [8, 15], [9, 11], [12, 14], [13, 16], [17, 20], [19, 31], [21, 24], [22, 23], [26, 30], [27, 29], [33, 40], [37, 45], [39, 53], [41, 42], [43, 55], [44, 46], [47, 48], [50, 52], [54, 56], [59, 74], [60, 63], [61, 66], [64, 65], [68, 69], [71, 73], [0, 1], [3, 4], [9, 10], [17, 18], [23, 25], [26, 28], [31, 34], [43, 57], [50, 51], [54, 58], [61, 62], [64, 67], [69, 70], [71, 72], [73, 75], [31, 32]])
    H=hamiltonian(p,u,w,o)
    ev,V=np.linalg.eigh(H)
    x=chart(np.vstack((V.T,u.reshape(-1,N))),e)[0]
    job=Lock(p,e,u,w)
    th=gpu(x[N:]*STEP)
    U,aux=job.chart.forward(th)
    h=cpu(stiffness(th,gpu(w),e,U,aux[0]))
    assert np.max(abs(abs((cpu(U)*u.reshape(-1,N)).sum(1))-1))<2.e-10
    sens=(h**.5).sum(0)
    perm=list(range(75))
    if order=='low':
        # The last split on each wire must precede its next use.
        prev={};deps=[]
        for i,(a,b) in enumerate(e):
            deps.append(set(prev[z] for z in (a,b) if z in prev))
            prev[a]=prev[b]=i
        perm=[]
        for i in range(75):
            avail=[k for k in range(75) if k not in perm and deps[k]<=set(perm)]
            perm.append(min(avail,key=lambda k:sens[k]))
    e=validate(e[perm])
    x=x[:,perm].copy()
    check=decode(x[N:],e)
    assert np.max(abs(abs((check*u.reshape(-1,N)).sum(1))-1))<2.e-10
    info=dict(shape=list(w.shape),order=order,input=str(file.name),sha256=sha(file),e_c=p.error(gpu(u),gpu(w)),permutation=perm,sensitivity=sens[perm].reshape(15,5).sum(1).tolist(),initial_e1=np.linalg.norm(co_matched(H,decode(x[:N],e))[0])*1000)
    log('source',**info)
    save('receipts/input_%d_%s.json'%(r,order),info)
    return x,e,w,o,[],{}
def init(p,x,e,w,L):
    job=Lock(p,e,decode(x[N:],e),w,beta=2.8e-7)
    job.x=job.join(gpu(x[N:]*STEP),gpu(w))
    job.active[:,gpu(locked(L),t.bool)]=False
    return job
def dense(job,j,stages=20,inner=12):
    # Restrict SHL selection to this leader. The solve includes every free column.
    th,w=job.split(job.x)
    u,aux=job.chart.forward(th)
    h=stiffness(th,w,job.chart.ed,u,aux[0])[:,cols(j)]*.25
    n=len(h)*5
    for target in np.unique(np.rint(np.geomspace(8,n,stages)).astype(int)):
        guard(t)
        th,w=job.split(job.x)
        a=th[:,cols(j)]/STEP
        q=a.round().clamp(-32,31)
        m=job.active[:,cols(j)]
        priority=h*(1.025-2*(a-q).abs()).clamp_min(.005)**.67
        idx=t.topk(priority.masked_fill(~m,-1).flatten(),int(target)-n+int(m.sum()),sorted=False).indices
        rows,lanes=idx//5,idx%5
        m[rows,lanes]=False
        th[rows,lanes+5*j]=q[rows,lanes]*STEP
        if target<n:job.solve(inner)
def relax(p,job,steps=16,cg=68):
    guard(t)
    raw=job.anchor()
    job.solve(2 if args.smoke else 100 if steps==32 else 30)
    for it in range(2):
        guard(t)
        job.polish(steps//2,cg)
        job.solve(2 if args.smoke else 64 if steps==32 else 24)
    theta,w=job.state()
    u=decode(theta/STEP,job.chart.ed).reshape(*w.shape[:2],N)
    guard(t)
    w=covariance(u,w,w.shape[-1],p.target,6)
    w,o,m=p.chem.correct(u,w,iterations=460,spin=65)
    w,o=co_gap_retract(p.chem,tensor(u,w),w,o)
    m2,_=co_summary(p.chem,tensor(u,w),w,o)
    return theta/STEP,w,o,dict(before_relax=raw,lm=job.lm,attempts=steps,cg=cg,lbfgs=job.it,**m2,e_c=p.error(gpu(u),gpu(w)))
def audit(x,L,spec):
    sel=locked(L)
    assert np.max(abs(x[:,sel]-snap(x[:,sel])),initial=0)<2.e-10
    q=words(x)
    rr=rank_audit(q)['M16']
    for k,(r,l) in spec.items():
        assert k in L and k-1 in L and rr[k]<=r,(k,r,rr)
        d=q[:,cols(k)]^q[:,cols(k-1)]
        for m in ([9,11,13,14,15] if l==10 else [9,11,13]):
            ix=np.arange(0,len(d)-m,16)[:,None]+[v for v in range(16) if v&m==v]
            assert not np.bitwise_xor.reduce(d[ix],axis=1).any(),(k,m)
    return {str(k):rr[k] for k in L}
def persist(name,state,rec):
    x,e,w,o,L,spec=state
    rec.update(name=name,locked=L,spec=spec,ranks=audit(x,L,spec),free=int((~locked(L)).sum()*(len(x)-76)),**stats())
    f=ROOT/'waves'/f'{name}.npz'
    tmp=f.with_suffix('.tmp.npz')
    np.savez(tmp,x=x,edges=e,W=w,H2_I=o,locked=L,spec=json.dumps(spec),record=json.dumps(rec))
    tmp.replace(f)
    rec['sha256']=sha(f)
    save(f.with_suffix('.json'),rec)
    log('checkpoint',**rec)
    return state
def load(name):
    f=ROOT/'waves'/f'{name}.npz'
    with np.load(f) as z:
        state=z['x'],z['edges'],z['W'],z['H2_I'],z['locked'].tolist(),{int(k):v for k,v in json.loads(z['spec'].item()).items()}
        rec=json.loads(z['record'].item())
    assert audit(state[0],*state[-2:])==rec['ranks']
    return state,rec
def wave(p,name,state,j,follower=None):
    zero=clock()
    guard(t)
    old,e,w,o,L,spec=state
    x=old.copy();L=L.copy();spec=spec.copy()
    job=init(p,x,e,w,L)
    ext={}
    if follower is None:
        dense(job,j)
        y,w=job.state()
        x[N:]=y/STEP
        x[:N,cols(j)]=snap(x[:N,cols(j)])
        L.append(j)
    else:
        r,l,pair=follower
        assert (j-1 in L)!=pair
        ext=project(job,x,e,w,o,j,r,l,pair)
        if pair:L.append(j-1)
        L.append(j);spec[j]=(r,l)
        job.x=job.join(gpu(x[N:]*STEP),gpu(w))
        job.active[:,gpu(locked(L),t.bool)]=False
    y,w,o,rec=relax(p,job,2,8) if args.smoke else relax(p,job,32,128) if follower is not None else relax(p,job)
    x[N:]=y
    assert np.max(abs(x[:,locked(state[-2])]-old[:,locked(state[-2])]),initial=0)<1.e-10
    x[:,locked(L)]=snap(x[:,locked(L)])
    u=decode(x[N:],e).reshape(*w.shape[:2],N)
    H=hamiltonian(p,u,w,o)
    x[:N],rec['e1_partial']=fit_one(H,x[:N],e,locked(L))
    rec.update(seconds=clock()-zero,**ext)
    del job
    flush()
    return persist(name,(x,e,w,o,L,spec),rec)

PROJECTION_CUDA=r'''
// Modified #130: support both 4096 and 65536 element cosets.
// SPDX-License-Identifier: Apache-2.0
// Canonical-angle pricing. The low six bits identify signed words bijectively.
extern "C" __global__ void pairprice(const float *L,const float *R,float *cost,int *root){
 int a=blockIdx.x*blockDim.x+threadIdx.x, row=a>>6, d=a&63;
 if(row>=gridDim.y*0+gridDim.x*blockDim.x/64)return;
 float v=1.e30f;int x=0;
 for(int k=0;k<64;k++){float y=L[row*64+k]+R[row*64+(d^k)];if(y<v){v=y;x=k;}}
 cost[a]=v;root[a]=x;
}
extern "C" __global__ void trellis(const float* in,const float* price,const int* look,float* out,unsigned char* word,int span,int layer){
 int row=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;

 __shared__ float c[64];__shared__ int z[64];
 if(threadIdx.x<64){c[threadIdx.x]=price[(5*row+layer)*64+threadIdx.x];z[threadIdx.x]=look[64*layer+threadIdx.x];}
 __syncthreads(); if(i>=span)return;
 float v=1.e30f;int r=0;
 in+=row*span;
 #pragma unroll 4
 for(int k=0;k<64;k++){
  float t=c[k]+in[i^z[k]];
  if(t<v){v=t;r=k;}
 }
 out[row*span+i]=v;
 if(word)word[row*span+i]=r;
}
extern "C" __global__ void minxor(const float* a,const float* b,float* out,int S){
 int i=blockDim.x*blockIdx.x+threadIdx.x,n=blockIdx.y;
 if(i>=S)return;
 a+=n*S;b+=n*S;
 float v=1.e30f;
 #pragma unroll 8
 for(int j=0;j<S;j++)v=fminf(v,a[j]+b[j^i]);
 out[n*S+i]=v;
}
extern "C" __global__ void coset(const float* p,const int* code,const int* x,float* out,int span){
 int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
 int y=code[i]^x[j];
 float v=0;
 for(int k=0;k<5;k++)v+=p[(j*5+k)*64+((y>>(6*k))&63)];
 out[j*span+i]=v;
}
// Force three parity quads. Vary three of the four rows over their cheapest
// alternatives and impose the remaining row algebraically, trying all pivots.
extern "C" __global__ void triples(const int *ix,const float *cost,const int* ids,float *v,int *pick,int K,int span){
 int g=blockIdx.y,x=threadIdx.x+blockIdx.x*blockDim.x;
 if(x>=K*K*K)return;
 int c[4],d[4];
 for(int j=0;j<4;j++)c[j]=ids[g*4+j];
 int jj=x%K,kk=x/K%K,ll=x/(K*K);
 float best=1.e30f;int win=-1;
 for(int k=0;k<4;k++){
   d[k]=ix[K*c[k]+jj];d[(k+1)%4]=ix[K*c[(k+1)%4]+kk];d[(k+2)%4]=ix[K*c[(k+2)%4]+ll];
   d[(k+3)%4]=d[k]^d[(k+1)%4]^d[(k+2)%4];
   float price=0;
   for(int j=0;j<4;j++)price+=cost[c[j]*span+d[j]];
   if(price<best){best=price;win=k;}
 }
 v[g*K*K*K+x]=best;pick[g*K*K*K+x]=win;
}

'''

# Adapted from trellis.py, Apache-2.0
def compiled():
    global lib
    if 'lib' not in globals():
        lib=Native(PROJECTION_CUDA,['pairprice','trellis','minxor','coset','triples'])
def i32(x):return gpu(x,t.int32).contiguous()
def rngs(n):return t.arange(n,device='cuda')
def kernel(n):return max(64,min(256,n))
def lane(p):
    n=len(p)
    v=t.empty((n,5,64),device='cuda',dtype=t.float32)
    root=t.empty_like(v,dtype=t.int32)
    lib('pairprice',(5*n,1),(64,1),p[:,:5].contiguous(),p[:,5:].contiguous(),v,root)
    return v,root
def solve(z,lookup,k,tag=None):
    n,S=len(z),1<<k
    x=t.full((n,S),1e30,device='cuda',dtype=t.float32)
    x[:,0]=0
    z=z.contiguous()
    back=[]
    for i in range(5):
        val=t.empty_like(x)
        W=t.empty_like(x,dtype=t.uint8) if tag is not None else t.empty(0,device='cuda',dtype=t.uint8)
        lib('trellis',(max(1,S//kernel(S)),n),(kernel(S),1),x,z,lookup,val,W,S,i)
        x=val
        if tag is not None:back.append(W)
    if tag is None:return x
    r=rngs(n)
    out=t.empty((n,5),device='cuda',dtype=t.long)
    total=x[r,tag]
    for i in range(4,-1,-1):
        a=back[i][r,tag].long()
        out[:,i]=a
        tag=tag^lookup[i,a]
    assert not bool(tag.any())
    return out,total
def eliminate(P):
    # Right inverse and independent kernel generators in the 30-bit lane basis.
    lut=P.ravel().tolist()
    basis={};ker=[]
    for i,u in enumerate(lut):
        mask=1<<i
        while u:
            k=u.bit_length()-1
            if k not in basis:basis[k]=u,mask;break
            y,t0=basis[k];u^=y;mask^=t0
        if not u:ker.append(mask)
    inv=[]
    for i in range(len(basis)):
        x=1<<i;v=0
        while x:
            y,b=basis[x.bit_length()-1];x^=y;v^=b
        inv.append(v)
    def span(K):
        z=np.array([0],'i4')
        for a in K:z=np.r_[z,z^np.int32(a)]
        return i32(z)
    assert len(ker) in (12,16) and len(basis)==int(P.max()).bit_length()
    return span(inv),span(ker)
def quads(n,l):
    return np.array([[a,a+1,a+8,a+9] for v in range(0,n,16) for a in ([v,v+2,v+4,v+6] if l==10 else [v,v+2,v+4]) if a+9<n],int)
def terminal(z,tag,P,l,K=40):
    n=len(z)
    inv,code=eliminate(P)
    raw=inv[tag]
    costs=t.empty((n,len(code)),device='cuda',dtype=t.float32)
    lib('coset',(len(code)//256,n),(256,1),z.contiguous(),code,raw,costs,len(code))
    top=costs.topk(K,largest=False).indices.int().contiguous()
    lead=top[:,0].clone()
    Q=quads(n,l)
    # Store only a small tile of meet-in-the-middle trials.
    for a in range(0,len(Q),32):
        ids=i32(Q[a:a+32])
        scores=t.empty((len(ids),K**3),device='cuda',dtype=t.float32)
        pick=t.empty_like(scores,dtype=t.int32)
        lib('triples',((K**3+255)//256,len(ids)),(256,1),top,costs,ids,scores,pick,K,len(code))
        arg=scores.argmin(1)
        ix=(pick[rngs(len(ids)),arg].long()[:,None]+rngs(4))%4
        rows=ids.gather(1,ix).long()
        vals=top[rows[:,:3],t.stack([arg%K,arg//K%K,arg//(K*K)],1)]
        lead[rows[:,:3]]=vals
        lead[rows[:,3]]=vals[:,0]^vals[:,1]^vals[:,2]
        del scores,pick
    if l==10: close_even(costs,lead)
    d=raw^code[lead]
    a=d[gpu(Q,t.long)]
    assert not bool((a[:,0]^a[:,1]^a[:,2]^a[:,3]).any())
    return (d[:,None]>>(6*rngs(5)))&63,costs[rngs(n),lead]
def close_even(costs,lead):
    # For L10, four closed quartets imply mask 15. Mask 14 needs zero
    # XOR across the eight even rows. Solve the best single pair repair,
    # then descend over weight-four moves in the intersection of both codes.
    n=len(lead)//16
    base=16*rngs(n)
    v=lead[:16*n].view(n,16)
    syn=v[:,0]^v[:,2]^v[:,4]^v[:,6]^v[:,8]^v[:,10]^v[:,12]^v[:,14]
    opts=[(a,b) for j in (0,2,4,6) for a in (j,j+8) for b in (j+1,j+9)]
    g=t.stack([sum(costs[base+k,v[:,k]^syn]-costs[base+k,v[:,k]] for k in pair) for pair in opts],1).argmin(1)
    take=base[:,None]+i32(opts)[g]
    lead[take]^=syn[:,None]
    # The common move may touch any codeword. Evaluate in small tiles.
    for j in (0,2,4,6):
        group=base[:,None]+i32([j,j+1,j+8,j+9])
        for a,b in ((0,2),(1,3)):
            ix=group[:,[a,b]]
            dy=lead[ix[:,0]]^lead[ix[:,1]]
            r=rngs(costs.shape[1]).int()
            z=costs[ix[:,0]]+costs[ix[:,1,None],dy[:,None]^r]
            best=z.argmin(1).int()
            lead[ix[:,0]]=best
            lead[ix[:,1]]=best^dy
    assert not bool((v[:,0]^v[:,2]^v[:,4]^v[:,6]^v[:,8]^v[:,10]^v[:,12]^v[:,14]).any())

# Adapted from projection.py, Apache-2.0
def draw(seed,k):
    rng=np.random.default_rng(seed)
    while True:
        p=rng.integers(1,1<<k,size=(5,6),dtype=np.int32)
        if gf2((p.ravel()[:,None]>>np.arange(k))&1)==k:return p
def costs(job,x,e,w,o,j,pair):
    th,_=job.split(job.x)
    u,aux=job.chart.forward(th)
    h2=cpu(stiffness(th,gpu(w),e,u,aux[0]))*.25
    H=hamiltonian(job.p,cpu(u).reshape(*w.shape[:2],N),w,o)
    v=decode(x[:N],e)
    _,_,_,vals,_=co_matched(H,v)
    _,amp=co_chart_gradient(x[:N],e,np.zeros_like(v))
    h=np.vstack([.14*(amp*vals[:,None])**2,h2]).clip(min=1.e-23)
    s=slice(5*(j-1),5*(j+1))
    v=gpu(x[:,s],t.float32)
    d=((rngs(64)+32)%64-32).float()-v[:,:,None]
    c=gpu(h[:,s],t.float32)[:,:,None]*d.square()
    if pair:return lane(c)
    fixed=i32(words(x[:,cols(j-1)])&63)
    return c[:,5:].gather(2,(fixed[:,:,None]^rngs(64)).long()),fixed
def project(job,x,e,w,o,j,r,l,pair):
    compiled()
    guard(t)
    z,first=costs(job,x,e,w,o,j,pair)
    n,k=len(z),30-r
    trials=[]
    best=float('inf')
    # Exhaustive primary syndrome cost for each trial, then quartet
    # completion. Select basis on final feasible cost, not the lower bound.
    for a in range(3 if r==16 else 2):
        seed=130000+13*j+a
        P=draw(seed,k)
        lookup=i32(np.bitwise_xor.reduce((((np.arange(64)[:,None]>>np.arange(6))&1)[None,:,:]*P[:,None,:]),axis=2))
        tags=[];bound=0.
        block=512 if k==14 else 96
        for start in range(0,n,block):
            guard(t)
            v=solve(z[start:start+block],lookup,k)
            banks=len(v)//16
            b=v[:banks*16].view(banks,16,-1).sum(1)
            if len(v)%16:b=t.cat([b,v[banks*16:].sum(0,keepdim=True)])
            val,btag=b.min(1)
            bound+=float(val.sum())
            tags.append(btag.repeat_interleave(16)[:len(v)])
            del v,b
        tag=t.cat(tags)
        delta,price=terminal(z,tag,P,l,K=48)
        loss=float(price.double().sum())
        trials.append(dict(seed=seed,unconstrained_price=bound,constrained_price=loss))
        if loss<best:
            if pair:leader=first[rngs(n)[:,None],rngs(5),delta].long()
            else:leader=first.long()
            winner=cpu(t.cat([leader,leader^delta],1))
            best=loss
            basis_seed=seed
    s=slice(5*(j-1),5*(j+1))
    if not pair:assert np.array_equal(words(x[:,cols(j-1)])&63,winner[:,:5])
    x[:,s]=(winner+32)%64-32
    guard(t)
    log('projection',batch=j,rank=r,L=l,pair=pair,trials=trials,**stats())
    return dict(basis_seed=basis_seed,projections=trials)

# Adapted from deeper.py, Apache-2.0
def anchor(p,order,r):
    zero=clock()
    name='deep%d_%s'%(r,order)
    if (ROOT/'waves'/f'{name}.npz').exists():return
    x,e,w,o,L,spec=source(p,r,order)
    job=init(p,x,e,w,L)
    n=len(x[N:])*5
    job.eps=6e-5
    for i,target in enumerate(np.unique(np.rint(np.geomspace(5,n,4 if args.smoke else 78)).astype(int))):
        guard(t)
        th,w=job.split(job.x)
        u,aux=job.chart.forward(th)
        if i%6==0:
            h=stiffness(th,w,e,u,aux[0])[:,:5]*.25
            prev=aux[0][:,:5].square()
        h0=h*((aux[0][:,:5].square()+1.e-16)/(prev+1.e-16)).clamp(.05,20)
        a=th[:,:5]/STEP
        q=a.round().clamp(-32,31)
        m=job.active[:,:5]
        priority=h0*(1.025-2*(a-q).abs()).clamp_min(.005)**.67
        val,idx=t.topk(priority.masked_fill(~m,-1).flatten(),int(target)-n+int(m.sum()),sorted=False)
        rows,lanes=idx//5,idx%5
        m[rows,lanes]=False
        th[rows,lanes]=q[rows,lanes]*STEP
        k=val.min().clamp_min(1.e-20)
        job.guide[:,:5]=.008*(target/n)**.56*h0*(h0/(h0+.48*k))**2*m
        if target<n:
            job.solve(2 if args.smoke else 48)
            if i%13==9:job.polish(2,80)
        if i%15==0:log('interim',name=name,locked=int(target),mha=job.anchor(),**stats())
    x[:N,:5]=snap(x[:N,:5])
    y,w,o,rec=relax(p,job,2,8) if args.smoke else relax(p,job,26,144)
    x[N:]=y
    assert np.max(abs(x[:,:5]-snap(x[:,:5])))<1.e-10
    x[:,:5]=snap(x[:,:5])
    H=hamiltonian(p,decode(y,e).reshape(*w.shape[:2],N),w,o)
    x[:N],rec['e1_partial']=fit_one(H,x[:N],e,locked([0]))
    rec.update(seconds=clock()-zero,warm_lm_attempts=2*sum(i%13==9 for i in range(len(np.unique(np.rint(np.geomspace(5,n,4 if args.smoke else 78)).astype(int)))-1)))
    del job
    flush()
    persist(name,(x,e,w,o,[0],{}),rec)

# Adapted from guard126.py, Apache-2.0
def pack_sym(h: np.ndarray) -> np.ndarray:
    return h[..., TRIL_I, TRIL_J] * SCALE
def unpack_sym(z: np.ndarray) -> np.ndarray:
    h = np.empty(z.shape[:-1] + (N, N), dtype=np.float64)
    h[..., TRIL_I, TRIL_J] = h[..., TRIL_J, TRIL_I] = z / SCALE
    return h
def pack_proj(u: np.ndarray) -> np.ndarray:
    return u[..., TRIL_I] * u[..., TRIL_J] * SCALE
def validate_tree(edges: np.ndarray) -> np.ndarray:
    e = np.asarray(edges, dtype=np.int64)
    assert e.shape == (N - 1, 2), f"bad tree shape {e.shape}"
    seen = {0}
    for p, c in e:
        pi, ci = int(p), int(c)
        assert pi in seen and ci not in seen and 0 <= ci < N, f"invalid edge ({pi},{ci})"
        seen.add(ci)
    return e
def decode_words(q: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return dm.reconstruct_u_vectors(np.asarray(q, dtype=np.float64) / 64.0, edges)
def build_Y_flat(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Build Y_flat of shape (R*C, D) group-by-group with ~2 MB peak temp memory."""
    r, b, c = w.shape
    Y = np.empty((r, c, D), dtype=np.float64)
    for g in range(r):
        ug = u[g]  # (B, N)
        Pg = (ug[:, TRIL_I] * ug[:, TRIL_J]) * SCALE[None, :]  # (B, D), ~2.2 MB
        Y[g] = w[g].T @ Pg
    return Y.reshape(r * c, D)
def rotate_copies_cpu(w: np.ndarray, o: np.ndarray, steps: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonal copy rotations leaving X(x)X, o@X, e1, e2, E_gap identically invariant while lowering Lambda."""
    x = np.concatenate((w, (o + w.sum(1))[:, None, :]), axis=1)
    r, _, c = x.shape
    eye = np.eye(c)
    rate = np.full(r, 0.002)

    def energy(arr: np.ndarray) -> np.ndarray:
        return np.sum(np.abs(arr).sum(axis=1) ** 2, axis=1)

    val = energy(x)
    for it in range(steps):
        eps = 10.0 ** (-4.0 - 4.0 * it / steps)
        q = np.sqrt(x * x + eps * eps)
        g = x.swapaxes(-1, -2) @ ((x / q) * q.sum(axis=1, keepdims=True))
        skew = rate[:, None, None] * (g - g.swapaxes(-1, -2))
        z = x @ np.linalg.solve(eye + skew, eye - skew)
        f = energy(z)
        take = f < val
        x[take] = z[take]
        val[take] = f[take]
        rate = np.where(take, np.minimum(0.05, 1.3 * rate), 0.48 * rate)
        if float(np.max(rate)) < 1e-14:
            break
    return x[:, :-1], x[:, -1] - x[:, :-1].sum(1)

# Adapted from exp3_h2i_onebody_snap.py, Apache-2.0
def solve_2const_qp(
    G: np.ndarray,
    g_obj: np.ndarray,
    a1: np.ndarray,
    rhs1: float,
    eq1: bool,
    a2: np.ndarray,
    rhs2: float,
) -> np.ndarray:
    """Solve min 0.5 x^T G x + g_obj^T x  s.t.
       a1^T x >= rhs1 (or == rhs1 if eq1)
       a2^T x <= rhs2
    via exact 4-case active-set KKT using a single Cholesky solve of G.
    """
    c_fac = la.cho_factor(G, overwrite_a=False, check_finite=False)
    RHS = np.column_stack((-g_obj, a1, a2))
    Z = la.cho_solve(c_fac, RHS, check_finite=False)
    x0, z1, z2 = Z[:, 0], Z[:, 1], Z[:, 2]
    # Constraint 1: a1^T x >= rhs1 (or == rhs1)
    # Constraint 2: a2^T x <= rhs2  <=> (-a2)^T x >= -rhs2
    s11 = float(a1 @ z1)
    s22 = float(a2 @ z2)
    s12 = float(a1 @ z2)

    def quad_val(x: np.ndarray) -> float:
        return 0.5 * float(x @ (G @ x)) + float(g_obj @ x)

    def feasible(x: np.ndarray, tol: float = 1e-11) -> bool:
        c1 = float(a1 @ x) - rhs1
        c2 = rhs2 - float(a2 @ x)
        ok1 = (abs(c1) <= tol) if eq1 else (c1 >= -tol)
        return ok1 and (c2 >= -tol)

    candidates: list[np.ndarray] = []

    # Case 0: neither active (only if not eq1)
    if not eq1 and feasible(x0):
        return x0

    # Case 1: only c1 active: a1^T (x0 + lam1 z1) = rhs1
    if s11 > 1e-24:
        lam1 = (rhs1 - float(a1 @ x0)) / s11
        if eq1 or lam1 >= -1e-12:
            x1 = x0 + lam1 * z1
            if feasible(x1):
                candidates.append(x1)

    # Case 2: only c2 active (only if not eq1): a2^T (x0 - lam2 z2) = rhs2, lam2 >= 0
    if not eq1 and s22 > 1e-24:
        lam2 = (float(a2 @ x0) - rhs2) / s22
        if lam2 >= -1e-12:
            x2 = x0 - lam2 * z2
            if feasible(x2):
                candidates.append(x2)

    # Case 3: both active:
    # a1^T (x0 + l1 z1 - l2 z2) = rhs1
    # a2^T (x0 + l1 z1 - l2 z2) = rhs2
    M2 = np.array([[s11, -s12], [s12, -s22]], dtype=np.float64)
    r2 = np.array([rhs1 - float(a1 @ x0), rhs2 - float(a2 @ x0)], dtype=np.float64)
    det = M2[0, 0] * M2[1, 1] - M2[0, 1] * M2[1, 0]
    if abs(det) > 1e-24:
        sol = np.linalg.solve(M2, r2)
        x12 = x0 + sol[0] * z1 - sol[1] * z2
        if feasible(x12, tol=1e-9):
            candidates.append(x12)

    if candidates:
        return min(candidates, key=quad_val)

    # Fallback: project directly toward feasibility (minimum-norm feasible step in G-metric)
    if abs(det) > 1e-24:
        sol = np.linalg.solve(M2, r2)
        return x0 + sol[0] * z1 - sol[1] * z2
    return np.zeros_like(g_obj)
class H2ISnapProblem:
    """Exact 1-body evaluator & Jacobian in native offset space o = W^{rho,c} (RC vars)."""

    def __init__(self, npz_path: Path, ctx: dict):
        self.path = npz_path
        self.ctx = ctx
        with np.load(npz_path, allow_pickle=False) as z:
            self.q = np.array(z["angle_words"], dtype=np.uint8)
            self.edges = validate_tree(z["tree_edges"])
            self.w = np.array(z["W"], dtype=np.float64)
            self.h2_i = np.array(z["H2_I"], dtype=np.float64)
            self.u_stored = np.array(z["U"], dtype=np.float64)
        self.r, self.b, self.c = self.w.shape
        self.rc = self.r * self.c
        self.o0 = self.h2_i - self.w.sum(axis=1)
        # Reconstruct exact decoded vectors from angle_words (identical to dfthc_math)
        u_all = decode_words(self.q, self.edges)
        u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
        self.rows = u_all[:N].copy()  # (76, 76)
        self.u2 = u_all[N:].reshape(self.r, self.b, N)
        # Build exact symmetrized X_rho_c (RC, D) identically to dfthc_math
        self.Y = build_Y_flat(self.u2, self.w)  # (RC, D)
        self.P_rows = pack_proj(self.rows)  # (76, D)
        self.L_w = np.abs(self.w).sum(axis=1).ravel()  # (RC,)
        self.s_w = self.w.sum(axis=1).ravel()  # (RC,)
        self.base = ctx["base"]
        self.g0 = float(ctx["g0"])

    def update_w_rotated(self, w_new: np.ndarray) -> None:
        self.w = w_new.copy()
        self.Y = build_Y_flat(self.u2, self.w)
        self.L_w = np.abs(self.w).sum(axis=1).ravel()
        self.s_w = self.w.sum(axis=1).ravel()

    def eval_exact(self, o_flat: np.ndarray, rows: np.ndarray | None = None, P_rows: np.ndarray | None = None) -> dict:
        rows_use = self.rows if rows is None else rows
        P_use = self.P_rows if P_rows is None else P_rows
        h1p = self.base - unpack_sym(o_flat @ self.Y)
        ev, V = np.linalg.eigh(h1p)
        _, col_idx = linear_sum_assignment(-np.abs(rows_use @ V))
        ev_m = ev[col_idx]
        V_m = V[:, col_idx].T  # (76, 76), row i is matched eigenvector for q_i
        E_pack = ev_m @ P_use - pack_sym(h1p)  # (D,)
        e1 = float(np.linalg.norm(E_pack))
        lam_h1 = float(np.abs(ev).sum())
        w_B = self.s_w + o_flat
        lam_h2 = 0.25 * float(np.sum((self.L_w + np.abs(w_B)) ** 2))
        lam = lam_h1 + lam_h2
        gap = self.g0 - 2.0 * float(np.minimum(ev, 0.0).sum()) + 0.5 * float(o_flat @ o_flat)
        leff = math.sqrt(gap * (2.0 * lam - gap)) if 0.0 < gap < 2.0 * lam else float("inf")
        return dict(
            h1p=h1p,
            ev=ev,
            V=V,
            ev_m=ev_m,
            V_m=V_m,
            E_pack=E_pack,
            e1=e1,
            e1_mHa=1000.0 * e1,
            Lambda=lam,
            E_gap=gap,
            lambda_eff=leff,
            min_ev_gap=float(np.min(np.diff(ev))),
        )

    def jacobian_and_grads(self, o_flat: np.ndarray, st: dict, P_rows: np.ndarray | None = None, eps_abs: float = 1e-7):
        P_use = self.P_rows if P_rows is None else P_rows
        # diag[k, i] = v_m[i]^T X_k v_m[i] = Y[k] . pack(v_m[i] v_m[i]^T)
        PV = pack_proj(st["V_m"])  # (76, D)
        diag = self.Y @ PV.T  # (RC, 76)
        J = self.Y - diag @ P_use  # (RC, D)
        ev_m = st["ev_m"]
        # Exact gradient of E_gap: g = g0 - 2 sum_{ev<0} ev + 0.5 ||o||^2
        # d(ev_i)/do_k = -diag[k, i]  =>  d(-2 sum_{ev<0} ev)/do_k = +2 sum_{ev<0} diag[k, i]
        grad_gap = o_flat + 2.0 * diag[:, ev_m < 0.0].sum(axis=1)
        # Smooth gradient of Lambda:
        # d(sum |ev|)/do_k = -sum sgn(ev) diag[k, i]
        # d(0.25 (L + |s+o|)^2)/do_k = 0.5 (L + |s+o|) sgn(s+o) = 0.5 (L * sgn(s+o) + (s+o))
        b = self.s_w + o_flat
        sgn_b = b / np.sqrt(b * b + eps_abs * eps_abs)
        grad_lam = -diag @ np.sign(ev_m) + 0.5 * (self.L_w * sgn_b + b)
        # grad(lambda_eff) = ((Lambda - gap)*grad_gap + gap*grad_lam) / lambda_eff
        gap, lam, leff = st["E_gap"], st["Lambda"], st["lambda_eff"]
        grad_leff = ((lam - gap) * grad_gap + gap * grad_lam) / max(leff, 1e-12)
        return J, grad_gap, grad_lam, grad_leff

# Adapted from exp3b_exact_manifold_h2i.py, Apache-2.0
def project_onto_gap_manifold(
    prob: H2ISnapProblem, o_init: np.ndarray, gap_target: float, tol: float = 1e-9, max_steps: int = 4
) -> tuple[np.ndarray, dict, bool]:
    """Exact Newton-Raphson projection onto {o : E_gap(o) = gap_target} using fresh gradients."""
    o = o_init.copy()
    for _ in range(max_steps):
        st = prob.eval_exact(o)
        dg = gap_target - st["E_gap"]
        if abs(dg) <= tol:
            return o, st, True
        _, gg, _, _ = prob.jacobian_and_grads(o, st)
        n2 = float(gg @ gg)
        if n2 < 1e-24:
            return o, st, False
        # Damped Newton step if dg is large
        step = (dg / n2) * gg
        sn = float(np.linalg.norm(step))
        if sn > 0.25:
            step *= 0.25 / sn
        o = o + step
    st = prob.eval_exact(o)
    return o, st, abs(st["E_gap"] - gap_target) <= 1e-8
def optimize_on_gap_manifold(
    prob: H2ISnapProblem,
    lambda_limit: float,
    gap_target: float = AIM_GAP,
    max_iter: int = 160,
    allow_copy_rotate: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Riemannian Projected Levenberg-Marquardt on the exact manifold E_gap(o) = gap_target."""
    o = prob.o0.ravel().copy()
    w_cur = prob.w.copy()
    o, st, ok = project_onto_gap_manifold(prob, o, gap_target)
    best_o = o.copy()
    best_w = w_cur.copy()
    best_st = st
    mu = 1e-4
    accepted_iters = 0
    rot_count = 0

    for it in range(max_iter):
        J, gg, gl, gle = prob.jacobian_and_grads(o, st)
        E = st["E_pack"]
        G = J @ J.T
        G.flat[:: prob.rc + 1] += mu
        g_obj = J @ E

        # Tangent equality: gg^T step = gap_target - st["E_gap"] (~0)
        # Inequality: gle^T step <= (lambda_limit - st["lambda_eff"])
        # When we're RIGHT AT lambda_limit, ask for a tiny inward safety margin (-1e-6 * mu_s)
        # so curved steps don't overshoot lambda_limit!
        slack = lambda_limit - st["lambda_eff"]
        rhs_gap = gap_target - st["E_gap"]
        step = solve_2const_qp(G, g_obj, gg, rhs_gap, True, gle, slack)
        snorm = float(np.linalg.norm(step))
        if snorm > 0.5:
            step *= 0.5 / snorm
            snorm = 0.5
        if snorm < 1e-11:
            break

        # If slack is near 0 and linear tangent step might curve slightly above lambda_limit,
        # also prepare a second-order curvature-corrected inward direction along -proj_tangent(gl)!
        gg_u = gg / max(float(np.linalg.norm(gg)), 1e-24)
        gl_tan = gl - float(gl @ gg_u) * gg_u
        gl_tan_norm = float(np.linalg.norm(gl_tan))

        accepted = False
        for alpha in (1.0, 0.5, 0.2, 0.07, 0.02, 0.005):
            for tilt in (0.0, 0.12) if slack < 1e-4 and gl_tan_norm > 1e-12 else (0.0,):
                d_try = alpha * step
                if tilt > 0.0:
                    d_try = d_try - (tilt * alpha * snorm / gl_tan_norm) * gl_tan
                o_proj, st_try, proj_ok = project_onto_gap_manifold(prob, o + d_try, gap_target)
                if not proj_ok:
                    continue
                if st_try["lambda_eff"] <= lambda_limit + 1e-11 and st_try["e1"] < st["e1"] - 1e-10:
                    o = o_proj
                    st = st_try
                    accepted = True
                    accepted_iters += 1
                    if alpha >= 0.5 and tilt == 0.0:
                        mu = max(1e-7, mu * 0.4)
                    elif alpha < 0.2:
                        mu = min(1e2, mu * 2.5)
                    break
            if accepted:
                break

        if accepted:
            if st["e1"] < best_st["e1"]:
                best_o = o.copy()
                best_w = w_cur.copy()
                best_st = st
        else:
            mu *= 8.0
            if mu > 5e2:
                if allow_copy_rotate and rot_count < 2:
                    w_rot, o_rot = rotate_copies_cpu(prob.w, o.reshape(prob.r, prob.c), steps=180)
                    prob.update_w_rotated(w_rot)
                    w_cur = w_rot.copy()
                    o, st, _ = project_onto_gap_manifold(prob, o_rot.ravel(), gap_target)
                    rot_count += 1
                    mu = 1e-3
                    if st["e1"] <= best_st["e1"] + 1e-12 and st["lambda_eff"] <= lambda_limit + 1e-11:
                        best_o = o.copy()
                        best_w = w_cur.copy()
                        best_st = st
                    continue
                break

        if allow_copy_rotate and (it + 1) % 25 == 0 and rot_count < 2:
            w_rot, o_rot = rotate_copies_cpu(prob.w, o.reshape(prob.r, prob.c), steps=150)
            prob.update_w_rotated(w_rot)
            w_cur = w_rot.copy()
            o, st, _ = project_onto_gap_manifold(prob, o_rot.ravel(), gap_target)
            rot_count += 1
            if st["e1"] <= best_st["e1"] + 1e-12 and st["lambda_eff"] <= lambda_limit + 1e-11:
                best_o = o.copy()
                best_w = w_cur.copy()
                best_st = st

    return best_o.reshape(prob.r, prob.c), best_w, dict(
        e1_mHa=best_st["e1_mHa"],
        E_gap=best_st["E_gap"],
        Lambda=best_st["Lambda"],
        lambda_eff=best_st["lambda_eff"],
        delta_o_l2=float(np.linalg.norm(best_o - prob.o0.ravel())),
        delta_o_linf=float(np.max(np.abs(best_o - prob.o0.ravel()))),
        iters_accepted=accepted_iters,
        copy_rotations=rot_count,
    )

# Adapted from endgame.py, Apache-2.0
def finish_chain(p,key,state,stages=240,inner=112):
    x,e,w,o,L,spec=state
    original=x.copy()
    job=init(p,x,e,w,L)
    n=int(job.active.sum())
    counts=np.unique(np.rint(np.geomspace(8,n,stages)).astype(int))
    base=job.nu-n
    for i,c in enumerate(counts):
        guard(t)
        job.lock(base+int(c),i+1)
        th,_=job.split(job.x)
        th[~job.active]=(th[~job.active]/STEP).round().clamp(-32,31)*STEP
        job.solve(inner)
        if i%10==8:job.polish(3,96)
        if i%20==0:
            job.checkpoint('shl_'+key,i)
            log('shl',key=key,stage=i,mha=job.anchor(),**stats())
    y,w,o,row=relax(p,job,20,104)
    x=x.copy()
    x[N:]=snap(y)
    H=hamiltonian(p,decode(y,e).reshape(*w.shape[:2],N),w,o)
    # Descend on the distinct one-body addresses, protecting all prior words.
    mask=np.tile(locked(L),(N,1))
    for _ in range(60):
        remain=np.flatnonzero(~mask)
        if not len(remain):break
        v=decode(x[:N],e)
        _,_,_,vals,_=co_matched(H,v)
        _,amp=co_chart_gradient(x[:N],e,np.zeros_like(v))
        score=np.abs(vals[:,None]*amp).ravel()
        pick=remain[score[remain].argsort()[::-1][:max(24,int(.12*len(remain)))]]
        mask.flat[pick]=True
        x[:N].flat[pick]=snap(x[:N].flat[pick])
        x[:N],_=fit_one(H,x[:N],e,mask,steps=32)
    assert mask.all() and np.array_equal(x[:,locked(L)],original[:,locked(L)])
    audit(x,range(15),spec)
    q=words(x)
    q[:N],_,_=co_polish_one(H,q[:N],e,rounds=8,protected=locked(L))
    p.chem.e=e
    tmp=ROOT/'runs'/f'{key}_pre.npz'
    co_store(p.chem,q,w,o,tmp)
    problem=H2ISnapProblem(tmp,dict(base=p.chem.base,g0=p.chem.g0))
    val=problem.eval_exact(problem.o0.ravel())
    off,w,info=optimize_on_gap_manifold(problem,val['lambda_eff']+.005,3.91491205,90,False)
    dst=ROOT/'runs'/f'{key}_end.npz'
    co_store(p.chem,q,w,off.reshape(w.shape[0],-1),dst)
    assert np.array_equal(q[:,locked(L)],words(original)[:,locked(L)])
    audit((q.astype(int)+64)%128-64,range(15),spec)
    save(ROOT/'receipts'/f'{key}_snap.json',dict(metrics=row,snap=info,sha256=sha(dst)))
    return dst
def raw_final(dst):
    with np.load(dst,allow_pickle=False) as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        off=z['H2_I']-w.sum(1)
    raw=ref.load_reference(ref.check_fcidump())
    _,S,beta=fixed()
    met=dm.evaluate_dfthc_angle_words(q,w,off,S,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    passed=bool(met['error_1']<=.020 and met['error_2']<=.020 and met['E_gap']>=3.914912 and met['gap_in_domain'])
    save(ROOT/'receipts'/(dst.stem+'_raw.json'),dict(metrics=met,passed=passed,sha256=sha(dst)))
    if passed:
        import shutil
        shutil.copyfile(dst,ROOT/'exports'/dst.name)
    return passed
def experiment(p,shape):
    global ROOT,SEED
    SEED=shape
    r=int(shape.split('_')[0])
    sig=sha(find_seed(shape))[:12]+'_'+sha(__file__)[:10]
    ROOT=BASE/shape/sig
    for folder in ('receipts','runs','waves','exports','checkpoints'):(ROOT/folder).mkdir(exist_ok=True,parents=True)
    guard(t)
    if args.smoke:
        start=source(p,r,'natural')
        xt,ed,w,o,_,_=start
        st=wave(p,'smoke_pair',start,14,(16,12,True))
        assert len(st[-1])==1
        check,_=load('smoke_pair')
        assert np.array_equal(check[0],st[0])
        wave(p,'smoke_pair2',check,12,(12,12,True))
        anchor(p,'low',r)
        st,_=load('deep%d_low'%r)
        wave(p,'smoke_fwd',st,1,(16,10,False))
        return
    profiles={'pair16L12':(16,12,True),'pair12L12':(12,12,True),
              'pair16L10':(16,10,True),'forward16L12':(16,12,False),
              'forward16L10':(16,10,False),'forward12L12':(12,12,False)}
    for key,(rank,l,pair) in profiles.items():
        reached=None
        for k in range(8 if pair else 14):
            name=key+'_k'+str(k)
            if not (ROOT/'waves'/f'{name}.npz').exists():
                if k==0:
                    if pair:
                        state=source(p,r,'natural')
                        x,e,w,o,L,spec=state
                        v=decode(x[N:],e).reshape(*w.shape[:2],N)
                        m,H=co_summary(p.chem,tensor(v,w),w,o)
                        persist(name,state,dict(e_c=p.error(gpu(v),gpu(w)),e1_partial=1000*np.linalg.norm(co_matched(H,decode(x[:N],e))[0]),**m))
                    else:
                        anchor(p,'low',r)
                        state,row=load('deep%d_low'%r)
                        persist(name,state,row)
                else:wave(p,name,state,16-2*k if pair else k,(rank,l,pair))
            state,row=load(name)
            if row['e_c']>21:break
            if k>=7 and row['e_c']<=17.5:reached=name
        if reached:
            dst=finish_chain(p,reached,load(reached)[0])
            log('final',key=reached,passes_raw=raw_final(dst))
        flush()
def execute():
    global ROOT
    ROOT=BASE
    guard()
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    total=t.cuda.get_device_properties(0).total_memory
    t.cuda.set_per_process_memory_fraction(min(.27,2200*1048576/total))
    t.backends.cuda.matmul.allow_tf32=False
    log('device',device=t.cuda.get_device_name(),cap_mib=2200)
    p=Problem()
    for shape in args.shapes:
        p.chem.prev=None
        experiment(p,shape)
if __name__=='__main__':
    try: execute()
    finally:
        if t.cuda.is_initialized():
            t.cuda.synchronize()
            clear=getattr(t._C,'_cuda_clearCublasWorkspaces',None)
            if clear:clear()
            flush()
            print('allocator release',stats(),flush=True)
            save(BASE/'device.json',dict(rss_peak=peak(),**stats()))

