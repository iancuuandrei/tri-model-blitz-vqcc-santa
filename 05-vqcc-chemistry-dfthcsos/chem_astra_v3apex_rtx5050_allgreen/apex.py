#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V1-APEX contributors
# Modified 2026 by V2-APEX contributors.
"""V2-APEX. Anchored RTX 5050 solver for cold FeMoCo76o113e fits.

No trained input option. Input paths are relative to the official package.
The objective uses isometric symmetric packing. The solver maintains actual
unique orbital rows and aggregates tied adjoints before applying the chart.
The Opus tree search and offset dual, Fable metric and Neon polar seed are
adapted from the Council #4 algorithms. This program never imports a trainer.
"""
from __future__ import annotations
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment
import torch as t

HERE = Path(__file__).resolve().parent
OFFICIAL = Path(os.environ.get("DFTHCSOS", HERE.parents[1] / "data/official/verifiers/dfthcsos"))
sys.path.insert(0, str(OFFICIAL.parent))
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref

FCI = "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"
SHIFT = "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87"
CHECKER = "ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8"
N, B, D = 76, 127, 2926
I, J = np.tril_indices(N)
SC = np.sqrt(1.0 + (I != J))
STEP = np.pi/64
FLOOR, AIM = 3.914898, 3.914912
F64, F32 = t.float64, t.float32
SHAPES = {"R11": (11,37), "R10": (10,41), "R9": (9,45), "R9B": (9,45), "T14": (14,30)}
GAMMA, BETA = 8.0319e-6, 1.e-5
MIB = 1024**2
clock = time.perf_counter

def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def js(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))

def savejson(path, info):
    path.write_text(json.dumps(info, indent=2, default=js, allow_nan=False)+"\n", encoding="utf-8")

def gpu(x, dt=F64):
    return t.as_tensor(x, device="cuda", dtype=dt).contiguous()

def cpu(x):
    return x.detach().cpu().numpy().copy()

def mem():
    m = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits","-i","0"], text=True)
    return int(m.strip())

class Log:
    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True, exist_ok=False)
        self.t0 = self.laststage = clock()
        self.peak = 0

    def __call__(self, tag, stage=False, **kw):
        if stage:
            t.cuda.synchronize()
            val = mem()
            self.peak = max(val, self.peak)
            kw.update(stage_s=clock()-self.laststage, smi_MiB=val, peak_sample_MiB=self.peak)
            self.laststage = clock()
            if t.cuda.max_memory_reserved()>3072*MIB:
                raise RuntimeError("trainer memory guard")
        kw.update(tag=tag, elapsed_s=round(clock()-self.t0,5),
                  allocated_peak_MiB=t.cuda.max_memory_allocated()/MIB,
                  reserved_peak_MiB=t.cuda.max_memory_reserved()/MIB)
        line = json.dumps(kw, default=js, allow_nan=False)
        with (self.path/"events.jsonl").open("a", encoding="utf-8") as f:
            print(line,file=f)
        print(self.path.name, line, flush=True)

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

def tensor(u, w, tie):
    return (w.transpose(0,2,1) @ proj(u)[tie]).reshape(-1,D)

def angles(u, edges):
    v = u.copy()
    th = np.empty((len(v),N-1))
    for k in reversed(range(N-1)):
        a,b = edges[k]
        th[:,k] = np.arctan2(v[:,b],v[:,a])
        v[:,a] = np.hypot(v[:,b],v[:,a])
    return th

def decode(q, edges):
    return unit(dm.reconstruct_u_vectors(q.astype(np.float64)/64,edges))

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
        if tuple(self.hashes.values()) != (FCI, SHIFT, CHECKER, "a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39"):
            raise ValueError(self.hashes)
        self.fixed = ref.load_fixed_shifts()
        self.S = dm.symmetric_from_lower(self.fixed["Hsym_lower"],N).astype(float)
        self.beta = float(self.fixed["H1_I"].item())-np.trace(self.S)/2
        self.raw = v = ref.load_reference(ref.check_fcidump())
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

def layout(r):
    a = np.arange(N+r*B)
    if r==14:
        a ^= ((a>>10)&1)*1920
    assert np.array_equal(a[:N],np.arange(N)) and a[N:].min()>=N
    labels,tie = np.unique(a[N:],return_inverse=True)
    tie = tie.reshape(r,B)
    gram = np.zeros((len(labels),len(labels)),bool)
    incidence = np.zeros((r,len(labels)))
    for i,ids in enumerate(tie):
        assert len(set(ids))==B
        gram[ids[:,None],ids]=True
        incidence[i,ids]=1
    if r==14:
        assert len(labels)==948 and np.bincount(tie.ravel()).max()==2
    return tie,labels,incidence,int(gram.sum())

def align(incidence,cov,rng):
    """Maximum weighted orbital-support overlap by 80 two-swap descents."""
    g = incidence@incidence.T
    np.fill_diagonal(g,0.)
    r = len(g)
    f = unit(cov.reshape(r,-1))
    chem = f@f.T
    np.fill_diagonal(chem,0.)
    best = -1.
    for i in range(80):
        p = rng.permutation(r) if i else np.arange(r)
        while True:
            s = chem[p][:,p]
            v = g@s
            # Remove the double-counted edge between the two swapped vertices.
            delta = v+v.T-v.diagonal()[:,None]-v.diagonal()+2*g*s
            x,y = np.unravel_index(delta.argmax(),delta.shape)
            if delta[x,y]<1e-11:
                break
            p[x],p[y] = p[y],p[x]
        merit = np.sum(s*g)/g.sum()
        if merit>best:
            best,perm = merit,p.copy()
    return perm,best

def polar(raw,r,c,tie,incidence,log):
    """Quartimax rotation of the top RC modes, then balanced ray allocation."""
    k = r*c
    d,v = la.eigh(raw.M,subset_by_index=(D-k,D-1),check_finite=False)
    root = np.ascontiguousarray((v[:,::-1]*np.sqrt(d[::-1].clip(0))).T)
    x = unpack(root).reshape(k,-1)
    for _ in range(20):
        l,_,rt = np.linalg.svd(x@(x*x*x).T,full_matrices=False)
        x = (l@rt).T@x
    x = x.reshape(k,N,N)
    profile = unit((x*x).sum(2))
    order = np.argsort(-np.linalg.norm(x.reshape(k,-1),axis=1))
    centers = [order[0]]
    while len(centers)<r:
        overlap = (profile@profile[centers].T).max(1)
        overlap[centers]=2.
        centers.append(order[np.argmin(overlap[order])])
    centers = profile[centers]
    for _ in range(12):
        groups = [[] for _ in range(r)]
        scores = profile@centers.T
        for j in order:
            h = next(i for i in np.argsort(-scores[j]) if len(groups[i])<c)
            groups[h].append(j)
        groups = np.asarray(groups)
        centers = unit(profile[groups].mean(1))
    cov = (x@x)[groups].sum(1)
    rng = np.random.default_rng(42)
    if r==14:
        perm,merit = align(incidence,cov,rng)
        groups,cov = groups[perm],cov[perm]
        log("alignment",restarts=80,merit=merit,groups=perm)
    e,v = np.linalg.eigh(x)
    vec = v.transpose(0,2,1)
    u = np.empty((incidence.shape[1],N))
    supports = {}
    for j,row in enumerate(incidence.T):
        supports.setdefault(tuple(np.flatnonzero(row)),[]).append(j)
    for sig,ids in supports.items():
        ind = list(sig)
        basis = np.linalg.eigh(cov[ind].sum(0))[1][:,::-1].T
        fac = groups[ind].ravel()
        scores = abs(e[fac]).ravel()
        rows = vec[fac].reshape(-1,N)[np.argsort(-scores)]
        # Joint support rays followed by large eigen-directions of individual copies.
        m = N if len(sig)>1 else N//2
        pool = np.concatenate([basis[:m],rows,basis[m:]])
        chosen = np.empty((len(ids),N))
        count = 0
        for a in pool:
            if count and np.max(np.abs(chosen[:count]@a))>.965:
                continue
            chosen[count]=a
            count+=1
            if count==len(ids):
                break
        chosen[count:]=unit(rng.standard_normal((len(ids)-count,N)))
        u[ids]=chosen
    z = proj(u)[tie]
    w = np.linalg.solve(z@z.transpose(0,2,1)+1e-3*np.eye(B),z@pack(x[groups]).transpose(0,2,1))
    return u,w,root

def carrier(u,w,tie):
    y = tensor(u,w,tie)
    a = np.zeros((len(u),D))
    for idx,ww,yy in zip(tie,w,y.reshape(len(w),-1,D)):
        a[idx] += ww@yy
    return a

def stiffness(u,w,tie,edges):
    a = carrier(u,w,tie)
    return (a*a).sum(1,keepdims=True)*(u*u@splitmass(edges).T)

def price(h):
    return h/(1+(h/2.6e-8)**.385)

def pooled_tree(u,w,tie,root,log):
    """Fit the Opus concave price law before flatness training.
    Pool cold spectral eigen-rays with the polar shared carriers. Both sets are
    generated here from the current input. No topology or cached edges are read.
    """
    a = carrier(u,w,tie)
    val,vec = np.linalg.eigh(unpack(root))
    pick = np.argsort(-abs(val),axis=1)[:,:5]
    extra = np.take_along_axis(vec.transpose(0,2,1),pick[:,:,None],axis=1)
    mass = 4*(a*a).sum(1)[:,None]*u**2
    tail = (4*np.take_along_axis(val,pick,axis=1)**4)[:,:,None]*extra**2
    leaf = np.concatenate([mass,tail.reshape(-1,N)])
    # Price-aware agglomeration gives a fully data-dependent starting tree.
    kids = {}
    verts = list(range(N))
    sums = list(leaf.T)
    while len(verts)>1:
        # Attach the cheapest subtree to the cheapest partner after pooling.
        costs = [price(sums[i]).sum() for i in verts]
        x = verts.pop(int(np.argmin(costs)))
        mass2 = np.array([sums[i] for i in verts])
        y = verts.pop(int(np.argmin(price(mass2+sums[x]).sum(1))))
        kids[len(sums)] = [x,y]
        verts.append(len(sums))
        sums.append(sums[x]+sums[y])
    root_id = verts[0]
    # Monotone subtree exchange and prune/regraft descent. The cost of the
    # untouched subtrees cancels, including that of the subtree being moved.
    def walk(v):
        if v<N:
            return (v,leaf[:,v])
        x,y = kids[v]
        i,a = walk(x)
        j,b = walk(y)
        if i>j:
            i,j = j,i
        ids[v]=[i,j]
        m[v]=a+b
        return i,m[v]
    def trial():
        m.clear()
        ids.clear()
        walk(root_id)
        return sum(price(a).sum() for a in m.values())
    m,ids = {},{}
    value = initial = trial()
    # Search every oriented prune/regraft move. Cache ancestry to score
    # only changed branches. FP32 filters moves, FP64 accepts the exact cost.
    def optimize():
        nonlocal root_id
        nn=2*N-1
        val=trial()
        for iteration in range(90):
            anc=np.zeros((nn,nn),np.float32)
            par=np.full(nn,-1)
            todo=[root_id]
            while todo:
                p=todo.pop()
                for j in kids.get(p,[]):
                    par[j]=p
                    anc[j]=anc[p]
                    anc[j,p]=1
                    todo.append(j)
            mass=gpu(np.stack([leaf[:,i] if i<N else m[i] for i in range(nn)]),F32)
            mask=gpu(np.arange(nn)>=N,F32)
            a=gpu(anc,F32)
            cost=price(mass).sum(1)*mask
            ids=np.flatnonzero(par>=0)
            candidates=[]
            for i in range(0,len(ids),16):
                sub=ids[i:i+16]
                x=gpu(sub,t.long)
                parents=gpu(par[sub],t.long)
                left=(mass[None]-a[x,:,None]*mass[x,None,:]).clamp_min_(0)
                c0=price(left).sum(2)
                c1=price(left+mass[x,None,:]).sum(2)
                delta=(c1-c0)*mask
                rows=t.arange(len(sub),device="cuda")
                delta[rows,parents]=0
                removed=-cost[parents]+((c0-cost)*a[parents]).sum(1)
                totals=removed[:,None]+delta@a.T+c1
                totals.masked_fill_(a.T[x]>0,math.inf)
                totals[rows,x]=math.inf
                totals[rows,parents]=math.inf
                candidates.append(totals)
            z=cpu(t.cat(candidates))
            ii,y=np.unravel_index(z.argmin(),z.shape)
            if z[ii,y]>-1e-7*val:
                break
            x=int(ids[ii])
            y=int(y)
            p=int(par[x])
            gp=int(par[p])
            saved={i:s.copy() for i,s in kids.items()}
            prev=root_id
            sibling=kids[p][1-kids[p].index(x)]
            if gp>=0:
                kids[gp][kids[gp].index(p)]=sibling
            else:
                root_id=sibling
            up=next((k for k,sub in kids.items() if k!=p and y in sub),None)
            if up is None:
                root_id=p
            else:
                kids[up][kids[up].index(y)]=p
            kids[p]=[x,y]
            test=trial()
            if test>=val:
                kids.clear()
                kids.update(saved)
                root_id=prev
                break
            val=test
        return val
    value=optimize()

    trial()
    todo,out = [root_id],[]
    while todo:
        v=todo.pop(0)
        if v>=N:
            out.append(ids[v])
            todo.extend(kids[v])
    edges=np.asarray(out,dtype="<i8")
    dep=splitmass(edges).sum(0)
    log("tree_locked",price_initial=initial,price_final=value,depth_range=[dep.min(),dep.max()],
        tree_sha256=hashlib.sha256(edges.tobytes()).hexdigest(),edges=edges)
    return edges




# Fused kernels avoid materialising several dense pair tensors. The CUDA
# runtime compiler ships with the specified PyTorch distribution on Windows.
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

class Native:
    def __init__(self):
        # Only the driver and NVRTC distributed with CUDA/PyTorch are needed.
        lib = Path(t.__file__).parent/"lib"
        if os.name=="nt":
            self.rtc=ct.CDLL(str(next(lib.glob("nvrtc64_*_0.dll"))))
            self.drv=ct.WinDLL("nvcuda.dll")
        else:
            self.rtc=ct.CDLL("libnvrtc.so.12")
            self.drv=ct.CDLL("libcuda.so.1")
        rtc=self.rtc
        prog=ct.c_void_p()
        assert_ok(rtc.nvrtcCreateProgram(ct.byref(prog),CUDA_SRC.encode(),b"apex.cu",0,None,None))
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
        for name in ("products","pull","reduce_rows","anchor_residual","chart","chart_pull"):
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

def core_bound(w,o=None):
    """Fixed-offset augmented bound and its derivative for a frozen PSD witness."""
    x = w if o is None else np.concatenate([w,-(o+w.sum(1))[:,None,:]],1)
    g = x@x.transpose(0,2,1)
    d,v = np.linalg.eigh(abs(g))
    b = (v*(d<0)[:,None,:])@v.transpose(0,2,1)
    peak = np.max(np.where(np.eye(x.shape[1],dtype=bool),0.,b),axis=(1,2))
    b *= np.where(peak>1e-14,(1-1.e-9)/np.maximum(peak,1.e-14),0)[:,None,None]
    corr = -.5*np.sum(b*abs(g),axis=(1,2))
    b[corr<=0]=0
    z = ((1.-b)*np.sign(g)-1.)@x
    if o is not None:
        z = z[:,:-1]-z[:,[-1]]
    return float(np.maximum(-g,0).sum()+np.maximum(corr,0).sum()),z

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

def error_out(raw,u):
    """Unrestricted error of the span, including the part on both sides."""
    q,r,p=la.qr(proj(u).T,mode="economic",pivoting=True,check_finite=False)
    q=q[:,abs(np.diag(r))>1.e-12]
    inner=q.T@raw.M@q
    return float(1000*np.linalg.norm(raw.M-(q@inner)@q.T))

def snapshots(raw,tie,edges,u,w,log,tag,hard=False,one=None,o=None,**kw):
    y=tensor(u,w,tie)
    ec=1000*np.linalg.norm(y.T@y-raw.M)
    q=words(angles(u,edges)) if not hard else None
    uq=decode(q,edges) if not hard else u
    yq=tensor(uq,w,tie)
    if o is None:
        o,_=raw.offsets(yq,w,steps=400)
    if one is None:
        ideal=np.linalg.eigh(raw.base-unpack(o.ravel()@yq))[1].T
        one=decode(words(angles(ideal,edges)),edges)
    metrics,_=summary(raw,yq,w,o,one)
    metrics.update(e2_mHa=1000*np.linalg.norm(yq.T@yq-raw.M),e_out_mHa=error_out(raw,u))
    if not hard:
        metrics.update(e_c_mHa=ec,hard_probe="nearest grid, dual offsets, nearest one-body")
    metrics.update(kw)
    log(tag,stage=True,**metrics)
    return metrics



class Engine:
    """Static workspace for one layout. One FP64 anchor, two chart modes."""
    def __init__(self,raw,tie,edges,c,native,log,cone=False):
        self.raw,self.tie,self.edges,self.native,self.log = raw,tie,edges,native,log
        self.r,self.c,self.n = r,c,n = len(tie),c,int(tie.max())+1
        self.k,self.physical=r*c,r*B
        self.ties=gpu(tie.ravel(),t.int32)
        self.index=self.ties.long()
        self.private=n==self.physical
        rev=np.full((n,4),-1,dtype=np.int32)
        for i,v in enumerate(tie.ravel()):
            rev[v,np.flatnonzero(rev[v]<0)[0]]=i
        self.rev=gpu(rev,t.int32)
        sym=np.empty((N,N),np.int32)
        sym[I,J]=sym[J,I]=np.arange(D)
        self.sym=gpu(sym,t.int32)
        self.ij=gpu(np.stack([I,J]),t.int32)
        self.i,self.j,self.sc=gpu(I,t.long),gpu(J,t.long),gpu(SC)
        self.dep=gpu(splitmass(edges).sum(0))
        lev,occupied=[],np.zeros(N,dtype=np.int32)
        for a,b in edges:
            lev.append(int(occupied[a]))
            occupied[a]=occupied[b]=occupied[a]+1
        self.levels=gpu(lev,t.int32)
        self.depth=int(max(lev)+1)
        self.ed=gpu(edges,t.int32)
        self.cone=cone
        self.target=gpu(raw.M if cone else raw.target)
        self.u0=t.empty((n,N),device="cuda",dtype=F64)
        self.w0=t.empty((r,B,c),device="cuda",dtype=F64)
        self.y0=t.empty((r*c,D),device="cuda",dtype=F32)
        self.e0=t.empty_like(self.target)
        self.hinge=t.zeros_like(self.w0)
        self.offset=t.zeros((),device="cuda",dtype=F64)
        self.orbital=t.empty((n,n),device="cuda",dtype=F32)
        self.direct_trials=0
        self.beta=gpu(BETA)
        self.gamma=gpu(GAMMA)
        self.mode=None
        self.calls=self.accepted=self.anchors=self.backtracks=0
        self.age=0
        self.next_dual=1000
        self.dual=raw.d.copy()
        self.drift=0.
        self.gmax=0.
        self.graphs={}
        self.kron_kl=t.empty((r,B,B),device="cuda",dtype=F64)
        self.kron_gr=t.empty((r,c,c),device="cuda",dtype=F64)
        self.kron_gain=t.empty_like(self.w0)

    def setmode(self,chart):
        if self.mode==chart:
            return
        self.graphs.clear()
        self.mode=chart
        self.width=N-1 if chart else N
        self.nu=self.n*self.width
        self.nw=self.w0.numel()
        self.x=t.zeros(self.nu+self.nw,device="cuda",dtype=F64)
        self.trial=t.empty_like(self.x)
        self.free=t.ones((self.n,self.width),device="cuda",dtype=t.bool)
        self.grad=t.zeros_like(self.x)
        self.diag=t.ones_like(self.free,dtype=F64)
        self.hist_s=t.zeros((15,len(self.x)),device="cuda",dtype=F32)
        self.hist_y=t.zeros_like(self.hist_s)
        self.ri=t.zeros((15,15),device="cuda",dtype=F64)
        self.scale=gpu(1.)
        self.alpha=gpu(1.)
        self.direction=t.zeros_like(self.x)
        self.memory=0

    def split(self,x):
        return x[:self.nu].view(self.n,self.width),x[self.nu:].view_as(self.w0)

    def join(self,a,b):
        return t.cat([a.flatten(),b.flatten()])

    def state(self):
        a,b=self.split(self.x)
        return cpu(a),cpu(b)

    def chart(self,th):
        u=t.empty_like(self.u0)
        amp,cs,sn=(t.empty_like(th) for _ in range(3))
        self.native("chart",(self.n,1),(96,1),th,self.ed,self.levels,u,amp,cs,sn,self.depth)
        return u,amp,cs,sn

    def physical_u(self,x):
        a,_=self.split(x)
        return self.chart(a)[0] if self.mode else a

    def exact(self,x):
        u=self.physical_u(x)
        _,w=self.split(x)
        if self.cone:
            w=w.square()
        p=((u.index_select(1,self.i)*u.index_select(1,self.j))*self.sc)
        if not self.private:
            p=p.index_select(0,self.index)
        y=(w.mT@p.view(self.r,B,D)).view(self.k,D)
        e=t.addmm(self.target,y.T,y,beta=-1.)
        return u,w,y,e

    def full(self,x):
        u,w,y,e=self.exact(x)
        a=(w@y.view(self.r,self.c,D)).view(-1,D)
        if not self.private:
            z=t.zeros((self.n,D),device="cuda",dtype=F64)
            for i,idx in enumerate(self.index.view(self.r,B)):
                z.index_add_(0,idx,a.view(self.r,B,D)[i])
            a=z
        flat=t.dot((a*a).sum(1),(u*u)@self.dep)
        ell=(w*w+1e-8).sqrt().sum(1)
        tax=.5*(ell.square()-w.sum(1).square()).sum()
        err=e.square().sum()
        f=.25*err+self.gamma*flat+self.beta*tax+(self.hinge*w).sum()+self.offset
        return float(f),float(err.sqrt()*1000)

    def anchor(self):
        u,w,y,e=self.exact(self.x)
        self.u0.copy_(u)
        self.w0.copy_(w)
        self.y0.copy_(y)
        self.e0.copy_(e)
        self.limit=(.004 if self.r==11 else .006)**2*float(y.square().sum())
        self.anchors+=1
        self.age=0
        return float(e.square().sum().sqrt()*1000)

    def gather(self,v):
        if not self.private:
            v=v.index_select(0,self.index)
        return v.view(self.r,B,D)

    def scatter(self,a):
        if self.private:
            return a.view(self.n,D)
        out=t.empty((self.n,D),device="cuda",dtype=F32)
        self.native("reduce_rows",((D+255)//256,self.n),(256,1),a,self.rev,out)
        return out

    def fg(self):
        th,q=self.split(self.trial)
        w=q.square() if self.cone else q
        if self.mode:
            u,amp,cs,sn=self.chart(th)
        else:
            u=th
            amp=t.ones_like(u)
        wf=w.float()
        p=t.empty((self.r,B,D),device="cuda",dtype=F32)
        dp=t.empty_like(p)
        self.native("products",((D+255)//256,self.physical),(256,1),
                    u,self.u0,self.ties,self.ij,p,dp,self.physical)
        # delta Y = delta W' P + W0' delta P. Each difference is formed
        # before rounding, avoiding subtraction of two rounded dot products.
        dy=t.baddbmm((w-self.w0).float().mT@p,self.w0.float().mT,dp).view(self.k,D)
        x=dy.T@(self.y0+.5*dy)
        e=t.empty_like(x)
        s=(D+31)//32
        blocks=t.empty(s*s,device="cuda",dtype=F64)
        self.native("anchor_residual",(s,s),(32,8),self.e0,x,e,blocks)
        err=blocks.sum()
        y=self.y0+dy
        gy=(y@e).view(self.r,self.c,D)
        yy=y.view(self.r,self.c,D)
        a=self.scatter(wf@yy)
        mu=(a*a).sum(1,dtype=F64)
        if not self.mode:
            mass=(u*u)@self.dep
            ga=self.gather(a*(2*self.gamma*mass[:,None]).float())
            gy=t.baddbmm(gy,wf.mT,ga)
            gw=t.baddbmm(ga@yy.mT,p,gy.mT).double()
            flat=t.dot(mu,mass)
        else:
            gw=(p@gy.mT).double()
            flat=t.zeros_like(err)
        gz=wf@gy
        gu=t.empty_like(u)
        self.native("pull",(self.n,N),(32,1),u,gz,self.sym,self.rev,gu,self.n)
        if self.mode:
            g=t.empty_like(th)
            self.native("chart_pull",(self.n,1),(96,1),gu,self.ed,self.levels,amp,cs,sn,g,self.depth)
            g*=self.free
        else:
            gu+=2*self.gamma*mu[:,None]*self.dep*u
            g=gu-u*(u*gu).sum(1,keepdim=True)
        aabs=(w*w+1.e-8).sqrt()
        ell,sg=aabs.sum(1),w.sum(1)
        tax=.5*(ell.square()-sg.square()).sum()
        gw+=self.beta*(ell[:,None,:]*(w/aabs)-sg[:,None,:])+self.hinge
        if self.cone:
            gw*=2*q
        f=.25*err+self.beta*tax+self.gamma*flat+(self.hinge*w).sum()+self.offset
        info=t.stack([f,1000*err.sqrt(),(dy*dy).sum(dtype=F64),flat,tax])
        return info,self.join(g,gw),mu[:,None]*amp.square()

    def graph(self,name,fn):
        if name not in self.graphs:
            stream=t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                for _ in range(3):
                    fn()
            t.cuda.current_stream().wait_stream(stream)
            graph=t.cuda.CUDAGraph()
            with t.cuda.graph(graph,stream=stream):
                out=fn()
            self.graphs[name]=graph,out
        graph,out=self.graphs[name]
        graph.replay()
        return out

    def eval(self):
        self.calls+=1
        data,g,d=self.graph("fg",self.fg)
        return cpu(data),g,d

    def refresh_metric(self,d):
        # Both orbital and copy Gram eigenproblems are computed in FP64.
        u=cpu(self.physical_u(self.x))[self.tie]
        w=cpu(self.split(self.x)[1])
        if self.cone:
            w=w**2
        k=(u@u.transpose(0,2,1))**2
        gr=w.transpose(0,2,1)@k@w
        if self.cone:
            # Positive cone has the additional diagonal Jacobian dW/dq = 2q.
            hv=2*d
            hw=4*w*gr.diagonal(axis1=1,axis2=2)[:,None,:]
            self.diag.copy_(1./(hv+.006*hv.mean().clamp_min(1.e-15)))
            self.kron_gain.copy_(gpu(1./(hw+.006*max(hw.mean(),1.e-15))))
            return
        if not self.mode:
            # The off-diagonal row block is particularly important for
            # correcting near-collinear rays. On tied layouts sum carriers
            # before building this Gram matrix. Positive diagonal damping
            # makes a Cholesky solve safe even on the first cold steps.
            unique=self.physical_u(self.x)
            ww=self.split(self.x)[1]
            pp=(unique[:,self.i]*unique[:,self.j])*self.sc
            yy=ww.mT@self.gather(pp)
            aa=self.scatter((ww@yy).float())
            uu=unique.float()
            gram=(aa@aa.T)*(uu@uu.T)
            diag=gram.diagonal()
            diag.add_(.008*diag+.00012*diag.mean().clamp_min(1.e-10))
            self.orbital.copy_(.5*t.cholesky_inverse(t.linalg.cholesky(gram)))
        def eig(a):
            val,v=np.linalg.eigh(a)
            floor=1.e-6*np.maximum(1.e-12,val[:,[-1]])
            return np.maximum(val,floor),v
        l,kl=eig(k)
        h,gr=eig(gr)
        self.kron_kl.copy_(gpu(kl))
        self.kron_gr.copy_(gpu(gr))
        # Tikhonov damping stabilizes almost-null copy directions when
        # the smooth tax has substantial curvature at a small weight.
        lift=0.003 if self.accepted<500 else 0.001
        self.kron_gain.copy_(gpu(1./(l[:,:,None]*h[:,None,:]+lift)))
        self.diag.copy_(self.free/(2*t.maximum(d,1.e-8*d.max().clamp(min=1e-12))))

    def pre(self,z):
        a,b=self.split(z)
        l,h=self.kron_kl,self.kron_gr
        if self.cone:
            return self.join(a*self.diag,b*self.kron_gain)
        du=a*self.diag if self.mode else (self.orbital@a.float()).double()
        return self.join(du,l@((l.mT@b@h)*self.kron_gain)@h.mT)

    def lbfgs(self):
        # Compact two-loop recursion with normalized columns (s_i'y_i=1).
        # ri is the inverse of the upper triangular part of S'Y.
        a=self.ri@(self.hist_s@self.grad.float()).double()
        q=self.grad-(a.float()@self.hist_y).double()
        v=self.pre(q)*self.scale
        b=self.ri.T@(a-(self.hist_y@v.float()).double())
        step=v+(b.float()@self.hist_s).double()
        u,w=self.split(step)
        if self.mode:
            u=u*self.free
        else:
            base,_=self.split(self.x)
            u=u-base*(base*u).sum(1,keepdim=True)
        step=self.join(u,w)
        return step,step@self.grad

    def update(self,g_new):
        s=self.trial-self.x
        y=g_new-self.grad
        sy=s@y
        norm=sy.clamp(min=1.e-35).rsqrt()
        ss,yy=(s*norm).float(),(y*norm).float()
        scale=(sy/(y@self.pre(y)).clamp(min=1.e-35)).clamp(1.e-6,10.)
        r=self.ri[1:,1:].clone()
        col=-r@(self.hist_s[1:]@yy).double()
        self.ri[:-1,:-1].copy_(r)
        self.ri[:-1,-1].copy_(col)
        self.ri[-1,-1].fill_(1.)
        self.hist_s[:-1].copy_(self.hist_s[1:].clone())
        self.hist_y[:-1].copy_(self.hist_y[1:].clone())
        self.hist_s[-1].copy_(ss)
        self.hist_y[-1].copy_(yy)
        self.scale.copy_(scale)
        return sy

    def reset(self):
        self.memory=0
        self.ri.zero_()
        self.hist_s.zero_()
        self.hist_y.zero_()
        self.scale.fill_(1.)

    def propose(self):
        a,b=self.split(self.x-self.alpha*self.direction)
        if not self.mode:
            a=a/t.linalg.vector_norm(a,dim=1,keepdim=True)
        self.trial.copy_(self.join(a,b))

    def monitor(self,tag,info):
        u=cpu(self.physical_u(self.x))
        w=cpu(self.split(self.x)[1])
        if self.cone:
            w=w**2
        y=tensor(u,w,self.tie)
        o,self.dual=self.raw.offsets(y,w,self.dual,steps=110)
        bound,_=core_bound(w)
        aug,slope=core_bound(w,o)
        actual=.5*np.sum(abs(w).sum(1)**2-w.sum(1)**2)
        s,h=summary(self.raw,y,w,o)
        pos=2*np.maximum(np.linalg.eigvalsh(h),0).sum()
        lower=math.sqrt(AIM*(-self.raw.g0+bound))
        lower_fixed=math.sqrt(AIM*(-self.raw.g0+aug+pos))
        # Local linearization of a squared excess hinge. Limit the witness
        # lifetime to 50 accepted steps. Keep the actual copy tax independent.
        excess=max(0.,aug+pos-3.15)
        self.hinge.zero_()
        self.offset.zero_()
        if excess>0. and not self.mode and not self.cone:
            gw=cpu(self.split(self.grad)[1])
            strength=min(excess*1.e-7,.05*np.linalg.norm(gw)/max(np.linalg.norm(slope),1.e-30))
            self.hinge.copy_(gpu(slope*strength))
            self.offset.fill_(-float(np.sum(w*slope)*strength))
        self.log("monitor",phase=tag,step=self.accepted,evals=self.calls,anchors=self.anchors,
                 e_raw_mHa=1000*np.linalg.norm(y.T@y-self.raw.M),e_fit_mHa=info[1],joint=info[0],
                 flat=info[3],smooth_tax=info[4],copy_tax=actual,B_core=aug,B_W=bound,
                 lower_any_offset=lower,lower_fixed_offset=lower_fixed,anchor_drift_mHa=self.drift,
                 dual_estimate=s,backtracks=self.backtracks)
        self.next_dual=self.accepted+1000
        return excess>0. and not self.mode and not self.cone

    def solve(self,a,w,steps,tag,locked=None,gamma=GAMMA,beta=BETA,check=False,deadline=None):
        assert (not self.cone and beta==BETA) or (self.cone and beta==0. and locked is None and gamma==0.)
        self.setmode(locked is not None)
        self.gamma.fill_(0. if self.mode else gamma)
        self.beta.fill_(beta)
        self.hinge.zero_()
        self.offset.zero_()
        self.free.fill_(True) if locked is None else self.free.copy_(gpu(~locked,t.bool))
        self.x.copy_(self.join(gpu(a),gpu(w)))
        self.reset()
        self.anchor()
        self.trial.copy_(self.x)
        info,g,d=self.eval()
        self.grad.copy_(g)
        self.refresh_metric(d)
        if check:
            self.gradient_check(info,tag)
        it=0
        hinge_end=-1
        while it<steps:
            if deadline is not None and it%50==0 and clock()>=deadline:
                break
            if self.accepted>=self.next_dual or it==hinge_end:
                if it==hinge_end:
                    self.hinge.zero_()
                    self.offset.zero_()
                    hinge_end=-1
                elif self.monitor(tag,info):
                    hinge_end=it+50
                else:
                    continue
                self.reset()
                self.trial.copy_(self.x)
                info,g,d=self.eval()
                self.grad.copy_(g)
            step,desc=self.graph("lbfgs",self.lbfgs)
            slope=float(desc)
            if not np.isfinite(slope) or slope<=1.e-25:
                if self.memory:
                    self.reset()
                    continue
                break
            self.direction.copy_(step)
            alpha=1.
            success=False
            for back in range(18):
                self.alpha.fill_(alpha)
                self.graph("trial",self.propose)
                got,gg,dd=self.eval()
                # FP64 Armijo comparison and reduction on the anchored
                # residual. Ambiguous comparisons receive a full FP64 replay.
                rhs=info[0]-1.e-4*alpha*slope
                # Large deltas at a cold start have no reliable FP32 error
                # estimate. Use a direct FP64 value for the decision and
                # re-anchor on acceptance, including very early cone steps.
                # R11 used the most conservative direct-replay radius.
                radius2=getattr(self,"replay_radius2",.0001 if self.r==11 else .0009)
                direct=got[2]>radius2 or (self.accepted<30 and not self.mode)
                if direct:
                    got[0],got[1]=self.full(self.trial)
                    self.direct_trials+=1
                good=np.isfinite(got[0]) and got[0]<=rhs
                if np.isfinite(got[0]) and abs(got[0]-rhs)<max(2.e-14,2.e-9*(got[1]*.001)**2):
                    good=self.full(self.trial)[0] <= self.full(self.x)[0]-1.e-4*alpha*slope
                if good:
                    success=True
                    break
                alpha*=.5
                self.backtracks+=1
            if not success:
                if self.memory:
                    self.reset()
                    continue
                break
            sy=float(self.update(gg))
            if not sy>1.e-24:
                self.reset()
            else:
                self.memory=min(15,self.memory+1)
            self.x.copy_(self.trial)
            self.grad.copy_(gg)
            self.accepted+=1
            self.age+=1
            it+=1
            info=got
            if direct or self.age>=45 or got[2]>self.limit:
                precise=self.anchor()
                drift=abs(precise-info[1])
                self.drift=max(self.drift,drift)
                info,g,dd=self.eval()
                self.grad.copy_(g)
                if drift>.0001:
                    raise ArithmeticError(f"FP64 anchor tolerance exceeded: {drift} mHa")
            if it%(160 if self.cone else 90)==0:
                self.refresh_metric(dd)
        self.hinge.zero_()
        self.offset.zero_()
        return (*self.state(),it)

    def gradient_check(self,info,tag):
        rng=np.random.default_rng(312)
        a,w=self.state()
        da=unit(rng.normal(size=a.shape))
        if self.mode:
            da*=cpu(self.free)
        else:
            da-=a*(a*da).sum(1,keepdims=True)
        dw=rng.normal(size=w.shape)*.1
        vec=self.join(gpu(da),gpu(dw))
        vec/=vec.norm()
        analytic=float(self.grad@vec)
        self.direction.copy_(-vec)
        vals=[]
        for eps in (1.e-5,1.e-6,1.e-7):
            vals.clear()
            for h in (eps,-eps):
                self.alpha.fill_(h)
                self.propose()
                vals.append(self.full(self.trial)[0])
            numeric=(vals[0]-vals[1])/(2*eps)
            rel=abs(numeric-analytic)/max(1.e-10,abs(numeric))
            if rel<=.005:
                break
        ref_f,ref_e=self.full(self.x)
        self.log("gradient_check",phase=tag,analytic=analytic,numeric=numeric,relative=rel,
                 anchor_e_mHa=info[1],direct_e_mHa=ref_e,merit_diff=ref_f-info[0],fd_step=eps)
        if rel>.005 or abs(info[1]-ref_e)>.0001:
            raise RuntimeError("full directional derivative check failed")
        self.trial.copy_(self.x)
