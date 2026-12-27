#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V1-APEX contributors
"""V1-APEX. Cold FeMoCo76o113e training and official numerical readback.

No trained input option. Input paths are relative to the official package.
The objective uses isometric symmetric packing. The solver maintains actual
unique orbital rows and aggregates tied adjoints before applying the chart.
The Opus tree search and offset dual, Fable metric and Neon polar seed are
adapted from the Council #4 algorithms. This program never imports a trainer.
"""
from __future__ import annotations
import argparse
import ctypes as ct
import gc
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
import scipy
import scipy.linalg as la
from scipy.optimize import minimize, linear_sum_assignment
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
SHAPES = {"R0": (11,37), "R1": (26,16), "R2": (9,45), "R3": (10,41), "R3L": (14,30)}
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
            if val > 4608:
                raise RuntimeError("device memory guard")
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
        if tuple(self.hashes.values())[:3] != (FCI,SHIFT,CHECKER):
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
    if r==26:
        parity = np.array([x.bit_count()%2 for x in range(32)])
        a ^= (parity[(a>>7)&7]&parity[(a>>7)&25])*(24<<7)
        a ^= ((a>>9)&1)*902
        a ^= ((a>>11)&1)*3452
        a = (a&511)|((a>>1)&512)
    elif r==14:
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
    if r==26:
        assert len(labels)==948 and gram.sum()==277718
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
    if r in (26,14):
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

def random_seed(r,c,n,root,tie):
    gen = np.random.default_rng(17)
    u = unit(gen.standard_normal((n,N)))
    q = np.linalg.qr(gen.standard_normal((r*c,r*c)))[0]
    z = proj(u)[tie]
    w = np.linalg.solve(z@z.transpose(0,2,1)+1e-3*np.eye(B),
                        z@(q@root).reshape(r,c,D).transpose(0,2,1))
    return u,w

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
    def __init__(self,raw,tie,edges,c,native,log):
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
        self.target=gpu(raw.target)
        self.u0=t.empty((n,N),device="cuda",dtype=F64)
        self.w0=t.empty((r,B,c),device="cuda",dtype=F64)
        self.y0=t.empty((r*c,D),device="cuda",dtype=F32)
        self.e0=t.empty_like(self.target)
        self.hinge=t.zeros_like(self.w0)
        self.offset=t.zeros((),device="cuda",dtype=F64)
        self.centered=False
        self.beta=gpu(BETA)
        self.gamma=gpu(GAMMA)
        self.mode=None
        self.calls=self.accepted=self.anchors=self.backtracks=0
        self.age=0
        self.next_dual=500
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
        if self.centered:
            tax=.5*((ell-B*1.e-4).square()-w.sum(1).square()).clamp_min(0.).sum()
        else:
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
        self.limit=.02**2*float(y.square().sum())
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
        th,w=self.split(self.trial)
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
        if self.centered:
            # Centered 10b control: the inactive side of the positive part
            # has zero derivative. Choose the zero subgradient at equality.
            ell=ell-B*1.e-4
            argument=ell.square()-sg.square()
            tax=.5*argument.clamp_min(0.).sum()
            derivative=ell[:,None,:]*(w/aabs)-sg[:,None,:]
            gw+=self.beta*t.where(argument[:,None,:]>0.,derivative,0.)+self.hinge
        else:
            tax=.5*(ell.square()-sg.square()).sum()
            gw+=self.beta*(ell[:,None,:]*(w/aabs)-sg[:,None,:])+self.hinge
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
        k=(u@u.transpose(0,2,1))**2
        gr=w.transpose(0,2,1)@k@w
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
        return self.join(a*self.diag,l@((l.mT@b@h)*self.kron_gain)@h.mT)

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
        if excess>0. and not self.mode:
            gw=cpu(self.split(self.grad)[1])
            strength=min(excess*1.e-7,.05*np.linalg.norm(gw)/max(np.linalg.norm(slope),1.e-30))
            self.hinge.copy_(gpu(slope*strength))
            self.offset.fill_(-float(np.sum(w*slope)*strength))
        self.log("monitor",phase=tag,step=self.accepted,evals=self.calls,anchors=self.anchors,
                 e_raw_mHa=1000*np.linalg.norm(y.T@y-self.raw.M),e_fit_mHa=info[1],joint=info[0],
                 flat=info[3],smooth_tax=info[4],copy_tax=actual,B_core=aug,B_W=bound,
                 lower_any_offset=lower,lower_fixed_offset=lower_fixed,anchor_drift_mHa=self.drift,
                 dual_estimate=s,backtracks=self.backtracks)
        self.next_dual=self.accepted+500
        return excess>0. and not self.mode

    def solve(self,a,w,steps,tag,locked=None,gamma=GAMMA,beta=BETA,check=False):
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
            if self.age>=50 or got[2]>self.limit:
                precise=self.anchor()
                drift=abs(precise-info[1])
                self.drift=max(self.drift,drift)
                info,g,dd=self.eval()
                self.grad.copy_(g)
                if drift>.001:
                    self.reset()
            if it%50==0:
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
        # At a clipping boundary, shrink the centered difference so both
        # probes remain on the same local branch.
        for eps in ((1.e-5,1.e-7,1.e-9) if self.centered else (1.e-5,)):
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
        if rel>.005 or abs(info[1]-ref_e)>.001:
            raise RuntimeError("full directional derivative check failed")
        self.trial.copy_(self.x)




def waterfill(h,rate,seed=17):
    # Minimum extra independent variance for a fixed number of low bits.
    # Reserve actual residues now. Later edits need new verification.
    count=int(round(rate*h.size*6))
    cost=h[...,None]*np.array([3.,12.,48.,192.,768.])
    selected=np.argsort(cost.ravel(),kind="stable")[:count]
    depth=np.bincount(selected//5,minlength=h.size).reshape(h.shape)
    stride=1<<depth
    residue=np.random.default_rng(seed).integers(0,stride)
    return stride,residue

def locked_candidate(engine,th,w,tag,**extra):
    q=words(th)
    u=decode(q,engine.edges)
    vals=snapshots(engine.raw,engine.tie,engine.edges,u,w,engine.log,tag,
                   hard=True,**extra)
    return q,w,vals

def lock(engine,start,rounds,inner,tag,keep=0.,dc=None):
    raw,tie,edges,log=engine.raw,engine.tie,engine.edges,engine.log
    u,w=start
    th=angles(u,edges)
    mask=np.zeros_like(th,dtype=bool)
    stride,residue=(np.ones_like(th,dtype=int),np.zeros_like(th,dtype=int)) if dc is None else dc
    def snap(a):
        return (np.rint((a/STEP-residue)/stride)*stride+residue)*STEP
    if keep>0.:
        h=stiffness(u,w,tie,edges)*stride**2
        k=round(mask.size*keep)
        mask.ravel()[np.argsort(-h.ravel(),kind="stable")[:k]]=True
        # Work in the same angular gauge as the parent if residues matter.
        th[mask]=snap(th)[mask]
        th,w,_=engine.solve(th,w,500,tag+"-open",locked=mask)
    initial=int(mask.sum())
    counts=np.unique(np.rint(np.geomspace(max(initial+1,mask.size*.003),mask.size,rounds)).astype(int))
    accepted0=engine.accepted
    for j,count in enumerate(counts):
        u=dm.reconstruct_u_vectors(th/np.pi,edges)
        h=stiffness(u,w,tie,edges)*stride**2
        h[mask]=-1.
        tolock=count-int(mask.sum())
        ix=np.argpartition(-h.ravel(),tolock-1)[:tolock]
        mask.ravel()[ix]=True
        th[mask]=snap(th)[mask]
        limit=inner if j+1<len(counts) else max(220,inner)
        th,w,it=engine.solve(th,w,limit,tag,locked=mask,check=j==0 and tag=="SHL40")
        if j==0 or (j+1)%10==0 or j+1==len(counts):
            merit,err=engine.full(engine.x)
            log("wave",phase=tag,wave=j+1,locked=count,free=mask.size-count,
                steps=engine.accepted-accepted0,merit=merit,fit_mHa=err)
    assert mask.all() and np.max(np.abs(th-snap(th)))<1.e-10
    q=words(th)
    assert np.all(q.astype(int)%stride==residue)
    return locked_candidate(engine,th,w,tag,rounds=len(counts),accepted=engine.accepted-accepted0,
                            keep=keep,dc_bits=int(np.log2(stride).sum()))

def pair_polish(engine,start,rounds=3,dc=None):
    """Rank-two projector updates for all coordinates on selected row packets.

    A row replacement adds a d' + d a' + (t't) d d' to E. Here d is the
    packed projector difference and a=Y't aggregates every incident group.
    Disjoint group pairs have no quadratic cross term in the change to E.
    Their squared norms still include 2 <Delta_i,Delta_j>. Compare finalists
    against a direct, full precision reconstruction of the raw tensor.
    """
    raw,tie,edges,log=engine.raw,engine.tie,engine.edges,engine.log
    q,w,s=start
    q=q.copy()
    u=decode(q,edges)
    y=tensor(u,w,tie)
    residual=y.T@y-raw.M
    val=float(np.vdot(residual,residual))
    counts=dict(single=0,pairs=0,both_uphill=0,tested=0)
    rng=np.random.default_rng(7630)
    support=np.zeros((len(u),len(w)),dtype=bool)
    coeff=np.zeros((len(u),len(w),w.shape[2]))
    for g,idx in enumerate(tie):
        support[idx,g]=True
        coeff[idx,g]=w[g]
    masses=(coeff*coeff).sum((1,2))
    stride=np.ones_like(q,dtype=int) if dc is None else dc[0]
    no_gain=0
    for loop in range(rounds):
        old=val
        ids=rng.permutation(len(u))
        # Allocate more packets near the threshold. Screen the full 75
        # coordinates in each signed direction and retain six per row.
        packets=16 if val<.023**2 else 4
        for rows in np.array_split(ids[:packets*12],packets):
            nrow=len(rows)
            qs=np.repeat(q[rows],150,axis=0).astype(int)
            turns=np.tile(np.repeat([-1,1],75),nrow)
            cols=np.arange(len(qs))%75
            rid=np.repeat(rows,150)
            qs[np.arange(len(qs)),cols]+=turns*stride[rid,cols]
            qs=(qs%128).astype("u1")
            d=proj(decode(qs,edges))-proj(u[rid])
            # Use d' E d from its exact bilinear form. The other products
            # concern only a small number of rows.
            a=coeff[rows].reshape(nrow,-1)@y
            ar=a@residual
            d2=(d*d).sum(1)
            ad=np.einsum("ijk,ik->ij",d.reshape(nrow,150,D),a).ravel()
            cross=np.einsum("ijk,ik->ij",d.reshape(nrow,150,D),ar).ravel()
            # Preselect with the dominant exact linear and quadratic terms.
            norm_a=np.repeat((a*a).sum(1),150)
            t2=masses[rid]
            dn=2*norm_a*d2+2*ad**2+4*t2*ad*d2+t2**2*d2**2
            score=4*cross+dn
            sel=(np.arange(nrow)[:,None]*150+np.argsort(score.reshape(nrow,150),axis=1)[:,:6]).ravel()
            d,qs,rid=d[sel],qs[sel],rid[sel]
            t2=t2[sel]
            gain=score[sel]+2*t2*np.sum((d@residual)*d,axis=1)
            a=np.repeat(a,6,axis=0)
            b=a+.5*t2[:,None]*d
            bd=b@d.T
            costs=gain[:,None]+gain+4*((b@b.T)*(d@d.T)+bd*bd.T)
            common=(support[rid].astype(int)@support[rid].astype(int).T)>0
            costs[common]=np.inf
            i,j=np.unravel_index(costs.argmin(),costs.shape)
            chosen=[i,j] if costs[i,j]<gain.min() else [int(gain.argmin())]
            counts["tested"]+=150*nrow
            if min(costs[i,j],gain.min())>=-1.e-15:
                continue
            new_u=u.copy()
            new_u[rid[chosen]]=decode(qs[chosen],edges)
            new_y=tensor(new_u,w,tie)
            e=new_y.T@new_y-raw.M
            new_val=float(np.vdot(e,e))
            if new_val<val:
                val,y,u,residual=new_val,new_y,new_u,e
                q[rid[chosen]]=qs[chosen]
                counts["pairs" if len(chosen)==2 else "single"]+=1
                counts["both_uphill"]+=int(len(chosen)==2 and gain[chosen].min()>0)
        no_gain=no_gain+1 if 1000*(math.sqrt(old)-math.sqrt(val))<.002 else 0
        if no_gain>=2:
            break
    if dc is not None:
        assert np.all(q.astype(int)%dc[0]==dc[1])
    # A priced refit is retained only on a strict raw-error improvement.
    th=q.astype(float)*STEP
    _,wp,_=engine.solve(th,w,220,"pair-refit",locked=np.ones_like(q,dtype=bool))
    yp=tensor(u,wp,tie)
    if np.linalg.norm(yp.T@yp-raw.M)**2<val:
        w=wp
    return locked_candidate(engine,th,w,"pairs",**counts)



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

def readback(raw,path):
    params=ref.load_factorization(path)
    w=params["W"]
    with np.load(path,allow_pickle=False) as z:
        q=z["angle_words"]
        edges=z["tree_edges"]
        dtype={k:z[k].dtype.str for k in z.files}
    if not (dtype["W"]==dtype["H2_I"]==dtype["U"]=="<f8" and dtype["angle_words"]=="|u1"
            and dtype["tree_edges"]=="<i8"):
        raise ValueError(dtype)
    if not np.array_equal(params["Hsym_lower"],raw.fixed["Hsym_lower"]) or not np.array_equal(
            np.asarray(params["H1_I"]).reshape(()),np.asarray(raw.fixed["H1_I"]).reshape(())):
        raise ValueError("fixed shift mismatch")
    if np.max(abs(params["U"]-decode(q[N:],edges).reshape(params["U"].shape)))>1.e-13:
        raise ValueError("U does not match the stored angles")
    o=params["H2_I"]-w.sum(1)
    actual=dm.evaluate_dfthc_angle_words(q,w,o,raw.S,raw.beta,raw.raw,
                 brot=7,tree_edges=edges,energy_upper=ref.UPPER_ENERGY)
    passed=bool(actual["gap_in_domain"] and actual["Lambda"]>49. and actual["E_gap"]>FLOOR
                and actual["error_1"]<=.02 and actual["error_2"]<=.02 and np.isfinite(actual["lambda_eff"]))
    branch=bool(passed and actual["error_1"]<=.0199 and actual["error_2"]<=.0199
                and actual["E_gap"]>=3.91491 and actual["lambda_eff"]<=47.)
    return dict(official=actual,passes_chemistry=passed,branch_allowed=branch,
                target=bool(branch and actual["lambda_eff"]<=46.95),stretch=bool(branch and actual["lambda_eff"]<=46.92),
                R0_target=bool(branch and tuple(w.shape)==(11,127,37) and
                               max(actual["error_1"],actual["error_2"])<=.0196),
                archive_sha256=digest(path),input_sha256=raw.hashes,dtypes=dtype,
                shape=list(w.shape),words=list(q.shape),brot=7,
                checker="dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words",
                status="chemistry_pass" if passed else "chemistry_miss")

def finish(engine,best,path):
    raw,tie,edges,log=engine.raw,engine.tie,engine.edges,engine.log
    q,w,_=best
    u=decode(q,edges)
    y=tensor(u,w,tie)
    o0,_=raw.offsets(y,w,steps=4000)
    _,h0=summary(raw,y,w,o0)
    first=decode(words(angles(np.linalg.eigh(h0)[1].T,edges)),edges)
    snapshots(raw,tie,edges,u,w,log,"dual_saddle",hard=True,one=first,o=o0)
    top=None
    for kappa in ((.035,.10,.18,.24) if engine.centered else (.035,.10,.18)):
        o=soften(raw,y,o0,kappa)
        wh,oh=gap_retract(raw,y,w,o)
        yh=tensor(u,wh,tie)
        h=raw.base-unpack(oh.ravel()@yh)
        q1=one_grid(h,edges)
        q1,rows,err=polish_one(h,q1,edges)
        if engine.centered and err>.01945:
            oh=absorb_one(raw,yh,wh,oh,rows)
        os=active_offsets(raw,yh,wh,oh,rows)
        wf,of=gap_retract(raw,yh,wh,os)
        wf,of=rotate(wf,of)
        yf=tensor(u,wf,tie)
        h=raw.base-unpack(of.ravel()@yf)
        q1,rows,err=polish_one(h,q1,edges,rounds=4)
        s,_=summary(raw,yf,wf,of,rows)
        s["e2_mHa"]=1000*np.linalg.norm(yf.T@yf-raw.M)
        log("active_set",kappa=kappa,**s)
        rank=(s["e1_mHa"]>19.90,s["e1_mHa"]>19.60,s["e2_mHa"]>19.90,
              s["e2_mHa"] if err<.0199 else s["e1_mHa"],s["lambda_eff"])
        if top is None or rank<top[0]:
            top=rank,q1,rows,wf,of
        if err<.01960:
            break
    _,one,rows,w,o=top
    local=snapshots(raw,tie,edges,u,w,log,"finish",hard=True,one=rows,o=o)
    tmp=path/"candidate.npz"
    full=np.concatenate([one,q[tie.ravel()]],axis=0).astype("u1")
    np.savez(tmp,tree_edges=edges.astype("<i8"),angle_words=full,
             U=u[tie].astype("<f8"),W=w.astype("<f8"),H2_I=(o+w.sum(1)).astype("<f8"),
             H1_I=np.asarray(raw.fixed["H1_I"],"<f8"),Hsym_lower=np.asarray(raw.fixed["Hsym_lower"],"<f8"))
    receipt=readback(raw,tmp)
    actual=receipt["official"]
    differences=[abs(1000*actual["error_1"]-local["e1_mHa"]),
                 abs(1000*actual["error_2"]-local["e2_mHa"])]
    differences.extend(abs(actual[k]-local[k]) for k in ("Lambda","E_gap","lambda_eff"))
    if max(differences)>2.e-7:
        raise ValueError(f"official mismatch {differences}")
    receipt["independent_absolute_differences_mHa_Ha"]=differences
    if receipt["passes_chemistry"]:
        tmp=tmp.rename(path/"submission.npz")
    receipt["archive"]=tmp.name
    savejson(path/"dfthc_math.json",receipt)
    log("official",stage=True,folder=path.name,metrics=actual,sha256=receipt["archive_sha256"],
        passes=receipt["passes_chemistry"],branch=receipt["branch_allowed"])
    return receipt



def single(raw,native,name,log,args):
    r,c=SHAPES[name]
    tie,labels,inc,p=layout(r)
    log("input",stage=True,shape=[r,B,c],system=ref.SYSTEM,hashes=raw.hashes,
        address_labels=labels if name=="R3L" else [int(labels[0]),int(labels[-1])],
        forced=0,duplicates=0,ordered_pairs=p,distinct=len(labels),physical_rows=N+r*B,
        rows=N+len(labels),gap=raw.gap,tilt=raw.tilt,torch=t.__version__,numpy=np.__version__,
        scipy=scipy.__version__,device=t.cuda.get_device_name(),opts=vars(args),pid=os.getpid())
    u,w,root=polar(raw,r,c,tie,inc,log)
    edges=pooled_tree(u,w,tie,root,log)
    np.save(log.path/"tree_edges.npy",edges)
    snapshots(raw,tie,edges,u,w,log,"initial_polar")
    tied=name in ("R1","R3L")
    eng=Engine(raw,tie,edges,c,native,log)
    eng.centered=args.centered
    if tied or args.private_race:
        pilots=[]
        for typ,(a,b) in [("polar",(u,w)),("random17",random_seed(r,c,len(u),root,tie))]:
            eng.accepted=eng.calls=0
            eng.next_dual=500
            eng.dual=raw.d.copy()
            a,b,k=eng.solve(a,b,2000,typ,check=True)
            merit,_=eng.full(eng.x)
            snapshots(raw,tie,edges,a,b,log,"seed_"+typ,steps=k,merit=merit)
            if k!=2000:
                raise RuntimeError("seed competition did not receive exactly 2000 accepted iterations")
            pilots.append((merit,typ,a,b))
        merit,label,u,w=min(pilots,key=lambda x:x[0])
        log("promotion",seed=label,merit=merit)
        eng.dual=raw.d.copy()
    # Full-strength noise regularization first. Release to the prescribed
    # lower gamma when the continuous capacity remains tight.
    initial=2000 if tied or args.private_race else 0
    left=args.continuous-initial
    first=min(left,max(500,min(11000,int(.55*args.continuous))-initial))
    u,w,steps=eng.solve(u,w,first,"continuous",check=not tied)
    mid=snapshots(raw,tie,edges,u,w,log,"flatness",steps=steps,gamma=GAMMA)
    weak=mid["e_c_mHa"]>13.5
    gamma=2.4096e-6 if weak else GAMMA
    u,w,k=eng.solve(u,w,left-first,"continuous-restart",gamma=gamma)
    ec=snapshots(raw,tie,edges,u,w,log,"continuous",steps=eng.accepted,gamma=gamma,
                 max_anchor_drift_mHa=eng.drift)
    log("continuous_gate",e_c_mHa=ec["e_c_mHa"],e_out_mHa=ec["e_out_mHa"],
        allowed=not tied or ec["e_c_mHa"]<=14.5)
    if tied and ec["e_c_mHa"]>14.5:
        return dict(shape=[r,B,c],status="continuous_gate",continuous=ec)
    start=(u,w)
    a=lock(eng,start,40,args.screen,"SHL40")
    b=lock(eng,start,160,args.inner,"SHL160")
    better=lambda z:z[2]["e2_mHa"]
    strong=min((a,b),key=better)
    u2=decode(strong[0],edges)
    tail=lock(eng,(u2,strong[1]),60,args.tail,"soft_tail",keep=.02)
    best=min((strong,tail),key=better)
    best=pair_polish(eng,best)
    log("quantized",stage=True,continuous=ec["e_c_mHa"],
        shl40=better(a),shl160=better(b),soft_tail=better(tail),best=better(best),
        max_anchor_drift_mHa=eng.drift,accepted=eng.accepted,evaluations=eng.calls,
        backtracks=eng.backtracks,anchors=eng.anchors)
    result=finish(eng,best,log.path)
    result.update(shape=[r,B,c],continuous=ec)
    if result["branch_allowed"]:
        # Never enter this path until the zero-reservation file exists
        # and has passed a readback through the official math module.
        assert (log.path/"submission.npz").is_file()
        dc=waterfill(stiffness(u,w,tie,edges),.10)
        d=lock(eng,start,80,args.tail,"DC10",dc=dc)
        d=pair_polish(eng,d,dc=dc)
        folder=log.path.parent/(log.path.name+"_DC10")
        folder.mkdir(exist_ok=False)
        np.savez(folder/"reservations.npz",stride=dc[0].astype("u1"),residue=dc[1].astype("u1"),labels=labels)
        result["DC10"]=finish(eng,d,folder)
    return result

def run(args):
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(2)
    if mem()>0:
        raise RuntimeError("GPU is occupied at cold preflight")
    t.cuda.init()
    if "5050" not in t.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 5050")
    t.cuda.set_per_process_memory_fraction(3072*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    native=Native()
    if mem()>1200:
        raise RuntimeError("Insufficient headroom for the CUDA runtime")
    reports={}
    order=list(SHAPES) if args.run=="ladder" else [args.run]
    for name in order:
        if name=="R3" and "R2" in reports and reports["R2"]["official"]["error_2"]<.020 and reports["R2"]["passes_chemistry"]:
            continue
        if name=="R3L" and "R1" in reports:
            q=reports["R1"]
            if q.get("status")=="continuous_gate":
                if q["continuous"]["e_c_mHa"]>16.:
                    continue
            elif q["official"]["error_2"]>.0214:
                continue
        t.cuda.reset_peak_memory_stats()
        log=Log(HERE/"runs"/(name+args.suffix))
        log("start",stage=True,script_sha=digest(__file__),argv=sys.argv[1:])
        try:
            raw=Raw()
            raw.dual()
            opts=argparse.Namespace(**vars(args))
            if opts.inner is None:
                opts.inner={"R0":88,"R1":135,"R2":135,"R3":155,"R3L":135}[name]
            if opts.tail is None:
                opts.tail=100 if name=="R0" else 125
            record=single(raw,native,name,log,opts)
            del raw
            reports[name]=record
            log("done",stage=True,status=record["status"])
            record["wall_s"]=clock()-log.t0
            record["sampled_peak_MiB"]=log.peak
            record["allocator_peak_MiB"]=t.cuda.max_memory_reserved()/MIB
            savejson(log.path/"report.json",record)
        finally:
            gc.collect()
            t.cuda.synchronize()
            t.cuda.empty_cache()
            log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",choices=["ladder",*SHAPES],default="ladder")
    parser.add_argument("--suffix",default="")
    parser.add_argument("--centered",action="store_true",help="10b centered, clipped tax with its matching derivative")
    parser.add_argument("--private-race",action="store_true",help="Also compare the 2000-step cold starts on private layouts")
    parser.add_argument("--continuous",type=int,default=20000)
    parser.add_argument("--screen",type=int,default=36)
    parser.add_argument("--inner",type=int,help="Override the per-layout SHL160 relaxation budget")
    parser.add_argument("--tail",type=int,help="Override the per-layout soft relock relaxation budget")
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    if args.verify:
        raw=Raw()
        print(json.dumps(readback(raw,args.verify),default=js,indent=2))
        return
    if args.continuous<2500 or any(v is not None and v<1 for v in (args.screen,args.inner,args.tail)):
        parser.error("Use at least 2500 continuous iterations and a positive inner budget")
    if not all(c.isalnum() or c in "_-" for c in args.suffix):
        parser.error("Use a simple run suffix")
    run(args)

if __name__=="__main__":
    main()

