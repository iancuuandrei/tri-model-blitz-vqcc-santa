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


