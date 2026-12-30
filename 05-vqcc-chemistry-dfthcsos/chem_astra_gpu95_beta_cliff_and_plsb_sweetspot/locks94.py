# Astra 95: support arbitrary triangular low-bit bases.
# SPDX-License-Identifier: Apache-2.0
"""Streaming GF(2) feasibility of partially locked, physically signed angle words."""
import itertools, numpy as np
from orientation import planted_shift
from lsb94 import build_cross_lsb_rref
from leaders import _span
STEP=np.pi/64
def chart(th,e,begin):
    """Continuous sign propagation. The scalar offsets are +/- half-turns."""
    n=len(th);s=np.zeros((n,76),np.int8)
    base=planted_shift(1473)[begin:begin+n].astype(float)
    v=th/STEP
    for j in reversed(range(75)):
        p,c=e[j];x=v[:,j]*(1-2*(s[:,p]^s[:,c]))
        flips=np.floor((x-base[:,j]+32.5)/64).astype(int)
        v[:,j]=x-flips*64
        s[:,p]^=(flips&1).astype('i1')
    return v*STEP,s[:,0]
def design(r,seed):
    # The first ten checks pivot on b0 and b1. b2 is the information set.
    # Maximize the weakest two-lane projection and preserve a rank-3 map per lane.
    _,_,C,_=build_cross_lsb_rref(10,seed)
    if r>10:
        rng=np.random.default_rng(seed+94)
        for i in range(10,r):
            j=6*(i-10)+2
            mask=(1<<j)|sum(int(rng.integers(2))<<(6*k+2) for k in range(i-9,5))
            C.append((j,mask))
    # Also used with r<10. Re-reduce each nested prefix only in the compiler.
    return C[:r]
def rref(checks):
    z=list(checks)
    for i in reversed(range(len(z))):
        j,m=z[i]
        for k in range(i):
            p,v=z[k]
            if v>>j&1:z[k]=(p,v^m)
    return z
def rank_profile(checks):
    piv=dict(rref(checks))
    f=[(1<<j if j not in piv else piv[j]^(1<<j)) for j in range(30) if j%6<3]
    return [[len(_span([v for i in group for v in f[i*3:i*3+3]])) for group in itertools.combinations(range(5),l)] for l in (1,2)]
def edgespec(count,r):
    if r=='mix':return [0]+[10]*4+[12]*4+[14]*6
    return [0]*(15-count)+[int(r)]*count
class Lock:
    """A reduced affine constraint system per high bank. A lock commits three RHS bits
    only if the remaining table has a completion. There is no relation among low rows
    other than the desired pure-high labels. The single-row bank uses the same rule.
    """
    def __init__(self,widths,plant,seed,checks=None):
        self.widths=widths;self.plant=plant;self.seed=seed
        self.checks=design(max(widths),seed) if checks is None else checks
        self.bank=[{} for _ in range(93)]
        self.g=planted_shift(1473).astype(int)
        # Bit zero is the constant. Construct coordinates H_0..H_14 where
        # the first r encode the nested check space. Invert this triangular map.
        def allforms():
            piv=dict(self.checks);rest=[6*l+b for b in range(3) for l in range(5) if 6*l+b not in piv]
            full=self.checks+[(j,1<<j) for j in rest]
            V=[[] for _ in range(15)];nextvar=0
            for i in range(15):
                for k in range(15):
                    left=k and widths[k]>i;right=k<14 and widths[k+1]>i
                    if plant and (left or right):
                        if not left:nextvar+=1;vals=[1<<nextvar]*16
                    elif left:
                        nextvar+=1;vals=[v^(1<<nextvar) for v in vals]
                    else:
                        vals=[1<<(nextvar+1+z) for z in range(16)];nextvar+=16
                    V[k].append(vals)
            # Convert to physical bits; choose large pivots on the per-cell variables.
            N={}
            for i in reversed(range(15)):
                j,m=full[i];z=1<<i
                for l in N:
                    if m>>l&1:z^=N[l]
                N[j]=z
            from functools import reduce
            from operator import xor
            return [[[reduce(xor,(V[k][i][a] for i in range(15) if (N[6*l+b]>>i)&1)) for b in range(3)] for k in range(15) for l in range(5)] for a in range(16)]
        self.forms=allforms()
        self.nonnearest=0;self.clips=0
        self.hist=[0]*4
    def add(self,a,j,x,exact=False):
        a=int(a);j=int(j);base=int(self.g[a,j])
        y=x-base
        if not (-64<=y<64):y=(y+64)%128-64
        best=max(-32,min(31,round(y)))
        if not -32<=round(y)<=31:self.clips+=1
        if self.widths[j//5]==0 and (j//5==14 or self.widths[j//5+1]==0):
            return base+best
        mat=self.bank[a>>4]
        rows=[];eqs=[]
        for i,col in enumerate(self.forms[a&15][j]):
            z=col;t=1<<i
            while z>1:
                b=z.bit_length()
                if b in mat:z^=mat[b];continue
                for h,v,m in rows:
                    if b==h:z^=v;t^=m;break
                else:
                    rows.append((b,z,t));break
            if z<=1:eqs.append((t,z))
        self.hist[len(rows)]+=1
        def ok(v):return all(((t&v).bit_count()&1)==z for t,z in eqs)
        if not ok(best):
            if exact:raise ValueError(('infeasible',a,j,x))
            self.nonnearest+=1
            best=min((t for t in range(max(-32,best-7),min(32,best+8)) if ok(t)),key=lambda t:abs(y-t))
        for b,z,t in rows:mat[b]=z^((t&best).bit_count()&1)
        return base+best
    def fill(self,q,start):
        for i,row in enumerate(q):
            for j,x in enumerate(row):
                assert self.add(start+i,j,int(x),True)%128==x
    def check(self,q,start=0):
        assert np.array_equal(((q>>6)^((q>>5)&1)),self.g[start:start+len(q)]>>6)
        a=np.arange(start,start+len(q))
        from columns93 import dbits
        for k,r in enumerate(self.widths):
            if not r:continue
            u,v=[dbits(q[:,i*5:i*5+5]) for i in (k-1,k)]
            H=np.array([[m>>j&1 for j in range(30)] for _,m in self.checks[:r]],'u1')
            syn=((u if self.plant else u^v)@H.T)&1
            assert not np.any((syn[1:]^syn[:-1])[a[1:]%16!=0])
            if self.plant:assert not np.any((u^v)@H.T&1)
def order(u,w,edges,depth):
    # Sort ready commuting edges by total compressed curvature.
    m=np.eye(76);sub=np.empty((75,76))
    for k in reversed(range(75)):
        a,b=edges[k];m[a]+=m[b];sub[k]=m[a]
    v=u.reshape(*w.shape[:2],76)
    z=w.transpose(0,2,1)@((v@v.transpose(0,2,1))**2)@w
    H=np.maximum(0,(w@z*w).sum(-1)).reshape(-1,1)*(u*u@sub.T)
    cost=(H/(1+(H/6.5e-9)**.385)).sum(0)
    parents=[]; latest={}
    for i,edge in enumerate(edges):
        parents.append({latest[p] for p in edge if p in latest})
        for p in edge:latest[p]=i
    perm=[]
    while len(perm)<75:
        done=set(perm);ready=[i for i in range(75) if i not in done and parents[i]<=done]
        perm.append(max(ready,key=lambda i:(cost[i],-i)))
    return np.array(perm)

