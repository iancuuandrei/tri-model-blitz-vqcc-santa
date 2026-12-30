# SPDX-License-Identifier: Apache-2.0
"""Isolated reversible power-list update. No input-dependent selection or dynamic branch."""
import json, time, sys, hashlib
from collections import Counter
from functools import lru_cache
import numpy as np
import psutil
from boolean import mul, frob, twist, bits
from check import root, old, weighted, pack, exp, terms

@lru_cache(maxsize=None)
def maps(t):
    # For distinct inputs x and b. Add x^(2^t) b into an arbitrary target.
    # A parity pivot on each input and fanout from the destination pivot
    # are conjugated by CX. Counters charge the full physical sequence.
    factors=[]
    for f,d in terms:
        a,z,y=bits(twist(f,t,0)),bits(f),bits(d)
        factors.append((a,z,y))
    proof=[[] for _ in range(12)]
    for i in range(12):
        for j in range(12):
            truth=mul(frob(1<<i,t),1<<j)
            image=0
            for a,b,out in factors:
                if i in a and j in b:
                    for k in out:image^=1<<k
            assert truth==image
            for k in bits(truth):proof[k].append((i,j))
    return factors,proof,sum(2*(len(a)+len(b)+len(d)-3) for a,b,d in factors)

def check_physical():
    # Unfused CX/CCX schedule for every multiplier tensor and with a dirty destination.
    for t in range(7):
        rank,proof,ncx=maps(t)
        values=[int.from_bytes(hashlib.shake_256(bytes([t,j])).digest(512),"little") for j in range(36)]
        begin=values[:];count=0
        for a,b,d in rank:
            cx=[(j,a[0]) for j in a[1:]]+[(j+12,b[0]+12) for j in b[1:]]+[(24+d[0],24+j) for j in d[1:]]
            for i,j in cx:values[j]^=values[i]
            values[24+d[0]]^=values[a[0]]&values[12+b[0]]
            for i,j in reversed(cx):values[j]^=values[i]
            count+=2*len(cx)
        assert count==ncx and begin[:24]==values[:24]
        for k,r in enumerate(proof):
            v=values[24+k]^begin[24+k]
            for i,j in r:v^=begin[i]&begin[j+12]
            assert not v

def parity(w,a):
    e=0
    for i in a:e^=w[i]
    return e

class Update:
    def __init__(self):
        self.ops=Counter()
        self.st=Counter()
        self.depth=0;self.peak=840
        self.log=[]
    def add_product(self,x,t,b,out,kind):
        assert x is not b and b is not out and x is not out
        rank,_,cx=maps(t)
        for a,p,c in rank:
            v=parity(x,a)&parity(b,p)
            for k in c:out[k]^=v
        self.ops['CCX']+=len(rank)
        self.ops['CX']+=cx
        self.st[kind]+=1
    def drop(self,z,x,t,parent):
        # Independent coefficient expansion. One HMR bit, reused after each correction.
        # All sources remain live until the current word has been fully erased.
        assert z is not x and z is not parent and x is not parent
        for k,pairs in enumerate(maps(t)[1]):
            coeff=z[k]
            z[k]=0
            self.ops['HMR']+=1
            for i,j in pairs:coeff^=x[i]&parent[j]
            self.ops['CZ_IF']+=len(pairs)
            assert coeff==0,("unpaid",k,t)
        self.depth-=1
    def run(self,R,x,g,r):
        m=2*r-2
        if not m:return
        before=self.ops.copy()
        tall=[i for i in range(1,m) if i.bit_count()>4]
        def edge(i):
            step=i&-i
            self.add_product(x,step.bit_length()-1,R[i-step],R[i],"two_sweep")
        for i in reversed(tall):edge(i)
        def walk(mask,parent,lo):
            for t in range(lo,7):
                j=mask+(1<<t)
                if j>=m:break
                if j.bit_count()<4 and j+(1<<(t+1))<m:
                    self.depth+=1
                    self.peak=max(self.peak,840+12*self.depth)
                    assert self.depth<=3
                    z=[0]*12
                    self.add_product(x,t,parent,z,"internal")
                    for k in range(12):R[j][k]^=z[k]
                    self.ops["CX"]+=12
                    walk(j,z,t+1)
                    self.drop(z,x,t,parent)
                else:self.add_product(x,t,parent,R[j],"leaf")
        for k in range(12):R[0][k]^=g[k]
        self.ops["CX"]+=12
        walk(0,g,0)
        for i in tall:edge(i)
        assert self.depth==0
        delta=self.ops-before
        assert delta['CCX']==42*(m-1+len(tall))
        self.log.append(dict(r=r,m=m,exceptions=tall,ops=dict(delta)))

def fixture(quick=False,order=None):
    data=weighted(small=quick,full=True)
    # The same support and amplitudes as the preceding council. Explicitly pad with zeros.
    n=len(data)
    log=np.zeros(4096,dtype=np.int32);log[exp[1:]]=np.arange(4095)
    X,G=data[:,:35],data[:,35:]
    if order is not None:
        assert sorted(order)==list(range(35))
        X,G=X[:,order],G[:,order]
    assert ((X==0)==(G==0)).all()
    # Independent reference, direct power summation at every prefix boundary.
    M=np.zeros((n,70),dtype=np.uint16)
    top=np.zeros_like(M)
    for i in reversed(range(35)):
        b=2*(34-i)
        for off in range(0,n,2048):
            w=slice(off,off+2048)
            ix=1+(log[G[w,i],None]+log[X[w,i],None]*np.arange(70,dtype=np.int32))%4095
            ix[X[w,i]==0,:]=0
            M[w]^=exp[ix]
        top[:,b:b+2]=M[:,b:b+2]
    return n,pack(X),pack(G),pack(M),pack(top),hashlib.sha256(data.tobytes()).hexdigest()

def run(quick=False):
    start=time.monotonic()
    check_physical()
    n,X,G,S,truth,sha=fixture(quick)
    print("VERIFIED cohort",n,sha,psutil.Process().memory_info().peak_wset,flush=True)
    R=[w[:] for w in S]
    f=Update();b=Update()
    for i in range(35):
        j=2*(34-i)
        assert R[j:j+2]==truth[j:j+2]
        R[j:j+2]=[X[i][:],G[i][:]] # supplied by the test fixture, NOT priced here
        f.run(R,R[j],R[j+1],35-i)
    assert all(R[2*i:2*i+2]==[X[34-i],G[34-i]] for i in range(35))
    for i in reversed(range(35)):
        j=2*(34-i)
        b.run(R,R[j],R[j+1],35-i)
        assert R[j:j+2]==[X[i],G[i]]
        R[j:j+2]=[w[:] for w in truth[j:j+2]]
    assert R==S
    assert b.ops==f.ops and b.st==f.st and b.log==list(reversed(f.log))
    assert f.peak==b.peak==876
    assert f.ops["CCX"]==42*(1156+52)
    saved=2*(97104-f.ops["CCX"])
    obj={"VERIFIED":{"scope":"All prefix updates only. Neighboring exchanges supplied as fixtures, neither manufactured nor priced here.",
        "same_weighted_samples":n-40 if not quick else 0,"directed":40 if not quick else 0,
        "pair_sha256":sha,"disjoint_tensors_tested":7,"basis_pairs_per_tensor":144,"dirty_lanes_per_tensor":4096,
        "per_direction_ops":dict(f.ops),"per_direction_product_counts":dict(f.st),
        "roundtrip_T":2*f.ops["CCX"],"delta_T_against_previous_conditional_ledger":-saved,
        "peak_Q":f.peak,"peak_classical_bits_with_masks":49141,"restoration_errors":0,"HMR_unpaid":0,
        "weighted_HMR_coefficients":0 if quick else 2*f.ops["HMR"]*102400,
        "peak_RSS_bytes":psutil.Process().memory_info().peak_wset,"time_s":round(time.monotonic()-start,3)},
        "PROJECTED":{"net_vs_certified":None,"total_score":None,"build":False},"levels":f.log}
    if not quick:(root/"receipts"/"tree.json").write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(obj["VERIFIED"],indent=2))
if __name__=="__main__":run('--quick' in sys.argv)
