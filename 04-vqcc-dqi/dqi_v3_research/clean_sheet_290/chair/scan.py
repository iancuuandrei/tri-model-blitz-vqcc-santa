# SPDX-License-Identifier: Apache-2.0
"""Isolated DQI sign on an Elias-Fano support and raw 12-bit values.
Bit-parallel model, no circuit files, no verifier, no inversion of syndromes.
Every measured wire is checked as a Boolean function, before reuse.
"""
from pathlib import Path
import math, json, os, time, hashlib
from collections import Counter
assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")==""
assert all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))
import psutil, runpy, gc, sys
job=runpy.run_path(str(Path(__file__).with_name('limit.py')))['limit_this_process']()
ps=psutil.Process()
field=sys.argv[1:]==["--field"]
scaled=field or sys.argv[1:]==["--scaled"]
assert scaled or not sys.argv[1:]
ps.cpu_affinity(ps.cpu_affinity()[-1:] if scaled else ps.cpu_affinity()[:1])
import numpy as np
root=Path(__file__).resolve().parents[1]
scale=runpy.run_path(str(root/"chair"/"scale.py")) if scaled else None
SEED=290070631
N=12800
NBATCH=8
def weights():
    j=np.arange(36,dtype=np.float64)
    sub=np.sqrt(j[1:]*(4096-j[1:]))
    J=np.diag(j*(64/math.sqrt(2016*2080)))+np.diag(sub,1)+np.diag(sub,-1)
    lam,U=np.linalg.eigh(J)
    w=U[:,-1]
    assert np.linalg.norm(J@w-w*lam[-1])<1e-10
    return w*w/(w@w)
def pack(v):
    return int.from_bytes(np.packbits(v,bitorder="little"),"little")
def bits(v):
    return [pack((v>>b)&1) for b in range(12)]
def table_digest(table,n):
    digest=hashlib.sha256()
    for col in table:
        for v in col:
            digest.update(v.to_bytes(n//8,"little"))
    return digest.hexdigest()
def bank(rng,positions,labels):
    # Independent reference phase by direct gather on the uncompressed support.
    # Generate a single mask row at a time. Store just the packed mask bits.
    n=len(positions)
    order=np.argsort(positions.ravel(),kind="stable")
    off=np.searchsorted(positions.ravel()[order],np.arange(4097))
    exp=np.zeros(n,dtype=np.uint16)
    table=[[0]*4096 for _ in range(12)]
    for x in range(1,4096):
        w=rng.integers(0,4096,n,dtype=np.uint16)
        ix=order[off[x]:off[x+1]]
        lane=ix//35
        # A nonzero position appears at most once in each row.
        exp[lane]^=w[lane]&labels.ravel()[ix]
        for b in range(12):
            table[b][x]=pack((w>>b)&1)
    for shift in (8,4,2,1):exp^=exp>>shift
    return table,pack(exp&1)
def transform(bank,count,inverse=False):
    # BIT_INVERT_IF onto a strict superset. The same sweep in reverse restores M.
    for b in (reversed(range(12)) if inverse else range(12)):
        d=1<<b
        for col in bank:
            for j in range(4096):
                if j&d:col[j]^=col[j^d]
    count['BIT_INVERT_IF']+=12*12*2048
def zeta_pointer(r,count):
    d=1
    while d<len(r):
        for j in range(len(r)):
            if not j&d:
                r[j]^=r[j|d]
                count['CX']+=1
        d*=2

class Circuit:
    def __init__(self,n,inputs):
        self.one=(1<<n)-1
        self.live=set()
        self.pool=[]
        self.size=0
        self.wire={}
        self.count=Counter()
        self.products=Counter()
        self.phi=0
        self.init=tuple(self.allocate(x) for x in inputs)
        self.fixed=tuple(inputs)
    def allocate(self,x=0):
        if self.pool:
            a=self.pool.pop()
            assert self.wire[a]==0
        else:
            a=self.size
            self.size+=1
        assert a not in self.live
        self.live.add(a)
        self.wire[a]=x
        return a
    def release(self,a):
        assert self.wire[a]==0 and a>=len(self.init)
        self.live.remove(a)
        self.pool.append(a)
    def read(self,a):
        assert a in self.live
        return self.wire[a]
    def product(self,a,b,tag):
        assert a!=b
        p=self.allocate()
        self.wire[p]^=self.read(a)&self.read(b)
        self.count['CCX']+=1
        self.products[tag]+=1
        return p
    def hmr(self,a,correction):
        # The random m contributes m*(measured XOR correction) to the sign.
        # Equality is checked coefficient by coefficient for every possible m.
        assert self.read(a)==correction, "unpaid HMR"
        self.count['HMR']+=1
        self.wire[a]=0
        self.release(a)
    def undo(self,p,a,b):
        assert len({p,a,b})==3
        self.count['CZ_IF_HMR']+=1
        self.hmr(p,self.read(a)&self.read(b))
    def flip(self,a):
        self.wire[a]=self.read(a)^self.one
        self.count['X']+=1
    def neg_swap(self,c,a,b):
        assert len({c,a,b})==3
        self.flip(c)
        d=self.read(c)&(self.read(a)^self.read(b))
        self.wire[a]^=d
        self.wire[b]^=d
        self.count['CSWAP']+=1
        self.flip(c)
    def zeta(self,R):
        t=[self.read(a) for a in R]
        zeta_pointer(t,self.count)
        for a,v in zip(R,t):self.wire[a]=v
    def finish(self):
        assert self.live==set(self.init)
        assert tuple(self.read(a) for a in self.init)==self.fixed
        assert all(self.wire[a]==0 for a in self.pool)
        assert self.size==len(self.init)+len(self.pool)
        assert sum(self.products.values())==self.count['CCX']

def scan(positions,labels,bank,expect,d=7):
    n=len(positions)
    m=1<<d
    u=4096//m
    hbits=12-d
    markers=np.zeros((n,34+u),dtype=np.uint8)
    highs=positions>>d
    markers[np.arange(n)[:,None],highs+np.arange(35)]=1
    assert (markers.sum(axis=1)==35).all()
    inputs=[pack(v) for v in markers.T]
    for x,e in zip(positions.T,labels.T):
        inputs.extend(bits(x)[:d]+bits(e))
    c=Circuit(n,inputs)
    H=c.init[:34+u]
    R=[c.allocate() for _ in range(u)]
    c.flip(R[0])
    nonlinear=lambda a:[s for s in range(1,a) if s&(s-1)]
    nl,nh=nonlinear(m),nonlinear(u)
    for i in range(35):
        for j in range(u-1):c.neg_swap(H[i+j],R[j],R[j+1])
        for j in range(u):assert c.read(R[j])==pack(highs[:,i]==j)
        c.zeta(R)
        for s in reversed(nh):
            b=s&-s
            c.undo(R[s],R[s^b],R[b])
            R[s]=None
        c.flip(R[0])
        c.release(R[0])
        start=len(H)+(d+12)*i
        lo={1<<b:c.init[start+b] for b in range(d)}
        E=c.init[start+d:start+d+12]
        for s in nl:
            b=s&-s
            lo[s]=c.product(lo[s^b],lo[b],"low")
        L=[c.read(lo[s]) for s in range(1,m)]
        def visit(s,parent,first):
            # One live high monomial along this edge. When s=0 the term is linear in E.
            offset=s*m
            for b,a in enumerate(E):
                p=c.product(parent,a,"high_times_e") if s else a
                z=c.read(p)
                col=bank[b]
                acc=col[offset]
                for t,v in enumerate(L,1):
                    acc^=col[offset+t]&v
                # Distributivity implements one Z_IF and (m-1) CZ_IF, no accumulator wire.
                c.phi^=z&acc
                c.count["Z_IF_M"]+=1
                c.count["CZ_IF_M"]+=m-1
                if s:c.undo(p,parent,a)
            for bit in range(first,hbits):
                a=R[1<<bit]
                child=c.product(parent,a,"high_dfs") if s else a
                visit(s|(1<<bit),child,bit+1)
                if s:c.undo(child,parent,a)
        visit(0,None,0)
        del visit  # break the recursive closure before any later batch
        for s in reversed(nl):
            b=s&-s
            c.undo(lo[s],lo[s^b],lo[b])
        R[0]=c.allocate()
        c.flip(R[0])
        for s in nh:
            b=s&-s
            R[s]=c.product(R[s^b],R[b],"pointer_rebuild")
        c.zeta(R)
        for j in range(u):assert c.read(R[j])==pack(highs[:,i]==j)
    for j in range(u):
        a=c.read(H[34+j])
        payer=a
        c.count['Z_IF_HMR']+=1
        for p in range(j+1,u):
            payer^=a&c.read(R[p])
            c.count['CZ_IF_HMR']+=1
        c.hmr(R[j],payer)
    c.finish()
    assert c.phi==expect
    assert c.size==len(inputs)+max(u,(m-d-1)+2*hbits)
    charged=c.count["CSWAP"]+c.count['CCX']
    assert charged==35*((u-1)+len(nl)+2*len(nh)+12*(u-1))
    return dict(boundary_Q=len(inputs),peak_local_Q=c.size,T=charged,by_op=dict(c.count),CCX_breakdown=dict(c.products))
def sample(rng,k):
    n=len(k)
    x=np.stack([rng.choice(4095,size=35,replace=False)+1 for _ in range(n)]).astype(np.uint16)
    x[np.arange(35)>=np.asarray(k)[:,None]]=0
    x.sort(axis=1)
    e=rng.integers(1,4096,x.shape,dtype=np.uint16)
    e[x==0]=0
    return x,e
def run():
    t0=time.monotonic()
    p=weights()
    if field:virtual=np.argsort(scale["pows"])
    rng=np.random.default_rng(SEED)
    neg=0
    counts=np.zeros(36,dtype=np.int64)
    logs=[]
    for batch in range(NBATCH+1):
        assert ps.memory_info().rss < 205_000_000
        directed=batch==NBATCH
        if not directed:
            k=rng.choice(36,size=N,p=p)
            counts+=np.bincount(k,minlength=36)
        else:
            k=np.array(list(range(36))+[35]*4)
        x,e=sample(rng,k)
        if directed:
            x[-4:]=np.array([np.arange(1,36),np.arange(4061,4096),
                             np.arange(35)*117+1, np.arange(110,145)])
            e[-4:]=np.array([np.full(35,1),np.full(35,4095),
                             1<<(np.arange(35)%12),np.arange(1,36)])
        M,expect=bank(rng,x,e)
        if not directed:neg+=expect.bit_count()
        h=table_digest(M,len(k))
        aux=Counter()
        g=scale["boundary"](x,e,keep_s0=not field) if scaled else e
        if scaled:
            orig=g.copy()
            scale["masks"](M,aux)
            if not field:scale["toggle"](g,aux)
        if field:
            # Compile-time classical address permutation, dummy address 0 stays at 0.
            points=scale["pows"][x]
            ix=np.argsort(points,axis=1)
            key=np.take_along_axis(points,ix,axis=1)
            val=np.take_along_axis(g,ix,axis=1)
            for col in M:col[:]=[col[j] for j in virtual]
            # This input is g itself. The x sorting here only prepares the test fixture.
        transform(M,aux)
        r=scan(key,val,M,expect) if field else scan(x,g,M,expect)
        transform(M,aux,True)
        if field:
            for col in M:col[:]=[col[j] for j in scale["pows"]]
        if scaled:
            if not field:scale["toggle"](g,aux)
            assert np.array_equal(g,orig)
            scale["masks"](M,aux,True)
        assert h==table_digest(M,len(k))
        M.clear()
        del M

        gc.collect()
        for op,qty in aux.items():r["by_op"][op]=r["by_op"].get(op,0)+qty
        r["by_op"]["BIT_STORE0"]=13  # 12 for padding M_0 and one reset of the last HMR bit
        r["classical_bits_total"]=4096*12+1
        r["static_operations"]=sum(r["by_op"].values())
        if batch==0:ledger=r
        assert ledger==r
        logs.append({"n":len(k),"directed":directed,"mask_bank_sha256":h,
                     "support_and_values_sha256":hashlib.sha256(x.tobytes()+e.tobytes()).hexdigest()})
        print("VERIFIED batch",batch,len(k),"peak_RSS",ps.memory_info().peak_wset,flush=True)
        assert ps.memory_info().peak_wset<400000000
    result={"VERIFIED":{"scope":"local EF phase only. All markers, low bits, values and classical masks restored. No syndrome conversion.",
        "payload":"x_i in power basis and g_i=x_i*e_i sorted by numeric x" if field else ("g_i=e_i*x_i with S0 replacing g_last" if scaled else "raw e_i"),
        "seed":SEED,"law":"w_k^2, uniform support without replacement, nonzero values, independent masks for all 4095 entries",
        "expected_k":float(p@np.arange(36)),"observed_k":float(counts@np.arange(36)/counts.sum()),
        "random_n":int(counts.sum()),"random_k_counts":counts.tolist(),"additional_directed_n":len(k),
        "negative_target_signs_random":neg,"phase_errors":0,"input_or_reset_errors":0,"pointer_errors":0,
        "HMR_coefficient_errors":0,"HMR_coefficients_random_checked":int(counts.sum())*ledger["by_op"]["HMR"],
        "singularities":0,"ledger":ledger,"cohorts":logs,"seconds":round(time.monotonic()-t0,3),
        "peak_RSS_bytes":ps.memory_info().peak_wset},
        "PROJECTED":{"full_Q":None,"total_T":None,"score":None,"eligible":False,
                      "missing":"coherent reversible S <-> sorted positions and payload"}}
    (root/'receipts'/('scan_field.json' if field else ('scan_scaled.json' if scaled else 'scan.json'))).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(ledger,indent=2))
if __name__=="__main__":run()




