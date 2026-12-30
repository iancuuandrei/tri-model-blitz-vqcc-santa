# SPDX-License-Identifier: Apache-2.0
r"""Blind CPU audit. Run only as python -I -B ..\guard.py check.py.

No circuit binaries or chemistry tables. Exact Boolean witnesses for reachable
word boundaries, with dimension, liveness and phase identities checked separately.
"""
import ast
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import runpy
import sys
import time
from types import SimpleNamespace
import numpy as np

START = time.perf_counter()
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd() and HERE.name == "review_astra_b"
assert sys.flags.isolated and sys.flags.dont_write_bytecode
assert os.environ.get("CUDA_VISIBLE_DEVICES","") in ("-1","")
C = HERE.parents[1]
ROOT = C.parents[1]
V = ROOT / "data/official/verifiers/dfthcsos"
DISC = [C / ("DISCOVERY_ARCHIVE/D-CHEM-%04d.json" % i) for i in range(1,23)]
RESULT = C.parent / "chem_astra89_certify_v7apex_267m_allgreen/RESULTS.md"
RECOMB = C / "RECOMBINATION_REPORT.json"
FILES = [HERE.parent / "BRIEF.md", RECOMB, C / "COMPATIBILITY_GRAPH.json",
         C / "CONDITIONAL_FAILURES.json", C / "council_01/RESULTS.md", RESULT,
         V / "verify.py", V / "scoreinfra/circuits.py", V / "scoreinfra/costs_prepare.py"] + DISC
HASH = {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}
assert len(HASH)==31
def read(p):
    return p.read_text(encoding="utf-8-sig")
def data(p):
    return json.loads(read(p))
for i,p in enumerate(DISC,1):
    assert data(p)["discovery_id"] == f"D-CHEM-{i:04d}"
assert data(FILES[2])["nodes"]==22 and data(FILES[3])["entries"]
REPORT = data(RECOMB)["ranked_lego_stacks"]
HIST = read(RESULT)
assert hashlib.sha256((V/"verify.py").read_bytes()).hexdigest() in HIST
# Load only the named official cost file. Extract the actual, unchanged arithmetic
# functions from verify.py without importing the inaccessible surrounding modules.
PREP = runpy.run_path(str(FILES[8]))["SpinFreeData_V1"]
def layout_stub(cc):
    return SimpleNamespace(selection=range(11),batch_size=5,brot=7)
NS = dict(np=np,SpinFreeData_V1=PREP,register_layout=layout_stub)
vs, cs = map(read,FILES[6:8])
for src in (vs,cs):
    for nd in ast.parse(src).body:
        if isinstance(nd,ast.Assign) and isinstance(nd.targets[0],ast.Name) and nd.targets[0].id in (
                "QUBIT_CAP","KEEP_BITS","ERROR_1_THRESHOLD","ERROR_2_THRESHOLD",
                "LAMBDA_FLOOR","E_GAP_FLOOR","SHOTS_PER_ADDRESS"):
            NS[nd.targets[0].id]=ast.literal_eval(nd.value)
        if isinstance(nd,ast.FunctionDef) and nd.name in (
                "angles_costs","heuristic_costs","resource_costs","score_from_metrics",
                "passes_accuracy","_floor_rejection_reasons"):
            exec(compile("from __future__ import annotations\n"+ast.get_source_segment(src,nd),
                         "<official arithmetic>","exec"),NS)
assert (NS["SHOTS_PER_ADDRESS"],NS["QUBIT_CAP"],NS["KEEP_BITS"]) == (64,128,10)
assert all(s in cs for s in ['circuit.to_file(buf, format="kmb")','circuit.num_qubits',
    "sim.operation_statistics().num_toffoli_like / (num_vectors * repeats)",
    "return table[0]","sim.clear_for_shot()","km.Circuit.from_file"])
assert "digest = submission_sha256(" in vs
def resources(shape,cc,q):
    inputs=SimpleNamespace(w=SimpleNamespace(shape=shape),num_orbitals=76)
    return NS["resource_costs"](inputs,[SimpleNamespace(num_qubits=q)],7,2*cc)
def score(shape,lam,cc,q=128):
    # The finite metrics below are sentinels to exercise the scoring formula only.
    res=resources(shape,cc,q)
    met=dict(error_1=0.02,error_2=0.02,gap_in_domain=True,Lambda=283,E_gap=3.92,lambda_eff=lam)
    v=NS["score_from_metrics"](met,res)
    if q>128:
        assert math.isinf(v)
        return "inf"
    assert v==lam*(res["heuristic_toffoli"]+2*cc)*res["qubits"]
    return round(v,5)
assert abs(score((11,127,37),46.9295152761559,3817)-267477822.73494348)<1e-5
assert score((11,127,37),46.86,2240,129)=="inf"

def bits(x):
    while x:
        b=x & -x
        yield b.bit_length()-1
        x ^= b
def xor(items):
    y=0
    for v in items:
        y^=v
    return y
def or_all(items):
    y=0
    for v in items:
        y|=v
    return y
class Basis:
    """Echelon arithmetic. Coordinates always refer to the unmodified input rows."""
    def __init__(self,rows=()):
        self.e={}
        self.raw=[]
        for x in rows:
            self.add(x)
    def __len__(self):
        return len(self.raw)
    def reduce(self,x):
        z=0
        while x and (p:=x.bit_length()) in self.e:
            y,t=self.e[p]
            x^=y
            z^=t
        return x,z
    def add(self,x):
        a,b=self.reduce(x)
        if a:
            self.e[a.bit_length()]=(a,b^(1<<len(self)))
            self.raw.append(x)
            return True
        return False
    def contains(self,x):
        return self.reduce(x)[0]==0
    def coords(self,x):
        a,b=self.reduce(x)
        assert not a
        return b

RAW=(1,2,4,8)
ALL=tuple(range(1,16))
PROD=tuple(m for m in ALL if m not in RAW)
SIGN=(17,18,19,20,21)
# All masks name ANF monomials in z=(address mod 16) xor 12.
# Each record gives the modes of a pair/single, then the live nonlinear modes.
FULL=[((1,),()),((2,4),()),((8,12),(12,)),((5,13),(5,13)),
      ((9,11),(9,11)),((6,14),(6,14)),((3,10),(3,10)),((7,15),(3,7,15))]
SMALL=[((1,2),(3,)),((4,8),(3,12)),((3,12),(3,12,15))]
# MSB and LSB have disjoint support in this counterexample.
DIS=[((1,4),()),((2,8),()),((3,7),(3,7)),((5,13),(5,13)),
     ((9,11),(9,11)),((6,14),(6,14)),((10,),(10,))]
PARENTS={3:(1,2),5:(1,4),6:(2,4),9:(1,8),10:(2,8),12:(4,8),
         7:(3,4),11:(9,2),13:(5,8),14:(6,8),15:(7,8)}
def modes(kind,m,j):
    if kind=="tilt" and m==3 and j<15 and j%2:
        return (1<<3)|(1<<15)
    return 1<<m
def groups(kind,m):
    spec=FULL if kind in ("head","lead","full") else DIS if kind=="disjoint" else SMALL
    out=[]
    for i,(pair,live) in enumerate(spec):
        js=range(m)
        if kind=="disjoint":
            js=range(15) if i in (0,2,4,6) else range(15,m)
        writes=[(j,tuple(modes(kind,n,j) for n in pair)) for j in js]
        if kind=="independent" and i==2:
            writes.extend((j,(1<<15,)) for j in range(15))
        out.append((writes,live))
    return out

def bank_fit(features,h,rng,case):
    """Fit one bank in low ANF. At h=4 only z>=4 may change.
    S is a simultaneous complement modulo the forced parity corrections.
    Returns the integrated part and the factored patch, exact for this emitter.
    """
    masks=[v for v in ALL if h!=4 or v>=4]
    domain=[1<<v for v in masks]
    allowed=sum(domain)
    fs=[tuple(x for x in f if not (x & ~allowed)) for f in features]
    classes=set(f for f in fs if f)
    assert 1<=len(classes)<=2
    # Fresh arbitrary one-body perturbations independent of the two-body coefficients.
    target=[rng.getrandbits(16)&allowed for _ in range(30)]
    if case in ("min","max"):
        forced=[j for j,f in enumerate(fs) if not f]
        assert len(forced)==8
        order=([5,6,7,9,10,11,13,14] if case=="min" else [1,2,3,4,8,12,5,6] if h<4 else [4,8,12,5,6,7,9,10])
        for j,k in zip(forced,order):
            target[j]=1<<k
        for j,v in enumerate(domain):
            target[j]=v
    if case=="same":
        target=[xor(v for v in f if rng.getrandbits(1)) for f in fs]
    S=Basis(v for v,f in zip(target,fs) if not f)
    r=len(S)
    n=len(masks)
    bound=max(n+r-len(Basis(S.raw+list(f))) for f in classes)
    if case=="same":
        bound=0
    else:
        # A union of two proper subspaces cannot fill a vector space.
        while True:
            spans=[Basis(S.raw+list(f)) for f in classes]
            spans=[s for s in spans if len(s)<n]
            if not spans:
                break
            v=next(x for x in domain if not spans[0].contains(x))
            if len(spans)>1 and spans[1].contains(v):
                w=next(x for x in domain if not spans[1].contains(x))
                v=w if not spans[0].contains(w) else v^w
            assert all(not b.contains(v) for b in spans)
            assert S.add(v)
    assert len(S)==bound
    # Include the patch first. Retain the indices of independent free directions.
    delta=[]
    vec=[0]*len(S)
    for j,(f,t) in enumerate(zip(fs,target)):
        b=Basis(S.raw)
        free=[v for v in f if b.add(v)]
        idx=b.coords(t)
        for k in bits(idx & ((1<<len(S))-1)):
            vec[k]|=1<<j
        delta.append([free[k] for k in bits(idx>>len(S))])
        assert t==xor(delta[j])^xor(v for k,v in enumerate(S.raw) if vec[k]>>j&1)
    patch=[(h,s,v) for s,v in zip(S.raw,vec) if v]
    if case in ("min","max"):
        assert len(Basis(target))==n and len(patch)==bound
    return target,delta,patch,dict(h=h,forced_rank=r,dimension=bound,writes=len(patch),
                                   low_columns=n,actual_rank=len(Basis(target)))


class Shape:
    def __init__(self,a):
        self.A=a
        H=self.H=(a+15)//16
        self.ones=(1<<a)-1
        self.whole=(1<<H)-1
        self.prim=[m for m in range(1,H) if not ((m>>4) and (m&15))]
        assert len(self.prim)==20 and (a-1).bit_length()==11
        self.high=[sum(1<<h for h in range(H) if h&m==m) for m in range(H)]
        self.low=[sum(1<<a0 for a0 in range(a) if (a0^12)&m==m) for m in range(16)]
        self.by_h=[(65535<<(h*16))&self.ones for h in range(H)]
        self.z=[sum(1<<a0 for a0 in range(a) if (a0^12)&15==l) for l in range(16)]
        self.mixed_mask=self.whole ^ (1+sum(1<<i for i in self.prim))
        self.anf_masks=[(1<<i,self.high[1<<i]) for i in range(7)]
        for m in range(H):
            assert self.anf(self.high[m])==1<<m
        # Core monomials use parents still available on reverse HMR.
        for m in self.prim:
            if m.bit_count()>1:
                b=m&-m
                assert (m^b) in self.prim and self.high[m]==self.high[m^b]&self.high[b]
    def anf(self,x):
        for sh,mask in self.anf_masks:
            x^=(x<<sh)&mask
        return x
    def expand(self,g):
        return xor(self.by_h[h] for h in bits(g))
    def eval_low(self,f):
        return xor(self.low[i] for i in bits(f))

class Cache:
    """Construct an explicit subspace schedule. A cross row is an XOR of
    X_i Y_j monomials; one HMR plus the CZs for its occupied entries erases it.
    No extra qubit is needed. Low scratch is accounted from its live set.
    """
    def __init__(self,s,head):
        self.s=s
        self.mask=s.mixed_mask if head else s.mixed_mask ^ sum(1<<i for i in SIGN)
        self.units=[1<<i for i in bits(self.mask)]
        self.b=Basis()
        self.num_hmr=self.phase_cz=self.reloads=self.peak=self.low_new=0
        self.steps=[]
        self.low=set()
        self.parents={}
        self.high_new=13 # non-linear factors internal to either half
        self.low_seen=set()
        self.evidence=hashlib.sha256()
    def erase_high(self,v):
        # Independent check over every high address, before each mixed HMR.
        h=self.s.high
        assert v and not v & ~self.mask
        word=xor(h[m] for m in bits(v))
        cz=xor(h[m&15]&h[m>>4<<4] for m in bits(v))
        assert word==cz and word!=0
        self.phase_cz+=v.bit_count()
        self.num_hmr+=1
        self.evidence.update(v.to_bytes(12,"little"))
    def drop_low(self,want):
        for m in sorted(self.low-want,key=int.bit_count,reverse=True):
            i,j=self.parents[m]
            assert {i,j}<=self.low.union(RAW)
            assert self.s.low[m]==self.s.low[i]&self.s.low[j]
            self.num_hmr+=1
            self.phase_cz+=1
            self.low.remove(m)
    def step(self,need,live,last_patch=False):
        want=set(live)
        self.drop_low(want)
        quota=min(len(self.units),82-13-len(want))
        required=[self.s.anf(g)&self.mask for g in need]
        if not self.steps:
            # Synthesize any initial full-row-rank projection directly by
            # conjugating each product by a linear fanout on its target mask.
            new=Basis(required)
            for x in self.units:
                if len(new)>=quota:
                    break
                new.add(x)
            assert or_all(new.raw)==self.mask
            self.high_new+=len(self.units)
            self.initial_folds=len(self.units)-len(new)
            add=len(self.units)
        else:
            old=Basis(self.b.raw)
            extra=[] if last_patch else [x for x in self.units if old.add(x)]
            assert len(old)==len(self.units) or last_patch
            keep=Basis()
            for v in required:
                idx=old.coords(v)
                keep.add(xor(self.b.raw[i] for i in bits(idx) if i<len(self.b)))
            if not last_patch:
                for x in self.b.raw:
                    if len(keep)+len(extra)>=quota:
                        break
                    keep.add(x)
            # Rotate with CNOT only. HMR the unwanted linear combinations.
            tmp=Basis(keep.raw)
            for x in self.b.raw:
                if tmp.add(x):
                    self.erase_high(x)
            assert len(tmp)==len(self.b)
            new=Basis(keep.raw+extra)
            add=len(extra)
            self.high_new+=add
            self.reloads+=add
        assert len(new)<=quota and all(new.contains(x) for x in required)
        self.b=new
        for m in sorted(want-self.low,key=int.bit_count):
            ij=(3,12) if m==15 and 7 not in want else PARENTS[m]
            assert set(ij)<=self.low.union(RAW)
            assert ij[0]|ij[1]==m
            self.parents[m]=ij
            self.low.add(m)
            self.low_new+=1
            self.low_seen.add(m)
        q=11+35+13+len(self.b)+len(self.low)
        assert q<=128
        self.peak=max(self.peak,q)
        self.steps.append(dict(core=13,live_cross=len(self.b),live_low=len(self.low),
                               new_cross=add,Q=q,rank_demand=len(Basis(required))))
    def finish(self):
        self.drop_low(set())
        for v in self.b.raw:
            self.erase_high(v)
        self.phase_cz+=13
        self.num_hmr+=13
        assert self.num_hmr==self.high_new-self.initial_folds+self.low_new

def physical(x):
    # 15 MSB payloads, seven low coordinates, eight cross-lane parity
    # coordinates and five b6 XOR b5 sign controls. Only CNOTs and wire names.
    z=x[15:30]
    for i in range(7,15):
        z[i]^=z[(i+3)%7]
    q=[]
    for i in range(5):
        q+=z[3*i:3*i+3]+x[3*i:3*i+3]+[x[30+i]^x[3*i+2]]
    return q
def unphysical(q):
    z=[q[j*7+i] for j in range(5) for i in range(3)]
    for i in range(7,15):
        z[i]^=z[(i+3)%7]
    return ([q[j*7+i] for j in range(5) for i in (3,4,5)]+z+
            [q[7*i+6]^q[7*i+5] for i in range(5)])

def witness(s,kind,seed,case="off",before=None):
    rng=random.Random(seed)
    m=30 if kind in ("head","lead") else 22
    gs=groups(kind,m)
    fs=[[] for _ in range(30)]
    for rows,_ in gs:
        for j,ff in rows:
            fs[j].extend(ff)
    assert all(len(Basis(f))==len(f) for f in fs)
    u=[{f:rng.getrandbits(s.H) for f in row} for row in fs]
    const=[rng.getrandbits(s.H) if j<m else 0 for j in range(30)]
    # Direct table before refactoring. An independent truth evaluation below
    # expands each low polynomial at all 16 addresses instead of pairing writes.
    desired=[dict(col) for col in u]
    banks=[]
    patches=[]
    if case!="off":
        for h in range(5):
            target,delta,patch,info=bank_fit(fs,h,rng,case)
            banks.append(info)
            patches+=patch
            for j in range(30):
                if h<4 and rng.getrandbits(1):
                    const[j]^=1<<h
                for f in delta[j]:
                    u[j][f]^=1<<h
                if target[j]:
                    desired[j][target[j]]=desired[j].get(target[j],0)^(1<<h)
    sign=[s.high[i] for i in SIGN]
    const+=sign if kind=="head" else [0]*5
    expected=[s.expand(v) for v in const]
    for j,row in enumerate(desired):
        coeff=[0]*16
        for f,g in row.items():
            for z in bits(f):
                coeff[z]^=g
        # Zeta transform ANF into 16 lists of high truth values.
        for bit in RAW:
            for z in range(16):
                if z&bit:
                    coeff[z]^=coeff[z^bit]
        expected[j]^=xor(s.expand(hi)&s.z[z] for z,hi in enumerate(coeff))
    cache=Cache(s,kind=="head")
    hc=list(const)
    lc=[0]*35
    for writes,_ in gs:
        for j,ff in writes:
            if len(ff)==2:
                f,g=ff
                hc[j]^=u[j][f]&u[j][g]
                lc[j]^=xor(1<<(a|b) for a in bits(f) for b in bits(g))
    emitted=[s.expand(v) for v in hc]
    count=0
    for i,(writes,live) in enumerate(gs):
        need=list(hc) if i==0 else []
        need.extend(u[j][f] for j,ff in writes for f in ff)
        if patches and i+1==len(gs):
            need.extend(1<<h for h in range(5))
        cache.step(need,live)
        for j,ff in writes:
            assert all(set(bits(f))<=set(live).union(RAW) for f in ff)
            if len(ff)==1:
                (f,)=ff
                x,y=s.expand(u[j][f]),s.eval_low(f)
            else:
                f,g=ff
                x=s.expand(u[j][f])^s.eval_low(g)
                y=s.expand(u[j][g])^s.eval_low(f)
            assert len(Basis([s.ones,x,y]))==3
            emitted[j]^=x&y
            count+=1
    base_low=cache.low_new
    for j,poly in enumerate(lc):
        assert set(bits(poly))<=set(RAW).union(cache.low_seen)
        emitted[j]^=s.eval_low(poly)
    if patches:
        cache.step([1<<h for h in range(5)],PROD,last_patch=True)
        for h,poly,dst in patches:
            prod=s.by_h[h]&s.eval_low(poly)
            assert prod and not prod>>76 and dst>>30==0
            for j in bits(dst):
                emitted[j]^=prod
    cache.finish()
    assert emitted==expected
    if before is None:
        before=[0]*35 if kind=="head" else [rng.getrandbits(s.A) for _ in range(30)]+list(map(s.expand,sign))
    after=[x^y for x,y in zip(before,expected)]
    for src,dst in ((before,after),(after,before)):
        pub=unphysical(physical(src))
        assert pub==src
        if kind!="head":
            assert pub[30:]==list(map(s.expand,sign))
        got=[p^d for p,d in zip(pub,emitted)]
        assert physical(got)==physical(dst)
    packed=b"".join(w.to_bytes((s.A+7)//8,"little") for w in physical(after))
    ans=dict(kind=kind,case=case,seed=seed,main_writes=count,hi_ccx=cache.high_new,
             reloads=cache.reloads,initial_folds=cache.initial_folds,base_low_ccx=base_low,patch_extra_low=cache.low_new-base_low,
             patch_writes=len(patches),patch_ccx=len(patches)+cache.low_new-base_low,
             ccx=cache.high_new+cache.low_new+count+len(patches),Q_angle=cache.peak,
             hmr=cache.num_hmr,cz_if_terms=cache.phase_cz,extra_phase_qubits=0,ccz_if=0,
             phase_mixtures_sha256=cache.evidence.hexdigest(),banks=banks,live=cache.steps,
             boundary_sha256=hashlib.sha256(packed).hexdigest(),
             rank_msb=len(Basis(sum(fs[:15],[]))),rank_lsb=len(Basis(sum(fs[15:],[]))),
             rank_union=len(Basis(sum(fs,[]))),directed_rows=2*s.A)
    return ans,after


def native_status():
    # Optional text-only in-memory API probe. No binary calls, including digest.
    try:
        import kickmix as km
    except ImportError as e:
        return {"available":False,"error":str(e),"KMB":"NOT_TESTED"}
    out={"available":True,"KMB":"NOT_TESTED"}
    for name,s in (("if","CCZ q0 q1 q2 if b0"),
                   ("push","PUSH_CONDITION if b0\nCCZ q0 q1 q2\nPOP_CONDITION")):
        try:
            t=km.Circuit(s)
            out[name]=dict(q=t.num_qubits,printed=str(t),max_magic=t.operation_statistics().num_toffoli_like)
        except Exception as e:
            out[name]=str(e)
    return out

def phase_probe():
    # Algebraic sanity check only. t=ab, w=tc. HMR w first; after dropping t,
    # phase b_w abc is corrected by CCZ_IF and phase b_t ab by CZ_IF.
    mismatches=bad=hits=push_hits=0
    for i in range(64):
        a,b,c,d,mt,mw=[(i>>k)&1 for k in range(6)]
        t=a&b
        w=t&c
        phase=(mw&w)^(mt&t)
        fix=(mw&a&b&c)^(mt&a&b)
        mismatches+=phase^fix
        bad+=phase^(mt&a&b)
        hits+=mw
        push_hits+=mw&mt
    assert (mismatches,bad,hits,push_hits)==(0,4,32,16)
    # A conditional degree-four repair may recycle one of the erased product
    # wires. The outer condition must also guard the nested HMR/CZ correction.
    bad4=bad4_leak=cost4=0
    for i in range(256):
        a,b,c,d,mt,mw,mz,m2=[(i>>k)&1 for k in range(8)]
        t=a&b
        w=t&c
        phase=(mt&t)^(mw&w)^(mz&w&d)
        phase^=(mt&a&b)^(mw&a&b&c)
        recycled=0
        if mz:
            recycled^=a&b
            phase^=recycled&c&d
            phase^=recycled&m2
            recycled=0
            phase^=m2&a&b
            cost4+=2
        assert recycled==0
        bad4+=phase
        bad4_leak+=phase^((1^mz)&m2&a&b)
    assert (bad4,bad4_leak,cost4)==(0,16,256)
    return dict(branches=64,errors=mismatches,missing_ccz_faults=bad,conditional_count=hits,
                push_degree4=dict(branches=256,errors=bad4,unguarded_CZ_faults=bad4_leak,
                                  expected_extra_magic=cost4/256,recycled_qubits=1,
                                  additional_peak_qubits=0),
                two_independent_conditions=push_hits,phase_qubits_after_erasure=0,
                data_scratch_before_erasure=2,CCZ_expected_per_pass=0.5,
                source="symbolic Boolean identities only; not Kickmix")

def hardware(shape,shots,hmr):
    R,B,C=shape
    rb=R*B
    rc=R*C
    p=2926
    m=76**2
    # Deliberately separate bytes at different stages. No measured peak implied.
    D8=8
    MiB=2**20
    area=3*76**4*D8
    delta=(rc-407)*m*D8
    n4=area/3
    rss=max(int(s.replace(",","")) for s in re.findall(r"(955,\d{3}) \|",HIST))
    assert rss==955808
    remaining=960*MiB-rss*1024
    # Proposed packed buffer ledger. 2 square matrices, V and dV,
    # Y,dY, a 512-row GEMM tile, model/grad + 2 optimizer states.
    packed={"target_and_error":2*p*p*D8,"V_and_dV":2*rb*p*D8,
            "Y_and_dY":2*rc*p*D8,"gemm_tile":512*p*D8,
            "parameters_grad_two_moments":4*(rb*75+rb*C+rc+76*75)*D8}
    # These are examples of explicit simultaneous allocations, not guaranteed library overheads.
    dense_broadcast=rc*B*m*D8
    guess=2.55*2**30
    cap=3.5*2**30
    vram={"packed_named_bytes":packed,"packed_subtotal_MiB":sum(packed.values())/MiB,
          "cap_MiB":cap/MiB,"D16_design_MiB":guess/MiB,
          "headroom_from_design_MiB":(cap-guess)/MiB,
          "one_RBCNN_f64_MiB":dense_broadcast/MiB,
          "one_RCPP_f64_GiB":rc*p*p*D8/2**30,
          "one_explicit_RB_N_75_f64_MiB":rb*76*75*D8/MiB,
          "four_N4_f64_MiB":4*n4/MiB,
          "one_A_32768_f64_MiB":(rb+76)*32768*D8/MiB,
          "one_A_32768_by_5_f64_MiB":(rb+76)*32768*5*D8/MiB,
          "dominant_YtY_dY_pair_flops_per_full_evaluation":4*p*p*rc,
          "measured_GPU_time_s":None,"measured_VRAM_MiB":None}
    assert (guess+dense_broadcast)>cap and guess+4*n4>cap
    assert sum(packed.values())<guess
    wsl=dict(reference_KiB=rss,reference_MiB=rss/1024,headroom_MiB=remaining/MiB,
          historical_ulimit_v_KiB=3145728,packed_shot_blocks_256=(shots+255)//256,
          retained_batch_views_MiB=shots*5*8*15/MiB,
          workspace_read_bool_MiB=shots*82/MiB,
          three_N4_f64_MiB=area/MiB,one_RCNN_f64_MiB=rc*m*D8/MiB,
          delta_one_RCNN_f64_MiB=delta/MiB,
          one_extra_copy_sensitivity_MiB=(rss*1024+delta)/MiB,
          two_extra_copies_sensitivity_MiB=(rss*1024+2*delta)/MiB,
          HMRs_per_family=hmr,
          if_one_bitplane_per_distinct_HMR_MiB=hmr*((shots+255)//256)*32/MiB,
          if_1_classical_scratch_bit_MiB=((shots+255)//256)*32/MiB,
          actual_peak_MiB=None)
    return {"WSL":wsl,"GPU":vram}

def run_family(shape,name):
    R,B,C=shape
    s=Shape(76+R*B)
    tip=None
    ledger=[]
    isfull=(name=="STACK-1A")
    for k in range(15):
        kind="head" if k==0 else "lead" if isfull and k<=2 else "full" if isfull else "tilt"
        m,tip=witness(s,kind,20261227+k,"random" if kind in ("full","tilt") else "off",tip)
        m["k"]=k
        ledger.append(m)
    # Reverse by replay of the exact boundary vectors. No carried classical state.
    for d in reversed(ledger):
        row,tip=witness(s,d["kind"],d["seed"],d["case"],tip)
        assert row["ccx"]==d["ccx"]
    assert not any(tip)
    return ledger

def make_record(item):
    p=item["projection"]
    name=item["name"].split()[0]
    shape=tuple(map(int,p["shape"].split("/")))
    lam=p["lambda_eff"]
    r=resources(shape,p["CCX_pass"],128)
    assert (r["qubits"],r["heuristic_toffoli"])==(p["Q"],p["T_nl"])
    A=p["A"]
    assert A==76+shape[0]*shape[1]
    s=Shape(A)
    shots=64*A
    H=s.H
    ledger=run_family(shape,name)
    first,followers=ledger[0],ledger[3:] if name=="STACK-1A" else ledger[1:]
    he=first["ccx"]
    assert he=={93:366,92:358,87:330}[H]
    total=sum(x["ccx"] for x in ledger)
    patch=sum(x["patch_ccx"] for x in ledger)
    q=max(x["Q_angle"] for x in ledger)
    hmr=sum(x["hmr"] for x in ledger)
    assert q==128
    def sc(cc):
        return dict(CCX_pass=cc,T_total=p["T_nl"]+2*cc,score=score(shape,lam,cc))
    def cap(target):
        c=math.ceil((target/(lam*r["qubits"])-p["T_nl"])/2)-1
        assert sc(c)["score"]<target<=sc(c+1)["score"]
        return c
    budgets={str(t):cap(t) for t in (200000000,220000000,243000000,260000000,267477822.73494348)}
    scenarios={"advertised":sc(p["CCX_pass"]),"witness":sc(total),
               "witness_same_budget_no_patch":sc(total-patch)}
    probes={}
    for kind in ("tilt","independent","disjoint","full","lead"):
        test,_=witness(s,kind,2026)
        probes[kind]=test
    for case in ("same","min","max","random"):
        probes["tilt_"+case]=witness(s,"tilt",2026,case)[0]
    assert [probes["tilt_"+t]["patch_ccx"] for t in ("same","min","max")]==[0,53,80]
    assert [probes[k]["ccx"] for k in ("tilt","independent","disjoint","full","lead")]==[
        H+56,H+71,H+77,H+174,H+238]
    assert [probes[k]["rank_union"] for k in ("tilt","independent","disjoint")]==[7,7,13]
    base=probes["tilt"]["ccx"]
    if name=="STACK-1A":
        rationale="KILL claimed 3520 for stated leader and follower prices. Reopen with cheaper emitted loaders or a constrained one-body fit."
        verdict="KILL"
        for f in (228,230,238,247,254,278):
            scenarios[f"if_284_271_271_12x{f}"]=sc(284+2*271+12*f)
            scenarios[f"if_281p5_271_271_12x{f}"]=sc(281.5+2*271+12*f)
        scenarios["if_284_271_271_12x238_plus_40_rank8"]=sc(284+2*271+12*(238+40))
        detail=dict(max_mean_follower_with_284_271_271=(3520-284-2*271)/12,
                    direct_patch_r8_if_low_reused=40,rank8_in_witness=[x["patch_writes"] for x in followers],
                    r10_if_low_reused=50,raw_reference_first3=826)
    else:
        verdict="REVISE"
        rationale={"STACK-2A":"No thrashing needed for the follower. Sub-200M needs restricted one-body corrections or cheaper designs.",
                   "STACK-2B":"KILL 2240 at 284+14x149. Revise the objective or reduce leader/follower costs; unrestricted banks break 220M in the witness.",
                   "STACK-2C":"Best projected margin with shared code; cap the exception cost, measure RC=784 memory before promotion."}[name]
        for n in (12,13,14):
            for desc,price in (("coupled",base),("independent",base+15),("disjoint",base+21),
                               ("coupled_min_patch",base+53),("coupled_max_patch",base+80)):
                scenarios[f"witness_head_{n}x_{desc}"]=sc(he+(14-n)*probes["lead"]["ccx"]+n*price)
                scenarios[f"if_284_271_{n}x_{desc}"]=sc(284+(14-n)*271+n*price)
        scenarios["if_281p5_14x_coupled"]=sc(281.5+14*base)
        scenarios["if_284_14x_coupled_and_8_more_free_controls"]=sc(284+14*(base-8))
        detail=dict(implied_k0_for_14_coupled=p["CCX_pass"]-14*base,
                    target_mean_follower_with_k0_284=(p["CCX_pass"]-284)/14,
                    patch_budget_to_advertised_at_witness_head=p["CCX_pass"]-he-14*base,
                    patch_budget_to_200M_at_witness_head=budgets["200000000"]-he-14*base,
                    patch_budget_to_200M_at_284=budgets["200000000"]-284-14*base)
    out=dict(name=name,verdict=verdict,rationale=rationale,shape=shape,A=A,H16=H,shots=shots,
        selection=11,words=35,clean_available=82,peak_angle=q,phase_extra=0,
        public_word_convention="5 sign parities held constant, 15 MSB, 7 LSB, 8 anchored LSB parities outside first 76",
        T_nl=r["heuristic_toffoli"],Q_total=r["qubits"],lambda_assumed=lam,
        witness_label="VERIFIED symbolic synthetic circuit arithmetic only",score_label="PROJECTED conditional on chemistry and lambda",
        corrected_CCX_pass=total,corrected_score=sc(total)["score"],patch_total_ccx=patch,
        actual_FCIDUMP_CCX_pass=None,actual_FCIDUMP_score=None,budget_strictly_below=budgets,
        no_patch_CCX_pass=total-patch,per_follower_patch_CCX=[x["patch_ccx"] for x in followers],
        peak_follower_Q=max(x["Q_angle"] for x in followers),peak_leader_Q= first["Q_angle"],
        head=he,followers=len(followers),loader_CCX=[v["ccx"] for v in ledger],
        loader_Q=[v["Q_angle"] for v in ledger],extra=detail,scenarios=scenarios)
    full=dict(official_resources_for_witness=resources(shape,total,q),loaders=ledger,probes=probes,
              hmr_total=hmr,hardware=hardware(shape,shots,hmr))
    return out,full

def rss_peak():
    from ctypes import wintypes as w
    class Counters(ctypes.Structure):
        _fields_=[("cb",w.DWORD),("faults",w.DWORD),("peak",ctypes.c_size_t),
                  ("working",ctypes.c_size_t),("more",ctypes.c_size_t*6)]
    mem=Counters()
    mem.cb=ctypes.sizeof(mem)
    proc=ctypes.windll.kernel32.GetCurrentProcess
    proc.restype=w.HANDLE
    fn=ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes=[w.HANDLE,ctypes.POINTER(Counters),w.DWORD]
    assert fn(proc(),ctypes.byref(mem),mem.cb)
    return int(mem.peak)
def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")

def main():
    report={"SPDX-License-Identifier":"Apache-2.0","review":"Council 2 blind B",
       "scope":"Exact synthetic upper constructions. No new chemistry, binary, official run, GPU timing or WSL certification.",
       "baseline":{"label":"CERTIFIED (imported from #89)","CCX_pass":3817,"score":267477822.73494348},
       "policy":"KILL rejects the specified arithmetic. REVISE permits engineering or constrained CPU tests, not an all-green claim.",
       "stacks":{}}
    receipt={"SPDX-License-Identifier":"Apache-2.0","inputs_sha256":HASH,
             "check_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "python":sys.version,"numpy":np.__version__,"native":native_status(),
             "phase":phase_probe(),"official_formula_check":"verifier arithmetic only, supplied register metadata, accuracy sentinels",
             "mixed_bank":{"h":4,"one_body":list(range(64,76)),"two_body":list(range(76,80))},
             "checks":{},"symbolic_exclusions":["KMB serialization","Kickmix replay","new FCIDUMP chemistry","GPU and WSL"]}
    for item in REPORT[1:5]:
        out,detail=make_record(item)
        receipt["checks"][out["name"]]=detail
        report["stacks"][out["name"]]=out
        print(out["name"],out["verdict"],out["corrected_CCX_pass"],out["patch_total_ccx"],
              out["corrected_score"],out["peak_angle"],out["loader_CCX"],flush=True)
    receipt["directed_rows_in_four_passes"]=sum(d["directed_rows"] for st in receipt["checks"].values() for d in st["loaders"])
    receipt["directed_rows_in_probes"]=sum(d["directed_rows"] for st in receipt["checks"].values() for d in st["probes"].values())
    receipt["status"]="VERIFIED synthetic ledger and algebra, PROJECTED scores"
    save("verdict.json",report)
    receipt["verdict_sha256"]=hashlib.sha256((HERE/"verdict.json").read_bytes()).hexdigest()
    json.dumps(receipt,indent=2,allow_nan=False)
    receipt["peak_RSS_bytes"]=rss_peak()
    receipt["elapsed_s_before_write"]=round(time.perf_counter()-START,5)
    assert receipt["peak_RSS_bytes"]<880000000
    save("receipt.json",receipt)
    print("ok",receipt["peak_RSS_bytes"],receipt["elapsed_s_before_write"],receipt["native"],flush=True)
if __name__=="__main__":
    main()
