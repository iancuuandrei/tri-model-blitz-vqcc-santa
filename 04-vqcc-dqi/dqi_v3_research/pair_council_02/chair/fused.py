# SPDX-License-Identifier: Apache-2.0
"""Independent replay of the Neon Galois update graphs, compatible with the staggered packer.
The compiler and the subfield factorizations are imported read-only. For each output
pattern we verify the explicit pivot conjugations before bit-parallel evaluation.
"""
from functools import lru_cache
import hashlib,json
from collections import Counter
from plan_fusion import neon,src,root,price_and_space
from boolean import Circuit,bits
from tree import Update,parity,maps
from check import terms
graphfile=root/"receipts"/"fusion_graphs.json"
catalog=json.loads(graphfile.read_text(encoding="utf-8"))
assert catalog["VERIFIED"]["compiler_sha256"]==hashlib.sha256(src.read_bytes()).hexdigest()
def decode(plan):
    data=[]
    for op,*args in plan:
        if op=='BURST':
            u,v,refs=args
            data.append((op,tuple(u),tuple(v),{int(b):list(map(tuple,lst)) for b,lst in refs.items()}))
        else:data.append((op,*(tuple(v) if isinstance(v,list) else v for v in args)))
    return data

@lru_cache(maxsize=None)
def graphs(policy):
    assert policy in ("neon","early","tuned","group16","dyadic")
    answer={}
    for r in range(2,36):
        options=catalog['options'][str(r)]
        cap=876-occupancy(r,policy)
        valid=[]
        for rec in options:
            tape=decode(rec['plan'])
            meta=price_and_space(tape,2*r-3)
            assert all(rec[k]==v for k,v in meta.items())
            if rec['scratch']<=cap:
                valid.append((rec,tape))
        pair=min(valid,key=lambda z:(z[0]['T'],z[0]['HMR'],z[0]['scratch'],z[0]['cap']))
        if policy=='neon':pair=valid[0]
        if policy=='tuned' and 'tuned' in catalog:
            rec=catalog["tuned"][str(r)]
            tape=decode(rec["plan"])
            meta=price_and_space(tape,2*r-3)
            assert all(rec[k]==v for k,v in meta.items()) and rec['scratch']<=cap
            if (rec["T"],rec["HMR"])<(pair[0]["T"],pair[0]["HMR"]):pair=rec,tape
        answer[r]=pair
    return answer
def occupancy(r,policy):
    i=35-r
    if policy=="dyadic":
        k=0 if i<20 else 20 if i<28 else 28 if i<32 else 32
        return 840 if not k else 855-3*k
    if policy=="group16":return 840 if i<5 else 855-3*min(i,32)
    return 840 if i<(32 if policy=="neon" else 8) else 871-4*min(i,32)

@lru_cache(maxsize=None)
def prepared(pattern):
    """The first 144 lanes contain all ordered pairs of basis vectors.
    An additional 4096 lanes have arbitrary controls and dirty destinations."""
    outputs=[b for b,n in pattern for _ in range(n)]
    mask=sum(1<<b for b,_ in pattern)
    plan=neon['BURST_PLAN'][mask]
    factors=[]
    for d,b0,submask in plan:
        for f,g,cs in neon['galois_tensor_table'](d,b0):
            dst=[]
            for pos,b in enumerate(outputs):
                if not submask>>b&1:continue
                assert (b-b0)%d==0 and b>=b0
                dst.extend(12*pos+k for k in bits(cs[(b-b0)//d]))
            if dst:factors.append((bits(f),bits(g),dst))
    assert len(factors)==neon['BURST_COST'][mask]
    basis=[sum(1<<(12*i+j) for j in range(12)) for i in range(12)]
    basis.extend(sum(1<<(12*i+j) for i in range(12)) for j in range(12))
    size=24+12*len(outputs)
    W=[(int.from_bytes(hashlib.shake_256(b'packet'+bytes([j])).digest(512),'little')<<144)|
        (basis[j] if j<24 else 0) for j in range(size)]
    before=W[:]
    cx=0
    for a,b,v in factors:
        assert len(set(v))==len(v)
        seq=[(j,a[0]) for j in a[1:]]+[(12+j,12+b[0]) for j in b[1:]]+[(24+v[0],24+j) for j in v[1:]]
        for x,y in seq:W[y]^=W[x]
        W[24+v[0]]^=W[a[0]]&W[12+b[0]]
        for x,y in reversed(seq):W[y]^=W[x]
        cx+=2*len(seq)
    assert W[:24]==before[:24]
    for i,b in enumerate(outputs):
        for k,ps in enumerate(maps(b)[1]):
            z=W[24+i*12+k]^before[24+i*12+k]
            for t,p in ps:z^=before[12+t]&before[p]
            assert z==0
    return factors,cx

class Fused(Update):
    def __init__(self,n,policy):
        super().__init__()
        self.n=n;self.policy=policy;self.g=graphs(policy)
        self.patterns=set()
    def run(self,R,x,g,r):
        if r==1:return
        before=self.ops.copy()
        rec,tape=self.g[r]
        base=sum(len(v) for v in R)
        i=35-r
        if self.policy=='dyadic':
            packed=sum(len(w)==8 for w in R)
            if packed:base+=15+packed
        elif self.policy=='group16':
            if i>=5:base+=15+min(i,32)
        elif i>=(32 if self.policy=='neon' else 8):
            base+=31+min(i,32)
        assert base==occupancy(r,self.policy)
        assert x is R[2*r-2] and g is R[2*r-1]
        assert all(len(w)==12 for w in R[:2*r])
        for j in range(12):R[0][j]^=g[j]
        self.ops['CX']+=12
        live={('A',):x,('G',):g}
        active=0
        local=0
        def get(ref):return R[ref[1]] if ref[0]=="R" else live[ref]
        for op,*args in tape:
            if op=="ALLOC_U3":
                assert active==0
                c=Circuit([x,g,[0]*12,[0]*12],self.n,terms)
                a=c.words[0]
                z=c.product(a,0,a,1)
                live[("U3",)]=[c.v[j] for j in z]
                active+=12
            elif op=="FREE_U3":
                assert active==12 and live.pop(("U3",))==[c.v[j] for j in z]
                c.product(a,0,a,1,erase=z)
                c.stage("cube")
                bill=c.result()
                assert bill["T"]==42 and bill["Q"]==852
                self.ops.update(bill["ops"])
                active-=12
            elif op=="ALLOC":
                assert args[0] not in live
                live[args[0]]=[0]*12
                active+=12
            elif op=="HMR_FREE":
                key,u,y,b=args
                dst=live.pop(key)
                self.depth+=1
                self.drop(dst,get(y),b,get(u))
                active-=12
            elif op=="BURST":
                v,m,dest=args
                p=get(v);q=get(m)
                pattern=tuple(sorted((b,len(ids)) for b,ids in dest.items()))
                self.patterns.add(pattern)
                outs=[get(t) for b,_ in pattern for t in dest[b]]
                assert len(set(map(id,[p,q]+outs)))==2+len(outs)
                factors,cx=prepared(pattern)
                # Same CX conjugations as in prepared(), fused by GF(2) linearity.
                for left,right,dsts in factors:
                    zvalue=parity(p,left)&parity(q,right)
                    for off in dsts:outs[off//12][off%12]^=zvalue
                self.ops["CCX"]+=len(factors)
                self.ops['CX']+=cx
                self.st["groups"]+=1
                self.st["outputs"]+=len(pattern)
            else:raise ValueError(op)
            local=max(local,active)
            assert active>=0 and active==12*(len(live)-2)
        assert len(live)==2 and active==0 and self.depth==0
        assert local<=rec['scratch'] and base+local<=876
        self.peak=max(self.peak,base+local)
        delta=self.ops-before
        assert delta['CCX']==rec['T'] and delta['HMR']==rec['HMR']
        self.log.append(dict(r=r,start_Q=base,work_Q=local,peak=base+local,cap=rec["cap"],ops=dict(delta)))
    def report(self):
        return dict(policy=self.policy,distinct_patterns=len(self.patterns),
             basis_pairs_per_pattern=144,dirty_lanes_per_pattern=4096,
             aggregate_shape_counts=dict(self.st),levels=self.log,
             update_peak=self.peak,per_direction_ops=dict(self.ops),
             reference_update_T=98700,total_delta_T=2*self.ops['CCX']-98700,
             schedule_sha256=hashlib.sha256(graphfile.read_bytes()).hexdigest())
