# SPDX-License-Identifier: Apache-2.0
"""Strict XOR gate emitter and independent branch-complete verifier."""
import os, sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,io,psutil
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
KM=Path(r'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km')
OFFICIAL=BASE.parent/'data/official/verifiers/dfthcsos/scoreinfra'
sys.path[:0]=[str(KM),str(OFFICIAL)]
import kickmix as km
import circuits as official
PEAK=lambda:psutil.Process().memory_info().peak_wset
def sha(x): return hashlib.sha256(x).hexdigest()
def each(mask):
    while mask:
        lo=mask&-mask
        yield lo.bit_length()-1
        mask^=lo
def ix(x): return (x & -x).bit_length()-1
def pack(a):return int.from_bytes(np.packbits(a,bitorder='little'),'little')
def vectors(words):
    return [pack((words[:,j]>>b)&1) for j in range(5) for b in range(7)]
def dot(mask,vec):
    z=0
    for i in each(mask):z^=vec[i]
    return z

class Lin:
    def __init__(self,items=()):
        self.d={}
        for x,t in items:self.add(x,t)
    def reduce(self,x,t=0):
        while x:
            row=self.d.get(x.bit_length())
            if row is None:break
            x^=row[0];t^=row[1]
        return x,t
    def add(self,x,t=0):
        x,t=self.reduce(x,t)
        if x:self.d[x.bit_length()]=(x,t)
        return bool(x)
    def solve(self,x):
        r,t=self.reduce(x)
        assert not r,('outside span',x)
        return t
    def __len__(self):return len(self.d)

# Internal linear forms are masks of physical qubits. Qubit 128 denotes the scalar 1.
ONE=1<<128
def linear(U,t):
    assert not (U>>t)&1
    return [('X',t) if q==128 else ('CX',q,t) for q in each(U)]
def broadcast(U,out):
    return [op for t in each(out<<11) for op in linear(U,t)]
class Emit:
    def __init__(self):
        self.ops=[];self.nb=0;self.free=set(range(46,128));self.stats={}
    def alloc(self):
        q=min(self.free);self.free.remove(q);return q
    def lin(self,U,out):self.ops.extend(broadcast(U,out))
    def gate(self,U,V,targets,category):
        # Conjugate a single product by invertible linear maps on controls and targets.
        assert not ((U|V)&targets) and targets
        u=U&(ONE-1);v=V&(ONE-1)
        if not u or not v or u==v:
            w=V if U==ONE else U if V==ONE or U==V else 0
            for t in each(targets):self.ops.extend(linear(w,t))
            return
        if not u&~v:U,V,u,v=V,U,v,u
        a,b,t=ix(u&~v),ix(v),ix(targets)
        pre=[('CX',t,i) for i in each(targets^(1<<t))]
        pre+=linear(U^(1<<a),a)+linear(V^(1<<b),b)
        self.ops.extend(pre);self.ops.append(('CCX',a,b,t));self.ops.extend(reversed(pre))
        self.stats[category]=self.stats.get(category,0)+1
    def measure(self,q,terms):
        assert q>=46 and q not in self.free
        self.free.add(q)
        self.ops.append(('HMR',q,self.nb))
        for t in terms:
            assert q not in t
            self.ops.append((('NEG','Z','CZ','CCZ')[len(t)],*t,self.nb))
        self.nb+=1
    def undo(self,q,U,V):
        terms=set()
        for a in each(U):
            for b in each(V):
                t=tuple(sorted({a,b}-{128}));terms^={t}
        self.measure(q,sorted(terms))
    def scratch(self,U,V,category):
        t=self.alloc();self.gate(U,V,1<<t,category);return t
def kmx(ops):
    txt=[]
    for i,(name,lo,n) in enumerate([('selection',0,11)]+[(f'word_{j}',11+7*j,7) for j in range(5)]):
        txt.extend(f'APPEND_TO_REGISTER q{q} r{i}' for q in range(lo,lo+n))
        txt.append(f'REGISTER r{i} "{name}"')
    for tag,*args in ops:
        if tag=='HMR':txt.append(f'HMR q{args[0]} b{args[1]}');continue
        suffix=f' if b{args.pop()}' if tag in ('Z','CZ','CCZ','NEG') else ''
        txt.append(tag+''.join(f' q{q}' for q in args)+suffix)
    return '\n'.join(txt)+'\n'

def prove(ops,delta):
    # The upper 35 bits are independent formal word symbols. No nonlinear
    # or measurement operation may depend on them, even transiently.
    A=len(delta); full=(1<<A)-1
    q=[pack((np.arange(A)>>i)&1) for i in range(11)]+[1<<(A+i) for i in range(35)]+[0]*82
    expected=list(q)
    for i,x in enumerate(vectors(delta)):expected[11+i]^=x
    phases=[]
    for op in ops:
        tag=op[0];a=op[1]
        if tag=='CX':q[op[2]]^=q[a]
        elif tag=='X':q[a]^=full
        elif tag=='CCX':
            assert (q[a]|q[op[2]])>>A==0
            q[op[3]]^=q[a]&q[op[2]]
        elif tag=='HMR':
            assert a>=46 and op[2]==len(phases) and q[a]>>A==0
            phases.append(q[a]);q[a]=0
        else:
            assert tag in ('Z','CZ','CCZ','NEG')
            v=full
            for i in op[1:-1]:
                assert q[i]>>A==0
                v&=q[i]
            phases[op[-1]]^=v
    assert q==expected and not any(phases)
def mutations(ops,delta):
    checks=[ops+[x] for x in [('X',0),('X',11),('X',46),('Z',0,0),('HMR',11,0),('Z_POW',0,0.5),('CX',11,12)]]
    for tag in ('CCX','HMR','CZ','CCZ'):
        indices=[i for i,op in enumerate(ops) if op[0]==tag]
        if indices:checks.append(ops[:indices[0]]+ops[indices[0]+1:])
    for bad in checks:
        try:prove(bad,delta)
        except (AssertionError,IndexError):continue
        raise RuntimeError('undetected mutation')
    bad=delta.copy();bad[-1,4]^=64
    try:prove(ops,bad)
    except AssertionError:return len(checks)+1
    raise RuntimeError('undetected reference fault')

def verify(name,e,prev,nxt,shots=64,seed=108):
    delta=prev^nxt;A=len(delta)
    prove(e.ops,delta)
    nmut=mutations(e.ops,delta)
    circ=km.Circuit(kmx(e.ops))
    buf=io.BytesIO();circ.to_file(buf,'kmb');raw=buf.getvalue()
    circ2=km.Circuit.from_file(io.BytesIO(raw),'kmb')
    assert circ==circ2 and circ2.num_qubits<=128 and 'Z_POW' not in str(circ2)
    layout=official.register_layout([circ2])
    ccx=sum(1 for op in e.ops if op[0]=='CCX')
    ccz=sum(1 for op in e.ops if op[0]=='CCZ')
    assert ccx+ccz==circ2.operation_statistics().num_toffoli_like and ccx==sum(e.stats.values())
    totals=[0,0]
    for start in range(0,shots,8):
        reps=min(8,shots-start);a=np.tile(np.arange(A),reps)
        bits=((a[None,:]>>np.arange(11)[:,None])&1).astype(bool)
        sim=km.Simulator(batch_size=len(a),seed=seed+start,counting_operations=True,debug_print=False)
        sim.use_same_registers_as(circ2)
        for d,(src,tgt) in enumerate(((prev,nxt),(nxt,prev))):
            sim.clear_for_shot();sim.clear_operation_statistics()
            sim.write_across_shots(layout.selection,bits)
            for j,word in enumerate(layout.words):
                sim.write_across_shots(word,((src[a,j][None,:]>>np.arange(7)[:,None])&1).astype(bool))
            sim.do(circ2)
            official._check_state(sim,circ2,layout,bits,name)
            for j,word in enumerate(layout.words):
                assert np.array_equal(sim.read_across_shots(word),((tgt[a,j][None,:]>>np.arange(7)[:,None])&1).astype(bool))
            totals[d]+=int(sim.operation_statistics().num_toffoli_like)
        del sim
        assert PEAK()<300000000
    n=A*shots
    if not ccz:assert totals==[ccx*n]*2
    else:assert all(ccx*n<t<(ccx+ccz)*n for t in totals)
    directory=ROOT/'circuits';directory.mkdir(exist_ok=True)
    (directory/(name+'.kmb')).write_bytes(raw)
    return dict(name=name,A=A,ccx=ccx,ccz_if=ccz,expected=ccx+ccz/2,mean=sum(totals)/(2*n),
      shots_each=n,executed=totals,counts=e.stats,q=circ2.num_qubits,hmr=e.nb,ops=len(e.ops),
      strict_xor=True,selection_errors=0,word_errors=0,work_errors=0,phase_errors=0,z_pow=0,
      mutations_rejected=nmut,sha256=sha(raw),delta_sha256=sha(delta.tobytes()),peak_rss_bytes=PEAK())

