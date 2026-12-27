# SPDX-License-Identifier: Apache-2.0
"""Stream the actual #55 key operations in memory, ending before converter.
Keep one native allocator, distinct transient circuit buffers and one simulator.
No KMB file is opened or generated.
"""
import os,sys,resource,inspect,atexit,time,json,csv,hashlib
from pathlib import Path
from collections import Counter
import kickmix as km
import numpy as np
W=Path(__file__).resolve().parent
P=W/('src' if sys.argv[1]=='control' else 'patched')
LIVE={'terminal','synthesis','synthesis_return','terminal_return'}
MODE=sys.argv[1]
OUT=W/MODE
OUT.mkdir(exist_ok=True)
SHOTS=int(os.getenv("SHOTS","0"))
COMP=P/'stack/code/component.py'
def init():
    start=COMP.read_text().split('from charge_trace import Audit')[0]
    start=start.replace('atexit.register(scalar_events.install(V7,a.out,False,False,True))','pass')
    sys.argv=[str(COMP),'--src',str(P/'stack/conf_build'),'--official',os.environ['OFFICIAL'],'--out',str(P/'stack'),'fullnp']
    g={'extra':W/'overlay','__name__':'driver67','__file__':str(COMP)}
    exec(compile(start,str(COMP),'exec'),g)
    return g
g=init()
V=g['V7']; CE=g['CE']; inst=g['inst']; trace=g['trace']
import endnode as EN
def nt():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def where(f):
    seq=[]
    while f is not None:
        c=f.f_code
        if c.co_name=='<module>' or c.co_name in ('prefix_or_close','marked','emit_key_closing','emit_key_prefix'):break
        name=os.path.basename(c.co_filename)
        if name!='profile67.py':seq.append(f'{name}:{f.f_lineno}/{c.co_name}')
        f=f.f_back
    return ' > '.join(reversed(seq))
from charge_trace import Audit
class Tape:
    def __init__(self):
        self.allocator=km.CircuitBuilder()
        self.allocator.set_max_qubits(889)
        self.stage_name='registers'
        self.slot=-1
        self.work=Counter()
        self.trans=[]
        self.dep=0
        self.maxbit=0
        self.bits=0
        self.t=0
        self.paths=Counter()
        self.q0=0
        self.qmax=0
        self.cnt=Counter()
        self.segments=[]
        self.start()
    def start(self):
        self.ops=km.CircuitBuilder()
        # Isolate the backend-private del_and outcome from the persistent HMR bits.
        self.ops.alloc_bits(4096)
        self.t=0
        self.qmax=self.q0=self.num_allocated_qubits
    def flush(self):
        assert self.dep==0
        c=self.ops.finish_circuit()
        self.ops=None
        st=c.operation_statistics()
        assert c.num_qubits<=889 and st.num_toffoli_like==self.t,(st.num_toffoli_like,self.t)
        row=dict(stage=self.stage_name,slot=self.slot,q_in=self.q0,q_peak=self.qmax,q_out=self.num_allocated_qubits,
                 spare_min=889-self.qmax,raw_T=self.t,operations=st.num_instructions)
        if SHOTS:
            sim.do(c)
            if COUNT:
                row['raw_charged_sum']=sim.operation_statistics().num_toffoli_like
                sim.clear_operation_statistics()
        if self.stage_name in ('terminal','terminal_return') and os.getenv('LOCAL')=='1':
            from lower67 import analyze
            analyze(c,OUT,self.stage_name)
        self.segments.append(row)
        del c
        self.start()
    @property
    def num_allocated_qubits(self):return self.allocator.num_allocated_qubits
    def __getattr__(self,k):
        if k in ('create_quantum_register','set_max_qubits','num_free_qubits','max_qubits'):
            return getattr(self.allocator,k)
        return getattr(self.ops,k)
    def alloc_bits(self,n):
        out=self.allocator.alloc_bits(n)
        self.maxbit=max(self.maxbit,max((x.id+1 for x in out),default=0))
        assert self.maxbit<=4096
        return out
    def alloc_qubits(self,n):
        q=self.allocator.alloc_qubits(n)
        self.qmax=max(self.qmax,self.num_allocated_qubits)
        self.event('alloc',q)
        return q
    def event(self,kind,q):
        if self.stage_name not in LIVE or not PROFILE:return
        if isinstance(q,(km.q,km.b)):q=[q]
        if len(q)==0 or not isinstance(q[0],km.q):return
        self.trans.append((self.stage_name,self.slot,self.t,kind,self.num_allocated_qubits,889-self.num_allocated_qubits,
                         ' '.join(str(i.id) for i in q),where(sys._getframe(2))))
    def free(self,q):
        self.allocator.free(q)
        self.event('free',q)
    def push_condition(self,*a):
        self.dep+=1
        return self.ops.push_condition(*a)
    def pop_condition(self):
        self.dep-=1
        return self.ops.pop_condition()
    def trig(self,kind,x,y,z,*a,**kw):
        n=Audit.tr(self,x,y,z)
        if n:
            if self.stage_name in LIVE and PROFILE:
                self.paths[self.stage_name,self.slot,self.num_allocated_qubits,self.dep,kind,where(sys._getframe(2))]+=n
            self.t+=n
        return getattr(self.ops,kind)(x,y,z,*a,**kw)
    def ccx(self,*a,**kw):return self.trig('ccx',*a,**kw)
    def ccz(self,*a,**kw):return self.trig('ccz',*a,**kw)
    def cswap(self,*a,**kw):return self.trig('cswap',*a,**kw)
    def init_and(self,*a,**kw):return self.trig('init_and',*a,**kw)

class Observer(trace.Meter):
    def __getattr__(self,key):
        return getattr(self.b,key)
    def stage(self,label):
        if self.stages:
            self.b.flush()
            self.b.slot=-1
        self.b.stage_name=label
        super().stage(label)
def paired(kind):
    orig=getattr(V.P.Synthesis,kind)
    def prefix_or_close(builder,n,d,p,idx,*args,**kw):
        tap=builder.b
        if tap.slot!=-1:tap.flush()
        tap.slot=idx if kind=='emit_prefix' else idx.node_index
        result=orig(builder,n,d,p,idx,*args,**kw)
        return result
    setattr(V.P.Synthesis,kind,prefix_or_close)
def cols(path,head,vals):
    with (OUT/path).open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(head);wr.writerows(vals)
COUNT=os.getenv('COUNT','0')=='1'
PROFILE=os.getenv('PROFILE','1')=='1'
if MODE!='control':
    assert 'terminal67' in sys.modules
paired('emit_prefix');paired('emit_closing')
tap=Tape()
b=Observer(tap,g['a'].out)
S=[b.create_quantum_register(12,f'S{i}') for i in range(70)]
trace.install(V,CE,inst,b,g['a'].out)
if SHOTS:
    from fixtures67 import initialize
    sim=km.Simulator(batch_size=SHOTS,seed=67131,counting_operations=COUNT)
    expected,weights=initialize(sim,S,SHOTS)
def chunk(mark):
    if tap.stage_name.startswith('extract') and tap.t>=3000:tap.flush()
k=V.emit_key_prefix(b,S,stage=chunk)
if SHOTS:
    tap.flush()
    digest=hashlib.sha256()
    for lo in range(0,889,8):
        pub=sim.read_across_shots(km.array([km.q(i) for i in range(lo,min(lo+8,889))]))
        digest.update(memoryview(np.ascontiguousarray(pub)))
        del pub
    mid=digest.hexdigest()
    print('S2 output',mid,'kib',nt(),flush=True)
V.emit_key_closing(b,k,stage=chunk)
b.stage(None)
assert b.num_allocated_qubits==840
stats=Counter()
for row in tap.segments:stats[row['stage']]+=row['raw_T']
print('raw',stats,'bits',tap.maxbit,'peak rss kB',nt())
if PROFILE:
    cols('paths.csv',['stage','slot','live_q','condition_depth','gate','call_path','raw_T'],((*k,n) for k,n in tap.paths.items()))
    cols('allocations.csv',['stage','slot','raw_T_before','event','live_after','spare_after','qubits','call_path'],tap.trans)
    cols('segments.csv',list(tap.segments[0]),(r.values() for r in tap.segments))
data=dict(stages=b.stages,raw_T=dict(stats),chunks=tap.segments,max_bit_count=tap.maxbit,
          phase17=g['phase17_component'].calls,ripple=g['ripple22'].calls,rss_kib=nt(),shots=SHOTS)
if SHOTS:
    data["forward_digest"]=mid
    e=np.zeros(SHOTS,dtype=bool); a=np.zeros_like(e)
    for i,reg in enumerate(S):
        got=sim.read_across_shots(reg)
        e|=np.any(got!=expected(i),axis=0)
    a|=sim.read_across_shots(km.array([km.q(i)for i in range(840,889)])).any(axis=0)
    ph=sim.read_phase_flipped_across_shots().reshape(-1)
    data['errors']={key:np.nonzero(ar)[0].tolist() for key,ar in [('syndrome',e),('scratch',a),('phase',ph)]}
    data['weights']={int(j):int(np.sum(weights==j)) for j in np.unique(weights)}
    print('Errors', {key:(len(ids),ids[:8]) for key,ids in data['errors'].items()},flush=True)
data['rss_kib']=nt()
(OUT/('audit.json' if not SHOTS else 'simulation.json')).write_text(json.dumps(data,indent=2)+'\n')
