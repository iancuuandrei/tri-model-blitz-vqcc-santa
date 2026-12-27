# SPDX-License-Identifier: Apache-2.0
"""Stream all nine unlowered compiler stages into a native simulator.
No verifier calls. Transient del_and bits have a separate namespace.
"""
from pathlib import Path
import os,sys
ws=Path(__file__).resolve().parent
os.environ['PROFILE']='0'
os.environ['COUNT']='1'
os.environ['LOCAL']='1'
shots=int(os.getenv('SHOTS',1024))
os.environ['SHOTS']=str(shots)
code=(ws/'profile67.py').read_text().split('tap=Tape()')[0]
code=code.replace('4096','99000')
exec(compile(code,str(ws/'profile67.py'),'exec'))
class FullTape(Tape):
    def start(self):
        super().start()
        self.cxs=0
    def cx(self,*a,**kw):
        self.cxs+=1
        if self.cxs>=160000 and not self.dep and self.stage_name not in LIVE:
            self.flush()
        self.ops.cx(*a,**kw)
    def create_classical_register(self,*a):
        return self.allocator.create_classical_register(*a)
    def pop_condition(self):
        super().pop_condition()
        if self.cxs>=130000 and not self.dep and self.stage_name not in LIVE:self.flush()
def sample():
    f=km.GF2Field(12)
    anti=np.array([f.pow(f.primitive_element,i)for i in range(4095)],np.int32)
    logs=np.zeros(4096,dtype=np.int32);logs[anti]=np.arange(4095)
    k=np.arange(36);off=np.sqrt(k[1:]*(4096-k[1:]))
    w=np.linalg.eigh(np.diag(k*64/np.sqrt(2016*2080))+np.diag(off,1)+np.diag(off,-1))[1][:,-1]**2
    rng=np.random.default_rng(676701)
    weights=rng.choice(36,size=shots,p=w)
    syn=np.zeros((70,shots),dtype=np.uint16)
    masks=rng.integers(4096,size=(4095,shots),dtype=np.uint16)
    ph=np.zeros(shots,dtype=bool)
    rows=np.arange(1,71,dtype=np.int32)[:,None]
    for i,k in enumerate(weights):
        p=rng.choice(4095,int(k),replace=False).astype(np.int32)
        v=rng.integers(1,4096,size=int(k),dtype=np.int32)
        syn[:,i]=np.bitwise_xor.reduce(anti[(logs[v]+rows*p)%4095],axis=1)
        ph[i]=sum(int(u).bit_count() for u in v&masks[p,i])%2
    return syn,masks,ph,weights
def bits(x):return (x>>np.arange(12,dtype=np.uint16)[:,None])&1==1
tap=FullTape()
b=Observer(tap,g['a'].out)
S=[b.create_quantum_register(12,f'S{i}')for i in range(70)]
trace.install(V,CE,inst,b,g['a'].out)
E=[b.create_classical_register(12,f'E{i}')for i in range(4095)]
syn,masks,ph,weights=sample()
sim=km.Simulator(batch_size=shots,seed=676702,counting_operations=True)
for reg,col in zip(S+E,(*syn,*masks),strict=True):sim.write_across_shots(reg,bits(col))
def stage(mark):
    if tap.stage_name.startswith('extract') and tap.t>=3000:tap.flush()
V.emit(b,S,E,j_min=15,scan_positions=4095,stage=stage)
b.stage(None)
assert b.num_allocated_qubits==840
g['fusion_core'].assert_settled(g['a'].out)
v=np.zeros(shots,dtype=bool)
em=np.zeros_like(v)
for reg,col in zip(S,syn):v|=(sim.read_across_shots(reg)^bits(col)).any(axis=0)
for reg,col in zip(E,masks):em|=(sim.read_across_shots(reg)^bits(col)).any(axis=0)
a=sim.read_across_shots(km.array([km.q(i) for i in range(840,889)])).any(axis=0)
pe=ph^sim.read_phase_flipped_across_shots().reshape(-1)
errors={lab:np.nonzero(vals)[0].tolist() for lab,vals in [('input',v),('scratch',a),('E',em),('phase',pe)]}
stats=Counter();sums=Counter()
for row in tap.segments:
    stats[row['stage']]+=row['raw_T']
    sums[row['stage']]+=row['raw_charged_sum']
assert sum(stats.values())==(326536 if MODE=='control' else 326339),stats
info=dict(raw_T=dict(stats),raw_total=sum(stats.values()),raw_T_sum=dict(sums),raw_mean=sum(sums.values())/shots,
          raw_by_stage={s:k/shots for s,k in sums.items()},q_peak=max(x['peak'] for x in b.stages),
          shots=shots,errors=errors,weights=Counter(map(int,weights)),num_chunks=len(tap.segments),
          operation_count=sum(x['operations']for x in tap.segments),stages=b.stages,rss_kib=nt(),
          phase17=g['phase17_component'].calls,ripple=g['ripple22'].calls,dispatch=g['inverse20'].calls,
          persistent_high_water=tap.maxbit,simulator_private_bit_start=99000,
          source_hash=hashlib.sha256(memoryview(syn)).hexdigest(),
          masks_hash=hashlib.sha256(memoryview(masks)).hexdigest())
print(json.dumps(info),flush=True)
(OUT/'full-stream.json').write_text(json.dumps(info,indent=2)+'\n')
