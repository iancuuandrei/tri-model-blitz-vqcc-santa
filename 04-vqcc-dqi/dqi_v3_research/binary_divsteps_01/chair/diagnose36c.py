# SPDX-License-Identifier: Apache-2.0
"""Recover exceptional public validation witnesses. No production imports.
Adapted from #76 sample63 and isolation63 as attributed in NOTICE."""
import hashlib,json,numpy as np,sys,os
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import kickmix as km
from dqi import verify_submission_dqi as v
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'cmain'
sys.path.insert(0,str(src))
import diagnose63 as d
from chart63 import places
from isolation63 import checked
d.order=tuple(json.loads((ROOT.parents[1]/'dqi_astra76_grandfusion_q889/RESULTS.json').read_text())['extract_order'])
spec=v.ProblemSpecDQI.benchmark_instance()
w=v.optimal_dqi_weights(4095,35,12,2016)**2
F=km.GF2Field(12)
tables=v.FieldTables(F)
b=km.CircuitBuilder()
s=[b.create_quantum_register(12,f"S{i}") for i in range(70)]
e=[b.create_classical_register(12,f"E{i}") for i in range(4095)]
q=b.alloc_qubits(12)
m=b.alloc_bits(12)
b.hmr(q,m)
circ=b.finish_circuit()
def check(r):
    seed=v._initial_seed(r["origin"],r["salt"])
    bseed=np.random.SeedSequence(seed,pool_size=8).generate_state(3200,dtype=np.uint64).reshape(-1,2,4)[r['batch']]
    rng,sim_seed=[int.from_bytes(x,'little') for x in bseed]
    S,E,p=v.sample_shots(spec,tables,np.random.default_rng(rng),256,w)
    j=r['lane']
    for a,key in ((S,"syndrome_sha256"),(E,"masks_sha256")):
        r[key]=hashlib.sha256(a[j].astype("<u2").tobytes()).hexdigest()
    r['phase']=int(p[j])
    r['weight']=int(np.random.default_rng(rng).choice(36,size=256,p=w)[j])
    sim=km.Simulator(batch_size=256,debug_print=False,counting_operations=True,seed=sim_seed)
    sim.use_same_registers_as(circ)
    sim.do(circ)
    bits=sim.read_across_shots(m)
    offset=1+int(bits.reshape(12,256)[:,j].astype(np.int64)@(1<<np.arange(12)))
    r['d']=offset;r['shifted']=[F.mul(int(x),F.pow(F.primitive_element,(i*offset)%4095)) for i,x in enumerate(S[j],1)]
    import coordinate36
    r['shift_original']=r['shifted']
    r['exponent']=coordinate36.select()
    r['shifted']=[coordinate36.phi(x,r['exponent']) for x in r['shift_original']]
    z=d.trace(r,places())
    if 'failed' in z:
        print('VERIFIED',r['batch'],j,r['weight'],offset,z,flush=True)
        return dict(sample=r,analysis=z)
    try:z=checked(r,places())
    except Exception as ex:
        z=dict(exception=repr(ex))
    if z is None:z=d.trace(r,places())
    print('VERIFIED',r['batch'],j,r['weight'],offset,{k:t for k,t in z.items() if k not in ('Df','Nf')},flush=True)
    return dict(sample=r,analysis=z)
def main():
    report=ROOT/sys.argv[1]
    obj=json.loads(report.read_text())
    assert obj['circuit_sha256']==json.loads((src/'dqi.resources.json').read_text())['sha256']
    rows=[]
    for f in obj['failed_batches']:
        for lane in sorted(set(f['value']+f['phase'])):
            rows.append(check(dict(origin=obj['circuit_sha256'],salt=obj['salt'],batch=f['index'],lane=lane)))
    out=ROOT/'tmp'/('diagnose-'+obj['circuit_sha256'][:12]+'-'+report.stem+'.json')
    assert not out.exists()
    out.write_text(json.dumps(rows,indent=2,default=lambda x:x.item())+'\n')
if __name__=='__main__':main()
