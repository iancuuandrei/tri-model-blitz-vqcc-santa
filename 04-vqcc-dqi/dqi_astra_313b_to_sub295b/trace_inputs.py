# SPDX-License-Identifier: Apache-2.0
"""Replay the shared counterexamples with the stock sampler and simulator."""
from pathlib import Path
import numpy as np, json, os, sys
from dqi import verify_submission_dqi as V
from meter import cut
import qhdl_kmb as K
import kickmix as km
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'dqi_astra_google_tools_hybrid'
OPUS=ROOT.parent/'dqi_opus55_alg_sub300b'
spec=V.ProblemSpecDQI.benchmark_instance()
field=km.GF2Field(12)
tables=V.FieldTables(field)
probs=V.optimal_dqi_weights(spec.m,spec.max_errors,12,spec.r)**2
def inputs():
    old=json.loads((OPUS/'results/qv2_failure_census.json').read_text())
    known=[f for r in old['runs'] for f in r.get('failures',[])]
    ident=json.loads((BASE/'receipts/early/official-0.json').read_text())['circuit_sha256']
    seeds=np.random.SeedSequence(V._initial_seed(ident,''),pool_size=8).generate_state(8*400,dtype=np.uint64).reshape(-1,2,4)
    j,l=divmod(11900,256)
    a,b=[int.from_bytes(v,'little') for v in seeds[j]]
    x,m,p=V.sample_shots(spec,tables,np.random.default_rng(a),256,probs)
    r=np.random.default_rng(a)
    weights=r.choice(len(probs),size=256,p=probs)
    assert np.array_equal(m,r.integers(0,spec.q-1,size=m.shape,endpoint=True,dtype=np.int64))
    for k in range(l+1):
        pos=r.choice(spec.m,size=weights[k],replace=False)
        val=r.integers(1,spec.q-1,size=weights[k],endpoint=True,dtype=np.int64)
    cases=[dict(positions=pos.tolist(),values=val.tolist(),weight=int(weights[l]),syndromes=x[l].tolist()),*known]
    for arr in x,m,p:arr[[0,l]]=arr[[l,0]]
    for i,c in enumerate(cases):
        j=np.array(c['positions'])
        v=np.array(c['values'])
        assert np.array_equal(np.bitwise_xor.reduce(tables.antilog[(tables.log[v][None,:]+np.arange(1,71)[:,None]*j)%4095],axis=1),c['syndromes'])
        x[i]=c['syndromes']
        p[i]=sum(int(u).bit_count() for u in v&m[i,j])%2
    (ROOT/'receipts/fixtures.json').write_text(json.dumps(cases,indent=2))
    print('weights',weights[l],[c['weight'] for c in cases])
    return x,m,p,b
def trace(path,info,dest):
    x,m,p,b=inputs()
    k=K.read(str(path))
    stages=json.loads(info.read_text())['stages']
    pieces=list(cut(k,stages))
    widest=max(pieces,key=lambda c:c.num_qubits)
    sy,ms,anc=V.validate_registers(widest,spec)
    sim=km.Simulator(batch_size=256,counting_operations=True,seed=b)
    sim.use_same_registers_as(widest)
    sim.write_across_shots(km.array(sy),V.to_bits(x,12))
    sim.write_across_shots(km.array(ms),V.to_bits(m,12))
    data={}
    def snapshot():
        q=sim.read_across_shots(km.array([km.q(i) for i in range(widest.num_qubits)]))
        return np.pad(q.T,((0,0),(0,(-widest.num_qubits)%12))).reshape(256,-1,12)@(1<<np.arange(12))
    data['in']=snapshot()
    for c,r in zip(pieces,stages):
        sim.do(c)
        stage=r['stage']
        data[stage]=snapshot()
        print(stage,data[stage][:6,66:].tolist(),flush=True)
    for x1,x2 in [('converter_return','synthesis'),('synthesis_return','terminal'),('terminal_return','extract'),('extract_return','in')]:
        diff=data[x1]!=data[x2]
        print(x1,x2, 'distinct',diff.any(axis=1).sum(),'bad',(diff.sum(axis=1))[:18].tolist(),[(diff[i]).nonzero()[0].tolist()[:14] for i in range(6)])
    bad=(sim.read_across_shots(km.array(sy))^V.to_bits(x,12)).any(axis=0)|sim.read_across_shots(anc).any(axis=0)
    ph=(sim.read_phase_flipped_across_shots()^p)&~bad
    print('bad',np.flatnonzero(bad),'phase',np.flatnonzero(ph))
    np.savez(dest,**data,bad=bad,phase=ph)
if __name__=='__main__':
    if len(sys.argv)>1:trace(Path(sys.argv[1]),Path(sys.argv[2]),ROOT/'receipts/new_trace.npz')
    else:trace(BASE/'dqi.kmb',BASE/'hybrid/post_0_8/merged.resources.json',ROOT/'receipts/control_trace.npz')
