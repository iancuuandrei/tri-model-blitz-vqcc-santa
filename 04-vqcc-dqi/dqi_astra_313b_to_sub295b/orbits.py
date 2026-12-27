# SPDX-License-Identifier: Apache-2.0
"""Exercise all chart choices on the six historical syndrome fixtures.
This stagewise Kickmix diagnostic never replaces official scoring or supplies its inputs.
"""
from pathlib import Path
import numpy as np, json, os, sys, time
from meter import cut
from validate import ROOT,sha
import kickmix as km
import qhdl_kmb as K
from dqi import verify_submission_dqi as v
from heads import packed,check

def state(sim,reg):
    a=sim.read_across_shots(reg).T
    return np.pad(a,((0,0),(0,(-a.shape[1])%12))).reshape(256,-1,12)@(1<<np.arange(12))

def reproduce(parts,stages,full,spec,tables,sy,masks,anc,*,paired=False):
    """Reconstruct a prior failure with the native sampler and batch seed."""
    if paired:
        report=json.loads((ROOT/'receipts/candidate/paired.json').read_text())
        assert report['failures']==[52373]
        j,L=divmod(52373,256)
        name='paired'
        salt=''
        seed=v._initial_seed(report['anchor'],salt)
    else:
        report=json.loads((ROOT/'receipts/candidate/engine-5.json').read_text())
        assert report['failures']==[dict(batch=56,value=[185],phase=[])]
        j,L=56,185
        name='holdout'
        salt=report['salt']
        seed=v._initial_seed(report['circuit_sha256'],salt)
    seeds=np.random.SeedSequence(seed,pool_size=8).generate_state(3200,dtype=np.uint64).reshape(-1,2,4)
    a,b=[int.from_bytes(w,'little') for w in seeds[j]]
    x,m,ph=v.sample_shots(spec,tables,np.random.default_rng(a),256)
    rng=np.random.default_rng(a)
    weights=rng.choice(36,size=256,p=v.optimal_dqi_weights(4095,35,12,2016)**2)
    assert np.array_equal(m,rng.integers(0,spec.q-1,size=m.shape,endpoint=True,dtype=np.int64))
    for k in range(L+1):
        pos=rng.choice(4095,size=weights[k],replace=False)
        val=rng.integers(1,4095,size=weights[k],endpoint=True,dtype=np.int64)
    fixture=dict(positions=pos.tolist(),values=val.tolist(),weight=int(weights[L]),syndromes=x[L].tolist())
    sim=km.Simulator(batch_size=256,counting_operations=True,seed=b)
    sim.use_same_registers_as(full)
    inp=v.to_bits(x,12)
    sim.write_across_shots(sy,inp)
    sim.write_across_shots(masks,v.to_bits(m,12))
    allq=km.array([km.q(i) for i in range(full.num_qubits)])
    snapshots={}
    for stage,part in zip(stages,parts,strict=True):
        sim.do(part)
        snapshots[stage['stage']]=state(sim,allq)
    bad=(sim.read_across_shots(sy)^inp).any(axis=0)|sim.read_across_shots(anc).any(axis=0)
    assert np.flatnonzero(bad).tolist()==[L]
    h=packed(snapshots['extract'][L])
    model,events=check(packed(snapshots['geometry'][L]),h)
    shifts=(tables.log[snapshots['registers'][:,0]]-tables.log[x[:,0]])%4095
    changes={}
    for label,before in [('converter_return','synthesis'),('synthesis_return','terminal'),('terminal_return','extract')]:
        changes[label]=np.flatnonzero(snapshots[label][L]!=snapshots[before][L]).tolist()
    diag=dict(tier='one existing batch replayed, no additional independent shots',salt=salt,
              index=256*j+L,rotation=int(shifts[L]),fixture=fixture,events=events,observed=h,model=model,
              head_mismatch=[j for j in range(len(h)) if h[j]!=model[j]],changed_words=changes,
              stage_snapshots={key:x[L].tolist() for key,x in snapshots.items()})
    (ROOT/f'receipts/{name}_trace.json').write_text(json.dumps(diag,indent=2))
    print(name,diag['index'],diag['rotation'],fixture['weight'],events,diag['head_mismatch'],flush=True)
    return fixture

def run():
    data=json.loads((ROOT/'dqi.resources.json').read_text())
    cases=json.loads((ROOT/'receipts/fixtures.json').read_text())
    assert len(cases)==6 and sha(ROOT/'dqi.kmb')==data['sha256']
    k=K.read(str(ROOT/'dqi.kmb'))
    parts=list(cut(k,data['stages']))
    del k
    full=max(parts,key=lambda x:x.num_qubits)
    spec=v.ProblemSpecDQI.benchmark_instance()
    syn,ms,anc=v.validate_registers(full,spec)
    sy=km.array(syn);masks=km.array(ms)
    tables=v.FieldTables(km.GF2Field(12))
    cases.append(reproduce(parts,data['stages'],full,spec,tables,sy,masks,anc))
    cases.append(reproduce(parts,data['stages'],full,spec,tables,sy,masks,anc,paired=True))
    if '--traces-only' in sys.argv:return
    rng=np.random.default_rng(62529444)
    diagnostics=[]
    for i,c in enumerate(cases):
        s=np.array(c['syndromes'],dtype=np.int64)
        x=np.tile(s,(256,1));inp=v.to_bits(x,12)
        pos=np.array(c['positions']);vals=np.array(c['values'])
        assert np.array_equal(np.bitwise_xor.reduce(tables.antilog[(tables.log[vals][None,:]+np.arange(1,71)[:,None]*pos)%4095],axis=1),s)
        assert s[0]!=0
        counts=np.zeros(256,dtype=np.int64)
        vbad=np.zeros_like(counts);pbad=np.zeros_like(counts)
        batch=0
        while not counts.all() and batch<36:
            m=rng.integers(4096,size=(256,spec.m),dtype=np.int64)
            phases=np.array([sum(int(k).bit_count() for k in row&vals)&1 for row in m[:,pos]],dtype=bool)
            seed=250003+100*i+batch
            sim=km.Simulator(batch_size=256,counting_operations=True,seed=seed)
            sim.use_same_registers_as(full)
            sim.write_across_shots(sy,inp)
            sim.write_across_shots(masks,v.to_bits(m,12))
            sim.do(parts[0])
            # Infer the actual HMR-selected rotation from the observed syndrome.
            after=sim.read_across_shots(sy).T.reshape(256,70,12)@(1<<np.arange(12))
            rotation=(tables.log[after[:,0]]-tables.log[s[0]])%4095
            assert np.all((rotation>=1)&(rotation<=256))
            expected=tables.antilog[(tables.log[s]+rotation[:,None]*np.arange(1,71))%4095]
            expected[:,s==0]=0
            assert np.array_equal(after,expected)
            for part in parts[1:]:sim.do(part)
            values=(sim.read_across_shots(sy)^inp).any(axis=0)|sim.read_across_shots(anc).any(axis=0)
            phase=(sim.read_phase_flipped_across_shots()^phases)&~values
            np.add.at(counts,rotation-1,1)
            np.add.at(vbad,rotation-1,values)
            np.add.at(pbad,rotation-1,phase)
            batch+=1
        row=dict(fixture=i,weight=c['weight'],shots=256*batch,distinct_rotations=int(np.count_nonzero(counts)),value_errors=int(vbad.sum()),phase_errors=int(pbad.sum()),counts=counts.tolist(),value_by_rotation=vbad.tolist(),phase_by_rotation=pbad.tolist())
        diagnostics.append(row)
        print(i, row['weight'],row['shots'],row['distinct_rotations'],row['value_errors'],row['phase_errors'],flush=True)
        (ROOT/'receipts/orbits.json').write_text(json.dumps(dict(tier='non-scoring staged Kickmix repeat panel',sha256=data['sha256'],panels=diagnostics),indent=1))
        assert counts.all()
if __name__=='__main__':run()
