# SPDX-License-Identifier: Apache-2.0
"""Native support diagnostic on failed batches of a locally emitted circuit.

Read stage boundaries from the compiler ledger. Replay each entire reported
batch in order without respawning its simulator or advancing its random seed
between stages. Check the same value and phase failures as the full run.
Physical qubit comparisons include live temporary qubits. A difference at a
boundary alone does not establish that the adjoining stage is defective.
"""
from pathlib import Path
import argparse,sys,tempfile,os,json,gc
import numpy as np
from validate import SALTS,sha
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor/manwithacat-tools/scripts'))
import qhdl_kmb as K
def read(p):return json.loads(Path(p).read_text())
def parts(k,stages):
    cursors={key:0 for key in K.STREAMS[:-1]}
    regs=[(name,[(q,n) for q,n,_ in values]) for name,values in k.registers]
    tags=k.info_tags()
    assert len(tags)==len(stages) and k.counts['angle']==0
    start=0
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
        path=Path(tmp)/'stage.kmb'
        import kickmix as km
        for stage,tag in zip(stages,tags,strict=True):
            assert start==stage['start'] and tag=='hybrid/'+stage['stage']
            stop=stage['stop']
            t=k.op_types[start:stop]
            assert t[0]==K.INFO_TAG and np.count_nonzero(t==K.INFO_TAG)==1
            q=t&48
            count={}
            for num,keys in [(16,('q0',)),(32,('qq0','qq1')),(48,('qqq0','qqq1','qqq2'))]:
                each=int(np.count_nonzero(q==num))
                for key in keys:count[key]=each
            count['b0']=int(np.count_nonzero(t&64))
            count['bc']=int(np.count_nonzero(t&128))
            streams={}
            for key,offset in cursors.items():
                streams[key]=k.stream(key)[offset:offset+count[key]]
                cursors[key]+=count[key]
            K.write_kmb(path,t,streams,tags=[tag.encode()],registers=regs)
            block=km.Circuit.from_file(str(path),format='kmb')
            assert len(block)==stop-start
            yield stage['stage'],block
            del block
            start=stop
        assert start==len(k.op_types)
        assert all(v==len(k.stream(key)) for key,v in cursors.items())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'receipts/stage-trace.json')
    a=p.parse_args()
    assert not a.output.exists()
    d=a.root.resolve()
    sys.path.insert(0,str(a.project.resolve()/'data/official/verifiers'))
    import kickmix as km
    from dqi import verify_submission_dqi as official
    assert sha(official.__file__)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    build=read(d/'stack/lowering.json')
    path=d/build['selected']
    ledger=read(path.with_suffix('.resources.json'))
    checksum=sha(path)
    assert checksum==build['sha256']==ledger['sha256']
    spec=official.ProblemSpecDQI.benchmark_instance()
    tables=official.FieldTables(km.GF2Field(spec.degree))
    prob=official.optimal_dqi_weights(spec.m,spec.max_errors,spec.degree,spec.r)**2
    n=official.DEFAULT_BATCH_SIZE
    assert n==256
    reports=d/'receipts/full'
    data=[]
    for i,salt in enumerate(SALTS):
        row=read(reports/f'engine-{i}.json')
        assert row['circuit_sha256']==checksum and row['salt']==salt and row['verified_shots']==102400
        if row['value_errors']+row['phase_errors']==0:continue
        seeds=np.random.SeedSequence(official._initial_seed(checksum,salt),pool_size=8).generate_state(3200,dtype=np.uint64).reshape(-1,2,4)
        for failure in read(reports/f'failures-{i}.json'):
            batch=failure['batch']
            aseed,sseed=[int.from_bytes(word,'little') for word in seeds[batch]]
            data.append((i,batch,aseed,sseed,failure))
    assert data
    reference=km.Circuit.from_file(str(path),format='kmb')
    q,b,h=official.validate_registers(reference,spec)
    wires=km.array([km.q(i) for i in range(reference.num_qubits)])
    sims=[]
    for i,batch,aseed,sseed,failure in data:
        synd,masks,phases=official.sample_shots(spec,tables,np.random.default_rng(aseed),n,prob)
        sim=km.Simulator(batch_size=n,seed=sseed,counting_operations=True)
        sim.use_same_registers_as(reference)
        pre=official.to_bits(synd,12)
        sim.write_across_shots(km.array(q),pre)
        sim.write_across_shots(km.array(b),official.to_bits(masks,12))
        sims.append((sim,pre,phases,{}))
    del reference
    gc.collect()
    k=K.read(str(path))
    for name,c in parts(k,ledger['stages']):
        for sim,_,_,images in sims:
            sim.do(c)
            images[name]=sim.read_across_shots(wires).copy()
        print('applied',name,len(c),flush=True)
        del c
    report=dict(circuit_sha256=checksum,verifier_sha256=sha(official.__file__),library_sha256=sha(km.__file__),
                sampled_batches=len(data),shots_per_batch=n,rows=[])
    for (i,batch,_,_,failure),(sim,pre,phases,images) in zip(data,sims,strict=True):
        syndrome_diff=np.sum(sim.read_across_shots(km.array(q))^pre,axis=0)
        scratch_diff=np.sum(sim.read_across_shots(h),axis=0)
        bad=(syndrome_diff+scratch_diff)>0
        phase=(sim.read_phase_flipped_across_shots()^phases)
        assert np.flatnonzero(bad).tolist()==failure['value']
        assert np.flatnonzero(phase&~bad).tolist()==failure['phase']
        flagged=bad|phase
        assert not np.all(flagged)
        row=dict(draw=i,salt=SALTS[i],batch=batch,flagged=np.flatnonzero(flagged).tolist(),
                 simultaneous_phase_differences=np.flatnonzero(bad&phase).tolist(),
                 syndrome_bits=syndrome_diff[flagged].tolist(),scratch_bits=scratch_diff[flagged].tolist(),boundaries=[])
        for first,last in [('converter','chien'),('synthesis','converter_return'),('terminal','synthesis_return'),
                           ('extract','terminal_return'),('geometry','extract_return'),('mask_projection','extract_return'),
                           ('registers','mask_restore')]:
            diff=images[first]^images[last]
            count=diff.sum(axis=0)
            clean=count[~flagged]
            row['boundaries'].append(dict(before=first,after=last,failed=count[flagged].tolist(),
                clean_min=int(clean.min()),clean_max=int(clean.max()),clean_nonzero=int(np.count_nonzero(clean)),
                clean_count=len(clean),failed_only_bits=(diff[:,flagged]&~diff[:,~flagged].any(axis=1)[:,None]).sum(axis=0).tolist()))
        report['rows'].append(row)
        print(i,batch,[(entry['after'],entry['failed'],entry['clean_nonzero']) for entry in row['boundaries']],flush=True)
    with a.output.open('x') as out:json.dump(report,out,indent=2)
if __name__=='__main__':main()
