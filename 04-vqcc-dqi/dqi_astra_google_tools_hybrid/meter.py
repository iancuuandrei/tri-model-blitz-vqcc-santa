# SPDX-License-Identifier: Apache-2.0
"""Replay full official batches stagewise through the stock Kickmix simulator.
These stage counts are diagnostics. "official" receipts come from validate.py.
"""
from pathlib import Path
import contextlib, io, json, os, sys, time, types
import numpy as np
import kickmix as km
import qhdl_kmb as K
import qhdl_edit as E
from dqi import verify_submission_dqi as V
from validate import sha, ROOT, save, KM

def cut(k,stages):
    src=E.Source(k)
    registers=[(nm,[(isq,i) for isq,i,_ in cs]) for nm,cs in k.registers]
    for r in stages:
        a,z=r['start'],r['stop']
        s,t=src.at(a),src.at(z)
        span={}
        for key in E.U32:
            i='q3' if key.startswith('qqq') else 'q2' if key.startswith('qq') else 'q1' if key=='q0' else key
            span[key]=src.src[key][s[i]:t[i]]
        # Hand off an anonymous buffer. No intermediate segment files.
        with io.BytesIO() as raw:
            # Adapt only qhdl's output destination to a stream. The original
            # simulator, circuit reader, sampler and verifier remain unchanged.
            scope=dict(K.write_kmb.__globals__,open=lambda _path,mode:contextlib.nullcontext(raw))
            write_stream=types.FunctionType(K.write_kmb.__code__,scope,'write_stream',K.write_kmb.__defaults__)
            write_stream(None,k.op_types[a:z],span,tags=src.tags[s['tag']:t['tag']],registers=registers)
            raw.seek(0)
            c=km.Circuit.from_file(raw,format='kmb')
        assert c.operation_statistics().num_toffoli_like==r['static_T']
        print('loaded',r['stage'],len(c),flush=True)
        yield c

def price(circuit,dest,batches,workers):
    assert Path(km.__file__).resolve()==KM.resolve()
    assert 1<=workers<=3 and 1<=batches<=400
    res=json.loads(circuit.with_suffix('.resources.json').read_text())
    import hashlib
    k=K.read(str(circuit))
    ident=hashlib.sha256(k.raw).hexdigest()
    assert ident==res['sha256']
    stages=res['stages']
    pieces=list(cut(k,stages))
    del k
    spec=V.ProblemSpecDQI.benchmark_instance()
    widest=max(pieces,key=lambda piece:piece.num_qubits)
    assert widest.num_qubits==res['Q']
    syn,ms,anc=V.validate_registers(widest,spec)
    sy=km.array(syn)
    masks=km.array(ms)
    tables=V.FieldTables(km.GF2Field(12))
    probs=V.optimal_dqi_weights(spec.m,spec.max_errors,12,spec.r)**2
    pairs=np.random.SeedSequence(V._initial_seed(ident,''),pool_size=8).generate_state(8*400,dtype=np.uint64).reshape(-1,2,4)
    def one(j):
        a,b=[int.from_bytes(v,'little') for v in pairs[j]]
        x,m,p=V.sample_shots(spec,tables,np.random.default_rng(a),256,probs)
        inp=V.to_bits(x,12)
        sim=km.Simulator(batch_size=256,counting_operations=True,debug_print=False,seed=b)
        sim.use_same_registers_as(widest)
        sim.write_across_shots(sy,inp)
        sim.write_across_shots(masks,V.to_bits(m,12))
        counts=[]
        last=0
        for c in pieces:
            sim.do(c)
            now=int(sim.operation_statistics().num_toffoli_like)
            counts.append(now-last)
            last=now
        bad=(sim.read_across_shots(sy)^inp).any(axis=0)|sim.read_across_shots(anc).any(axis=0)
        ph=(sim.read_phase_flipped_across_shots()^p)&~bad
        return [int(bad.sum()),int(ph.sum()),*counts]
    t0=time.monotonic()
    report=np.array(V._run_parallel(one,list(range(batches)),max_workers=workers),dtype=np.int64)
    totals=report.sum(axis=0)
    shots=256*batches
    cost=float(totals[2:].sum())/shots
    for s,aggregate in zip(stages,totals[2:]):
        s['executed_T']=float(aggregate)/shots
        s['charged_sum']=int(aggregate)
        assert s['unconditional_T']<=s['executed_T']<=s['static_T']
    result=dict(tier='Kickmix staged replay',sha256=ident,salt='',shots=shots,
        value_errors=int(totals[0]),phase_errors=int(totals[1]),mean_T=cost,stages=stages,seconds=time.monotonic()-t0)
    if batches==400 and (dest.parent/'official-0.json').exists():
        cert=json.loads((dest.parent/'official-0.json').read_text())
        assert (cert['circuit_sha256'],cert['toffoli_count'],cert['value_errors'],cert['phase_errors'])==(ident,cost,*map(int,totals[:2]))
        result['matches_official']=True
    save(dest,result)
    print(shots,cost,result['value_errors'],result['phase_errors'])
if __name__=='__main__':price(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
