# SPDX-License-Identifier: Apache-2.0
"""Execute the complete serialized decoder on source-conditioned physical inputs."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
official=HERE.parents[1]/'official'/'2026-10-27'
sys.path[:0]=[str(official/'kickmix'),str(official/'verifiers/dqi')]
import kickmix as km
import verify_submission_dqi as verifier


def main():
    p=ArgumentParser()
    p.add_argument('member',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('fixtures',type=Path,nargs='+')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--zero-mask',action='store_true')
    a=p.parse_args()
    start=time.monotonic()
    circuit=km.Circuit.from_file(str(a.member),format='kmb')
    spec=verifier.ProblemSpecDQI.benchmark_instance(num_shots=a.batch)
    qs,bs,anc=(km.array(x) for x in verifier.validate_registers(circuit,spec))
    field=verifier.FieldTables(km.GF2Field(12))
    rng=np.random.default_rng(a.seed)
    cases=[]
    for path in a.fixtures:
        for ln in path.read_text().splitlines():
            ix,w,ray,collision,*data=map(int,ln.split())
            roots,values=data[::2],data[1::2]
            assert w==len(roots)==len(values)
            cases.append((path.name,ix,w,ray,collision,roots,values))
    bins={};bad=[];total_t=0
    for first in range(0,len(cases),a.batch):
        part=cases[first:first+a.batch]
        amount=len(part)
        mb=rng.integers(0,4096,size=(amount,4095),dtype=np.int64)
        if a.zero_mask:mb.fill(0)
        values=np.zeros((amount,70),dtype=np.int64)
        truth=np.zeros(amount,dtype=bool)
        for j,(_,_,w,ray,collision,x,e) in enumerate(part):
            at=field.log[np.asarray(x,dtype=np.int64)]
            amps=np.asarray(e,dtype=np.int64)
            exp=(np.arange(1,71)[:,None]*at[None,:]+field.log[amps][None,:])%4095
            values[j]=np.bitwise_xor.reduce(field.antilog[exp],axis=1)
            truth[j]=sum(int(g).bit_count() for g in amps&mb[j,at])&1
        qbits=verifier.to_bits(values,12);cbits=verifier.to_bits(mb,12)
        sim=km.Simulator(batch_size=amount,debug_print=False,counting_operations=True,seed=int(rng.integers(1,2**62)))
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(qs,qbits);sim.write_across_shots(bs,cbits);sim.do(circuit)
        src=np.any(sim.read_across_shots(qs)!=qbits,axis=0)
        dirty=np.any(sim.read_across_shots(anc),axis=0)
        mask=np.any(sim.read_across_shots(bs)!=cbits,axis=0)
        wrong=sim.read_phase_flipped_across_shots()!=truth
        total_t+=sim.operation_statistics().num_toffoli_like
        for j,(name,i,w,ray,collision,x,e) in enumerate(part):
            value=bool(src[j] or dirty[j]);phase=bool(wrong[j])
            groups=['all','ray_'+str(ray),'weight_'+str(w),f'ray_{ray}_weight_{w}',f'ray_{ray}_overlap_{2 in x}',
                    'regular_full' if w==35 else 'padded','fixture_'+name,'marker_'+str(bool(collision))]
            outcomes=dict(cases=1,wrong_syndrome=int(src[j]),dirty_private=int(dirty[j]),wrong_mask=int(mask[j]),
                          bad_phase_on_valid_data=int(phase and not value),incorrect_phase=int(phase),value_errors=int(value))
            for key in groups:bins.setdefault(key,Counter()).update(outcomes)
            if (phase or value or mask[j]) and len(bad)<128:
                bad.append(dict(fixture=name,index=i,weight=w,ray=ray,original_has_two=2 in x,source=bool(src[j]),dirty=bool(dirty[j]),phase=phase))
    with a.member.open('rb') as f:sha=file_digest(f,'sha256').hexdigest()
    report=dict(member=str(a.member),sha256=sha,num_qubits=circuit.num_qubits,executed_mean_t=total_t/len(cases),seed=a.seed,
                pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-start,bins=bins,examples=bad)
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(a.member,a.seed,len(cases),bins['all'],flush=True)


if __name__=='__main__':
    main()
