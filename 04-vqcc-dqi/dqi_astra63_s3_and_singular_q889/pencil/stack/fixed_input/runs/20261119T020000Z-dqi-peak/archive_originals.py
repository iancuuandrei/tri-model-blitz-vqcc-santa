# SPDX-License-Identifier: Apache-2.0
"""Grade an official draw row by row and retain exact supports of the failed rows."""
import argparse,hashlib,json,multiprocessing,os,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
OFF=HERE.parents[1]/'official/2026-10-27'
sys.path[:0]=[str(OFF/'kickmix'),str(OFF/'verifiers/dqi')]
import kickmix as km
import verify_submission_dqi as V


def worker(index):
    data_seed,sim_seed=[int.from_bytes(x,'little') for x in seeds[index]];g=np.random.default_rng(data_seed)
    S,mask,truth=V.sample_shots(spec,tables,g,bs,weights)
    b=V.to_bits(S,12);s=km.Simulator(batch_size=bs,debug_print=False,counting_operations=True,seed=sim_seed);s.use_same_registers_as(circuit);s.write_across_shots(Q,b);s.write_across_shots(B,V.to_bits(mask,12));s.do(circuit)
    src=(s.read_across_shots(Q)!=b).any(axis=0);junk=s.read_across_shots(A).any(axis=0);sgn=s.read_phase_flipped_across_shots()^truth;bad=src|junk|sgn;fail=[]
    if bad.any():
        g=np.random.default_rng(data_seed);degree=g.choice(len(weights),size=bs,p=weights);g.integers(0,4095,size=(bs,spec.m),endpoint=True,dtype=np.int64)
        for k in np.flatnonzero(degree):
            w=int(degree[k]);loc=g.choice(spec.m,size=w,replace=False);amps=g.integers(1,4095,size=w,endpoint=True,dtype=np.int64)
            if bad[k]:fail.append(dict(index=index*bs+int(k),weight=w,roots=list(map(int,tables.antilog[loc])),amplitudes=list(map(int,amps)),syndrome=bool(src[k]),dirty=bool(junk[k]),wrong_phase=bool(sgn[k])))
    return s.operation_statistics().num_toffoli_like,fail


def main():
    global spec,tables,weights,seeds,bs,circuit,Q,B,A
    p=argparse.ArgumentParser();p.add_argument('member',type=Path);p.add_argument('out',type=Path);z=p.add_mutually_exclusive_group(required=True);z.add_argument('--seed',type=int);z.add_argument('--salt');p.add_argument('--workers',type=int,default=4);p.add_argument('--shots',type=int,default=102400);args=p.parse_args();st=time.monotonic();circuit=km.Circuit.from_file(str(args.member),format='kmb');sha=V._circuit_sha256(circuit);seed=args.seed if args.seed is not None else V._initial_seed(sha,args.salt);spec=V.ProblemSpecDQI.benchmark_instance(num_shots=args.shots);bs=V.DEFAULT_BATCH_SIZE;assert args.shots%bs==0;tables=V.FieldTables(km.GF2Field(12));weights=V.optimal_dqi_weights(spec.m,spec.max_errors,12,spec.r)**2;Q,B,A=map(km.array,V.validate_registers(circuit,spec));count=args.shots//bs;seeds=np.random.SeedSequence(seed,pool_size=8).generate_state(8*count,dtype=np.uint64).reshape(-1,2,4)
    total=0;errs=[];rows=0
    with multiprocessing.get_context('fork').Pool(args.workers) as pool:
        for cost,fail in pool.imap_unordered(worker,range(count),chunksize=1):
            total+=cost;rows+=bs;errs.extend(fail)
            if fail:print('failed originals',rows,fail,flush=True)
            if rows%(16*bs)==0 or fail:
                partial=args.out.with_suffix('.progress.json');temp=partial.with_suffix('.tmp');temp.write_text(json.dumps(dict(completed=rows,errors=errs,mean_t=total/rows))+'\n');temp.replace(partial)
    errs.sort(key=lambda x:x['index']);report=dict(member=str(args.member),sha256=sha,seed=seed,salt=args.salt,shots=args.shots,workers=args.workers,affinity=sorted(os.sched_getaffinity(0)),mean_t=total/rows,value_errors=sum(e['syndrome']or e['dirty']for e in errs),phase_errors=sum(e['wrong_phase']and not(e['syndrome']or e['dirty']) for e in errs),errors=errs,seconds=time.monotonic()-st)
    rate=V.clopper_pearson_upper_bound(report['value_errors']+report['phase_errors'],args.shots,log2_delta=-128)
    factor=V.repetition_overhead(rate);report.update(num_qubits=circuit.num_qubits,effective_error_rate=rate,repetition_factor=factor,official_dqi_cost=factor*circuit.num_qubits**2*report['mean_t'])
    args.out.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='errors'},flush=True)
if __name__=='__main__':main()
