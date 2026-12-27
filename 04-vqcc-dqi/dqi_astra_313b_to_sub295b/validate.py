# SPDX-License-Identifier: Apache-2.0
"""Run the independently installed kickmix-engine and the unchanged competition verifier.
All salts are predeclared. No verifier file, sampler or scoring function is patched.
"""
import argparse, gc, hashlib, json, os, statistics, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
VER=PROJECT/'data/official/verifiers/dqi/verify_submission_dqi.py'
KM=PROJECT/'data/official/kickmix/kickmix.so'
SALTS=['','lift-proof-A','lift-proof-B','lift-holdout-C','lift-holdout-D','lift-holdout-E','lift-holdout-F','lift-holdout-G']
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2,default=lambda v:v.item())
def emit(what,data):
    print(what,{key:data.get(key) for key in ['status','num_qubits','verified_shots','value_errors','phase_errors','toffoli_count','score','circuit_sha256']},flush=True)
def main(a):
    t0=time.monotonic()
    path=a.circuit.resolve()
    d=a.dest.resolve()
    assert d.is_relative_to(ROOT) and path.is_relative_to(ROOT)
    d.mkdir(exist_ok=True,parents=True)
    assert 1<=a.threads<=3
    assert sha(VER)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert sha(KM)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    import kickmix as km
    from dqi import verify_submission_dqi as official
    assert Path(km.__file__).resolve()==KM.resolve()
    assert Path(official.__file__).resolve()==VER.resolve()
    identity=sha(path)
    print('checking',path,identity,flush=True)
    if a.action in ('smoke','sweep','both'):
        from kickmix_engine.dqi import DQITask
        from kickmix_engine import __version__, kernel_info
        import dqi_fast_rank as rank
        print('engine',__version__,kernel_info(),flush=True)
        task=DQITask(path,verifier_path=str(VER))
        reps=[]
        for i,salt in enumerate(SALTS[:a.count] if a.action!='smoke' else ['']):
            if a.action=='smoke':
                task=DQITask(path,verifier_path=str(VER),num_shots=4096)
            report=d/('smoke.json' if a.action=='smoke' else f'engine-{i}.json')
            if report.exists():
                prev=json.loads(report.read_text())
                assert prev['circuit_sha256']==identity and prev['salt']==salt
                reps.append(prev)
                continue
            result=task.verify(salt=salt,threads=a.threads,self_check=2 if i==0 else 0)
            assert result['circuit_sha256']==identity
            errs=result['value_errors']+result['phase_errors']
            if a.action!='smoke':
                assert abs(result['repetition_factor']-rank.r_of_k(errs,official))<1e-14
            failures=[dict(batch=int(v['index']),value=v['val_shots'],phase=v['phase_shots']) for v in task.per_batch if v['val'] or v['phase']]
            result.update(salt=salt,tier='Rust prescreen',engine=__version__,kernel=kernel_info(),sampler_check=task.self_check_result,failures=failures,
                          seconds=round(time.monotonic()-t0,2))
            emit('engine'+str(i),result)
            save(d/('smoke.json' if a.action=='smoke' else f'engine-{i}.json'),result)
            reps.append(result)
            assert errs<12, 'unexpected failure rate, inspect receipt before continuing'
        if a.action!='smoke':
            count=sum(r['verified_shots'] for r in reps)
            errors=sum(r['value_errors']+r['phase_errors'] for r in reps)
            if not (d/'sweep.json').exists():save(d/'sweep.json',dict(tier='Rust prescreen',salts=SALTS[:a.count],shots=count,errors=errors,observed_rate=errors/count,
                   upper95=official.clopper_pearson_upper_bound(errors,count,log2_delta=-4.321928094887363),
                   mean_cost=statistics.mean(r['score'] for r in reps),mean_T=statistics.mean(r['toffoli_count'] for r in reps),
                   sha256=identity))
            if not (d/'paired.json').exists():
                anchor='4db1326aa5fa405006501cb271f97c58f5c6c5f5436e150df41170d74b9493a2'
                result=task.verify(seed=official._initial_seed(anchor,''),threads=a.threads,self_check=2)
                failures=[int(v['index'])*256+int(j) for v in task.per_batch for j in v['val_shots']+v['phase_shots']]
                save(d/'paired.json',dict(tier='diagnostic replay, non-scoring',anchor=anchor,sha256=identity,
                     shots=result['verified_shots'],value_errors=result['value_errors'],phase_errors=result['phase_errors'],
                     prior_bad_index=11900,prior_bad_passed=11900 not in failures,failures=failures,mean_T=result['toffoli_count']))
                print('replay',failures,'shared input passed',11900 not in failures,flush=True)
        del task
        gc.collect()
    if a.action in ('official','both'):
        circuit=km.Circuit.from_file(str(path),format='kmb')
        spec=official.ProblemSpecDQI.benchmark_instance()
        assert spec.num_shots==102400 and spec.m==4095 and spec.n==70 and spec.degree==12
        reports=[]
        for i in a.draws:
            salt=SALTS[i]
            filename=d/f'official-{i}.json'
            if filename.exists():
                rpt=json.loads(filename.read_text())
                assert rpt['circuit_sha256']==identity
            else:
                rpt=official.verify(circuit,spec,salt=salt,max_workers=a.threads)
            emit('official'+str(i),rpt)
            assert rpt['circuit_sha256']==identity
            assert rpt['verified_shots']==102400
            if not filename.exists():save(filename,rpt)
            control=d/f'engine-{i}.json'
            if control.exists():
                alt=json.loads(control.read_text())
                for key in ('circuit_sha256','value_errors','phase_errors','toffoli_count','score','max_toffoli_count','num_qubits','verified_shots'):
                    assert alt[key]==rpt[key],(key,alt[key],rpt[key])
            reports.append(dict(salt=salt,draw=i,seconds=round(time.monotonic()-t0,2),status=rpt['status'],errors=rpt['value_errors']+rpt['phase_errors']))
        save(d/('verifier-run-'+'-'.join(map(str,a.draws))+'.json'),dict(verifier=str(VER),verifier_sha256=sha(VER),kickmix=str(KM),kickmix_sha256=sha(KM),circuit_sha256=identity,workers=a.threads,draws=reports))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['smoke','sweep','official','both'])
    ap.add_argument('circuit',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--count',type=int,default=5,choices=range(5,9))
    ap.add_argument('--draws',nargs='+',type=int,default=[0,1,2],choices=[0,1,2])
    main(ap.parse_args())
