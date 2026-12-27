# SPDX-License-Identifier: Apache-2.0
"""Run the independently installed kickmix-engine and the unchanged competition verifier.
All salts are predeclared. No verifier file, sampler or scoring function is patched.
"""
import argparse, gc, hashlib, json, os, statistics, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
HOST=Path(os.getenv('VQCC_OFFICIAL',PROJECT/'data/official')).resolve()
VER=HOST/'verifiers/dqi/verify_submission_dqi.py'
KM=HOST/'kickmix/kickmix.so'
SALTS=['','fusion-proof-A','fusion-proof-B','polarized-D','polarized-E']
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
    assert a.threads==2
    assert sha(VER)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert sha(KM)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    import kickmix as km
    from dqi import verify_submission_dqi as official
    assert Path(km.__file__).resolve()==KM.resolve()
    assert Path(official.__file__).resolve()==VER.resolve()
    record=path.with_suffix('.resources.json')
    # Native Rust and official verifier independently compute this hash again.
    identity=json.loads(record.read_text())['sha256'] if record.exists() else sha(path)
    print('checking',path,identity,flush=True)
    if a.action in ('smoke','sweep','both'):
        from kickmix_engine.dqi import DQITask
        from kickmix_engine import __version__, kernel_info

        print('engine',__version__,kernel_info(),flush=True)
        task=DQITask(path,verifier_path=str(VER))
        reps=[]
        for i,salt in enumerate(SALTS if a.action!='smoke' else ['']):
            if a.action=='smoke':
                task=DQITask(path,verifier_path=str(VER),num_shots=4096)
            result=task.verify(salt=salt,threads=a.threads,self_check=2 if i==0 else 0)
            assert result['circuit_sha256']==identity
            errs=result['value_errors']+result['phase_errors']
            if a.action!='smoke':
                assert abs(result['repetition_factor']-official.repetition_overhead(official.clopper_pearson_upper_bound(errs,102400)))<1e-14
            result.update(salt=salt,tier='Rust prescreen',engine=__version__,kernel=kernel_info(),sampler_check=task.self_check_result,
                          seconds=round(time.monotonic()-t0,2))
            emit('engine'+str(i),result)
            save(d/('smoke.json' if a.action=='smoke' else f'engine-{i}.json'),result)
            reps.append(result)
            if errs:
                failures=[dict(batch=int(r['index']),value=[int(x) for x in r['val_shots']],phase=[int(x) for x in r['phase_shots']]) for r in task.per_batch if len(r['val_shots']) or len(r['phase_shots'])]
                save(d/f'failures-{i}.json',failures)
                if a.strict_default and i==0:
                    print('Default exceeds strict zero-failure admission gate', flush=True)
                    return
        if a.action!='smoke':
            count=sum(r['verified_shots'] for r in reps)
            errors=sum(r['value_errors']+r['phase_errors'] for r in reps)
            save(d/'sweep.json',dict(tier='Rust prescreen',salts=SALTS,shots=count,errors=errors,observed_rate=errors/count,
                   upper95=official.clopper_pearson_upper_bound(errors,count,log2_delta=-4.321928094887363),
                   mean_cost=statistics.mean(r['score'] for r in reps),mean_T=statistics.mean(r['toffoli_count'] for r in reps),
                   sha256=identity))
        del task
        gc.collect()
    if a.action=='both' and (reps[0]['value_errors'] or reps[0]['phase_errors']):
        print('Default draw failed strict gate. Retain the prescreen, try next source variant.',flush=True)
        return
    if a.action in ('official','both'):
        circuit=km.Circuit.from_file(str(path),format='kmb')
        spec=official.ProblemSpecDQI.benchmark_instance()
        assert spec.num_shots==102400 and spec.m==4095 and spec.n==70 and spec.degree==12
        reports=[]
        for i in a.draws:
            salt=SALTS[i]
            rpt=official.verify(circuit,spec,salt=salt,max_workers=a.threads)
            emit('official'+str(i),rpt)
            assert rpt['circuit_sha256']==identity
            assert rpt['verified_shots']==102400
            save(d/f'official-{i}.json',rpt)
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
    ap.add_argument('--strict-default',action='store_true')
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--draws',nargs='+',type=int,default=[0,1,2],choices=[0,1,2])
    main(ap.parse_args())
