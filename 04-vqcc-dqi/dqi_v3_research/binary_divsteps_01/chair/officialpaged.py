# R36b/c. Unchanged Google verification program. Use process-local backing for allocations of at least 768 MiB.
# Modified for DQI 76 on 2026-12-27. See CHANGES76.md and NOTICE.
# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Run the five prescreen draws or the three official draws without modifying either dependency."""
import argparse,os,json,hashlib,statistics,sys,time
from pathlib import Path
from provision import sha
ROOT=Path.cwd().resolve()
SALTS=['', 'council5-55-A','council5-55-B','council5-55-C','council5-55-D']
def save(p,obj):
    tmp=p.with_suffix('.partial')
    assert not p.exists()
    tmp.write_text(json.dumps(obj,indent=2,default=lambda x:x.item())+'\n')
    tmp.replace(p)
def verify(a):
    assert a.kind=='official' and ROOT.name in ('candidate','cmain')
    assert a.threads==2 and len(os.sched_getaffinity(0))==2
    assert Path('/sys/fs/cgroup'+Path('/proc/self/cgroup').read_text().strip().split(':')[-1]+'/memory.max').read_text().strip()=='3221225472'
    official_dir=Path(os.environ['OFFICIAL'])
    ver=official_dir/'verifiers/dqi/verify_submission_dqi.py'
    native=official_dir/'kickmix/kickmix.so'
    assert sha(ver)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert sha(native)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    import kickmix as km
    from dqi import verify_submission_dqi as official
    assert Path(km.__file__).resolve()==native.resolve()
    assert Path(official.__file__).resolve()==ver.resolve()
    p=(ROOT/a.circuit).resolve()
    assert p.is_relative_to(ROOT)
    stat=json.loads(p.with_suffix('.resources.json').read_text())
    digest=sha(p)
    assert digest==stat['sha256'] and stat['Q']==889
    assert stat['Z_POW']==0 and stat['num_bits']<699050 and stat['bytes']==p.stat().st_size
    out=ROOT/'receipts'/digest[:16]
    out.mkdir(exist_ok=True,parents=True)
    # The validators are independent processes. When the peer receipt exists
    # compare all shared claims. The final reconciliation requires both sets.
    spec=official.ProblemSpecDQI.benchmark_instance()
    assert spec.num_shots==102400 and spec.m==4095 and spec.n==70 and spec.degree==12
    engine=a.kind=='engine'
    seeds=SALTS if engine else SALTS[:3]
    task=circuit=None
    summary=[]
    for i,salt in enumerate(seeds):
        name=out/f'{a.kind}-{i}.json'
        if name.exists():
            rpt=json.loads(name.read_text())
        else:
            t0=time.monotonic()
            print('Starting',a.kind,i,repr(salt),digest,flush=True)
            if engine:
                from kickmix_engine.dqi import DQITask
                from kickmix_engine import __version__, kernel_info
                if task is None:
                    task=DQITask(p,verifier_path=str(ver))
                    print(__version__,kernel_info(),flush=True)
                obj=task.verify(salt=salt,threads=a.threads,self_check=2 if not summary else 0)
                rpt=dict(obj,engine=__version__,kernel=kernel_info(),sampler_check=task.self_check_result)
                if rpt['value_errors']+rpt['phase_errors']:
                    rpt['failed_batches']=[dict(index=int(r['index']),value=[int(x) for x in r['val_shots']],phase=[int(x) for x in r['phase_shots']]) for r in task.per_batch if len(r['val_shots']) or len(r['phase_shots'])]
            else:
                import subprocess
                command=[sys.executable,'-B',str(ver),str(p),'--format','kmb','--max-workers','2','--salt',salt]
                print('Google verifier',command,flush=True)
                assert os.environ['CUDA_VISIBLE_DEVICES']==''
                env=dict(os.environ)
                assert not env.get('LD_PRELOAD')
                env['LD_PRELOAD']=str(ROOT/'tmp/large_new36.so')+':'+str(ROOT/'tmp/large_heap36.so')
                completed=subprocess.run(command,stdout=subprocess.PIPE,text=True,env=env)
                print(completed.stdout,flush=True)
                completed.check_returncode()
                rpt=json.loads(completed.stdout)
                rpt['command']=command
            rpt.update(salt=salt,seconds=time.monotonic()-t0,workers=a.threads,verifier_sha256=sha(ver),kickmix_sha256=sha(native))
            save(name,rpt)
        assert rpt['salt']==salt and rpt['circuit_sha256']==digest and rpt['workers']==2
        assert rpt['verified_shots']==102400 and rpt['num_qubits']==889
        assert rpt['max_toffoli_count']==stat['static_T']
        k=rpt['value_errors']+rpt['phase_errors']
        rep=official.repetition_overhead(official.clopper_pearson_upper_bound(k,102400,log2_delta=official.DEFAULT_LOG2_DELTA))
        assert abs(rpt['repetition_factor']-rep)<1e-14
        keys='circuit_sha256 status num_qubits salt verified_shots value_errors phase_errors toffoli_count max_toffoli_count score'.split()
        match=out/f'{"official" if engine else "engine"}-{i}.json'
        if match.exists():
            other=json.loads(match.read_text())
            for key in keys:assert other[key]==rpt[key],(key,other[key],rpt[key])
        row={key:rpt[key] for key in keys}
        print(row,flush=True);summary.append(row)
    result=dict(draws=summary,mean_T=statistics.mean(r['toffoli_count'] for r in summary),mean_score=statistics.mean(r['score'] for r in summary))
    for k in ('verified_shots','value_errors','phase_errors'):result[k]=sum(r[k] for r in summary)
    (out/(a.kind+'.json')).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('kind',choices=['engine','official'])
    ap.add_argument('circuit')
    ap.add_argument('--threads',type=int,required=True,choices=[2])
    verify(ap.parse_args())
