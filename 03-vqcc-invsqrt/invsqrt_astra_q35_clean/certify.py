#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the unmodified competition verifier on the generated circuit and retain full reports."""
import argparse,os,sys,subprocess,json,time,statistics
from pathlib import Path
from generator import ROOT,PROJECT,ENGINE_SHA,VERIFIER_SHA,sha,check

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workspace',default='.')
    args=parser.parse_args()
    work=(ROOT/args.workspace).resolve()
    check(work.is_relative_to(ROOT),'workspace outside project')
    cpus=sorted(os.sched_getaffinity(0))
    check(1<=len(cpus)<=3,'use taskset to assign one to three CPUs')
    folder=work/'output'
    circuit=folder/'invsqrt.kmb'
    digest=sha(circuit)
    meta=json.loads((folder/'build.json').read_text())
    check(meta['kmb_sha256']==digest,'candidate changed')
    evidence=work/'analysis'
    parent=(ROOT/'build/v155' if work==ROOT else work/'v155')
    s=json.loads((evidence/'alloutcome.json').read_text())
    check(s['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and s['n_rows']==3133452 and
          s['child']==sha(circuit.with_suffix('.kmx'))[:12] and s['parent']==sha(parent/'invsqrt.kmx')[:12] and
          not s['targets_skipped'] and not s['uncovered_targets'],
          'all-outcome prescreen missing or failed')
    v=json.loads((evidence/'vqk-reduced.json').read_text())
    check(v['status']=='PASS' and v['verified_shots']==3133452 and v['circuit_sha256']==digest,'vqk prescreen failed')
    official=Path(os.environ.get('VQCC_OFFICIAL',PROJECT/'data/official')).resolve()
    engine=official/'kickmix/kickmix.so'
    verifier=official/'verifiers/invsqrt/verify_submission_invsqrt.py'
    check(sha(engine)==ENGINE_SHA and sha(verifier)==VERIFIER_SHA,'verifier or runtime has changed')
    logs=folder/'official'
    logs.mkdir(exist_ok=True)
    (work/'tmp').mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(engine.parent),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MKL_NUM_THREADS='1',
             TMPDIR=str(work/'tmp'),TMP=str(work/'tmp'),TEMP=str(work/'tmp'))
    env.pop('PYTHONHOME',None)
    which=subprocess.check_output([sys.executable,'-B','-c','import kickmix;print(kickmix.__file__)'],
                                  cwd=ROOT,env=env,text=True).strip()
    check(Path(which).resolve()==engine,'wrong competition runtime')
    summary=dict(circuit_sha256=digest,verifier=str(verifier),verifier_sha256=sha(verifier),engine=str(engine),
                 engine_sha256=sha(engine),workers=len(cpus),cpu_affinity=cpus,runs=[])
    for idx,salt in enumerate(['','1','astra-2026-12-25']):
        p=logs/f'verify_{idx}.json'
        cmd=[sys.executable,'-B',str(verifier),str(circuit),'--n-p','10','--shots-per-x','64','--max-workers',str(len(cpus))]
        if salt:cmd+=['--salt',salt]
        started=time.time()
        print('start',time.strftime('%F %T'),'salt',repr(salt),'digest',digest,flush=True)
        if not p.exists():
            r=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True)
            (logs/f'verify_{idx}.stderr').write_text(r.stderr)
            if r.returncode:
                (logs/f'verify_{idx}.error').write_text(r.stdout)
                raise RuntimeError((r.returncode,r.stdout[-1800:],r.stderr[-1800:]))
            rec=json.loads(r.stdout)
            p.write_text(r.stdout)
            (logs/f'command_{idx}.json').write_text(json.dumps(dict(salt=salt,argv=cmd,elapsed_seconds=time.time()-started),indent=2))
        rec=json.loads(p.read_text())
        info=json.loads((logs/f'command_{idx}.json').read_text())
        check(info['salt']==salt and rec['status']=='PASS' and rec['circuit_sha256']==digest and
              rec['verified_shots']==200540928,'incomplete report or wrong circuit')
        check(sha(engine)==ENGINE_SHA and sha(verifier)==VERIFIER_SHA and sha(circuit)==digest,'file drift')
        print('PASS',idx,rec['score'],rec['verified_shots'],flush=True)
        summary['runs'].append(dict(salt=salt,**rec))
        scores=[v['score'] for v in summary['runs']]
        summary.update(mean=statistics.mean(scores),worst=max(scores),total_shots=sum(r['verified_shots'] for r in summary['runs']),
                       complete=len(scores)==3,beats_62994=len(scores)==3 and max(scores)<62994,
                       beats_58597_44=len(scores)==3 and max(scores)<58597.44)
        (logs/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
