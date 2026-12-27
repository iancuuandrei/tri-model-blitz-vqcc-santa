# SPDX-License-Identifier: Apache-2.0
"""Run the pinned official verifier, no CLI overrides for the domain, target or RNG seed."""
import json,os,statistics,subprocess,sys,time,argparse
from pathlib import Path
from generator import ROOT,sha,ENGINE_SHA,VERIFIER_SHA
from datetime import datetime,timezone

def run(root,m,workers=3,batch=5376,only=None):
    work=(ROOT/root/f'm{m}').resolve()
    assert work.is_relative_to(ROOT)
    official=Path(os.environ['VQCC_OFFICIAL'])
    engine=official/'kickmix/kickmix.so'
    verifier=official/'verifiers/invsqrt/verify_submission_invsqrt.py'
    path=work/'invsqrt.kmb'
    digest=sha(path)
    assert digest==json.loads((work/'build.json').read_text())['kmb_sha256']
    assert digest==sha(ROOT/'rebuild'/f'm{m}'/'invsqrt.kmb')
    assert sha(engine)==ENGINE_SHA and sha(verifier)==VERIFIER_SHA
    cpu=sorted(os.sched_getaffinity(0))[:workers]
    assert 1<=workers<=3 and len(cpu)==workers
    os.sched_setaffinity(0,cpu)
    dest=work/'official'
    dest.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(engine.parent),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MKL_NUM_THREADS='1',
             TMPDIR=str(ROOT/'tmp'),TMP=str(ROOT/'tmp'),TEMP=str(ROOT/'tmp'))
    env.pop('PYTHONHOME',None)
    exe=sys.executable
    location=subprocess.check_output([exe,'-B','-c','import kickmix;print(kickmix.__file__)'],env=env,text=True,cwd=ROOT)
    assert Path(location.strip()).resolve()==engine.resolve()
    results=[]
    for i,salt in enumerate(('astra-delta-one','astra-delta-two','astra-delta-three')):
        if only is not None and only!=i:continue
        cmd=[exe,'-B',str(verifier),str(path),'--n-p','10','--shots-per-x','64','--max-workers',str(workers),'--batch-size',str(batch),'--salt',salt]
        p=dest/f'verify_{i}.json'
        receipt=dest/f'command_{i}.json'
        if not p.exists():
            started=time.time()
            meta=dict(salt=salt,cmd=cmd,started=datetime.now(timezone.utc).isoformat(),cpus=cpu,
                      engine_sha256=ENGINE_SHA,verifier_sha256=VERIFIER_SHA,circuit_sha256=digest)
            receipt.write_text(json.dumps(meta,indent=2))
            print('Starting',m,salt,meta['started'],digest,flush=True)
            r=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True)
            meta.update(returncode=r.returncode,elapsed=time.time()-started)
            receipt.write_text(json.dumps(meta,indent=2))
            (dest/f'verify_{i}.stderr').write_text(r.stderr)
            if r.returncode:
                (dest/f'verify_{i}.error').write_text(r.stdout)
                raise RuntimeError((r.returncode,r.stdout[-1800:],r.stderr[-1800:]))
            rec=json.loads(r.stdout)
            p.write_text(r.stdout)
        meta=json.loads(receipt.read_text())
        rec=json.loads(p.read_text())
        assert meta['salt']==salt and rec['verified_shots']==200540928 and rec['status']=='PASS'
        assert rec['circuit_sha256']==sha(path)==digest and rec['num_qubits']==29+m
        assert sha(engine)==ENGINE_SHA and sha(verifier)==VERIFIER_SHA
        results.append(dict(salt=salt,**rec))
        avg=statistics.mean(r['score'] for r in results)
        maximum=max(r['score'] for r in results)
        summary=dict(complete=len(results)==3,circuit_sha256=digest,score_mean=avg,score_max=maximum,
                     mean_toffoli=statistics.mean(r['toffoli_count'] for r in results),
                     total_shots=sum(r['verified_shots'] for r in results),beats_58597_44=len(results)==3 and maximum<58597.44,
                     beats_62994=len(results)==3 and maximum<62994,results=results)
        if only is None:(dest/'summary.json').write_text(json.dumps(summary,indent=2))
        print('PASS',m,salt,rec['score'],meta['elapsed'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',default='output')
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--m',nargs='+',type=int,choices=(6,5),default=[6,5])
    ap.add_argument('--batch-size',type=int,default=5376)
    ap.add_argument('--only',type=int,choices=(0,1,2),help='Produce a single salt receipt without updating the aggregate.')
    a=ap.parse_args()
    for m in a.m:run(a.folder,m,a.workers,a.batch_size,a.only)
