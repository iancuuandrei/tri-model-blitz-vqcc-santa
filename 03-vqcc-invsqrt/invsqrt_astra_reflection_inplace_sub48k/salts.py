# SPDX-License-Identifier: Apache-2.0
"""Launch only the original verifier with independent salt values and no seed overrides."""
from pathlib import Path
import math,statistics,subprocess,sys,json,os,time,datetime,hashlib,resource
root=Path(__file__).resolve().parent
os.chdir(root)
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def get(f): return json.loads(Path(f).read_bytes())
def put(f,x): Path(f).write_text(json.dumps(x,indent=2)+'\n')
ver=root.parents[1]/'data/official/verifiers/invsqrt/verify_submission_invsqrt.py'
engine=root.parents[1]/'data/official/kickmix/kickmix.so'
binary=root/'invsqrt.kmb'
d=sha(binary)
v=get('vqk.json')
proof=get('proof.json')
ao=get('qhdl.json')
assert v['status']=='PASS' and v['verified_shots']==3133452 and v['circuit_sha256']==d
assert proof['n']==3133452 and proof['branch_residuals']==proof['bad_outputs']==0
assert ao['n_rows']==3133452 and ao['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
assert ao['child']==sha('invsqrt.kmx')[:12] and ao['parent']==sha('route_control.kmx')[:12]
assert not ao['targets_skipped'] and not ao['uncovered_targets']
assert sha(ver)=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
assert sha(engine)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
out=Path('official')
out.mkdir(exist_ok=True)
cert=[]
for j,salt in enumerate(['reflect-aperture-18b5f75e29d7','reflect-azimuth-7361bd6204c3','reflect-arc-886fb5ac3900']):
    fn=out/f'pass{j}.json'
    meta=out/f'cmd{j}.json'
    log=out/f'stderr{j}.txt'
    cmd=[sys.executable,'-B',str(ver),str(binary),'--n-p','10','--shots-per-x','64','--max-workers','2','--batch-size','5376','--salt',salt]
    if not fn.exists():
        t=time.monotonic()
        info=dict(cmd=cmd,salt=salt,verifier_sha256=sha(ver),engine_sha256=sha(engine),binary_sha256=d,started=datetime.datetime.now(datetime.timezone.utc).isoformat(),as_limit=resource.getrlimit(resource.RLIMIT_AS)[0])
        put(meta,info)
        print('Start',j,salt,info['started'],flush=True)
        with log.open('w') as stream:
            p=subprocess.run(cmd,capture_output=False,stdout=subprocess.PIPE,stderr=stream,text=True)
        info.update(seconds=time.monotonic()-t,exit=p.returncode,peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        put(meta,info)
        if p.returncode:
            print(log.read_text(),p.stdout,flush=True)
            raise RuntimeError('verifier exit '+str(p.returncode))
        assert json.loads(p.stdout)['status']=='PASS'
        fn.write_text(p.stdout)
    rec=get(fn)
    assert rec['circuit_sha256']==sha(binary)==get(meta)['binary_sha256']==d and rec['verified_shots']==200540928 and rec['status']=='PASS'
    assert sha(ver)==get(meta)['verifier_sha256'] and sha(engine)==get(meta)['engine_sha256'] and get(meta)['salt']==salt
    cert.append(dict(salt=salt,**rec))
    put(out/'summary.json',dict(complete=len(cert)==3,shots=sum(x['verified_shots'] for x in cert),mean_score=statistics.mean(x['score'] for x in cert),mean_toffoli=statistics.mean(x['toffoli_count'] for x in cert),results=cert))
    print('PASS',j,salt,rec['score'],get(meta)['seconds'],flush=True)
