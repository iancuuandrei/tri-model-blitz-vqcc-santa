# SPDX-License-Identifier: Apache-2.0
"""Native Windows kickmix-engine prescreen. This is not official verification."""
from pathlib import Path
import sys,os,types,subprocess,json,time
from gen_inputs import GF2Field
from validate import sha,SALTS,VER,ROOT
os.environ['KICKMIX_ENGINE_CACHE']=str(ROOT/'tmp/cache')
os.environ['RAYON_NUM_THREADS']='2'
def dump(dst,v):
    dst.write_text(json.dumps(v,indent=2,default=lambda x:x.item())+'\n')
def main(path,d):
    d.mkdir(exist_ok=True,parents=True)
    identity=json.loads(path.with_suffix('.resources.json').read_text())['sha256']
    assert sha(VER)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert sha(path)==identity
    print('sha256',identity,flush=True)
    km=types.ModuleType('kickmix')
    km.GF2Field=GF2Field
    sys.modules['kickmix']=km
    import kickmix_engine as eng
    from kickmix_engine.dqi import DQITask
    print('engine',eng.__version__,eng.kernel_info()['kernel'],flush=True)
    t0=time.monotonic()
    task=DQITask(path,verifier_path=str(VER))
    reports=[]
    for i,salt in enumerate(SALTS):
        r=task.verify(salt=salt,threads=2,self_check=2)
        assert r['circuit_sha256']==identity and r['verified_shots']==102400
        r.update(salt=salt,engine=eng.__version__,kernel=eng.kernel_info(),tier='Windows Rust prescreen',sampler_check=task.self_check_result,seconds_total=time.monotonic()-t0)
        dump(d/f'engine-{i}.json',r)
        print(i,[(k,r[k]) for k in ['score','toffoli_count','value_errors','phase_errors','seconds_total']],flush=True)
        reports.append(r)
    dump(d/'sweep.json',dict(sha256=identity,salts=SALTS,shots=sum(r['verified_shots'] for r in reports),errors=sum(r['value_errors']+r['phase_errors'] for r in reports),mean_T=sum(r['toffoli_count'] for r in reports)/3,mean_cost=sum(r['score'] for r in reports)/3))
if __name__=='__main__':main(*[Path(x).resolve() for x in sys.argv[1:]])
