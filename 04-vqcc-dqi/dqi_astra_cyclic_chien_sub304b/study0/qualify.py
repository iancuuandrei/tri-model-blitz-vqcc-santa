# SPDX-License-Identifier: Apache-2.0
"""Launch two-worker validation serially. Stream the immutable binary to each WSL scope."""
from pathlib import Path
import json,sys,os,argparse,subprocess,shutil,time
from provision import sha
here=Path(__file__).resolve().parent
def linux(p):
    p=Path(p).resolve()
    assert p.drive and p.drive[1]==':'
    return '/mnt/'+p.drive[0].lower()+p.as_posix()[2:]
def main(a):
    assert a.threads==2
    path=here/json.loads((here/'stack/lowering.json').read_text())['selected']
    ledger=json.loads(path.with_suffix('.resources.json').read_text())
    assert sha(path)==ledger['sha256']
    env=dict(os.environ)
    env.update(WSLENV='OFFICIAL/u:PY/u:CPUS/u:DQI_STDIN/u',PY=a.wsl_python,OFFICIAL=linux(a.official),CPUS=a.cpus,DQI_STDIN='1')
    for kind in (['official','engine'] if a.action=='both' else [a.action]):
        log=here/'receipts'/f'{kind}-{time.time_ns()}.log'
        print('Start',kind,ledger['sha256'],log,flush=True)
        with log.open('xb') as out, path.open('rb') as f:
            p=subprocess.Popen(['wsl.exe','-e','bash','scope.sh','bash','verify.sh',kind],stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,cwd=here,env=env)
            try:
                with p.stdin:shutil.copyfileobj(f,p.stdin,1<<20)
            except BrokenPipeError:pass
            rc=p.wait()
        print(log.read_text(encoding='utf-8',errors='replace')[-2400:],flush=True)
        if rc:raise SystemExit(rc)
        assert (here/'receipts'/ledger['sha256'][:16]/(kind+'.json')).exists()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,required=True,choices=[2])
    ap.add_argument('--action',choices=['engine','official','both'],default='both')
    ap.add_argument('--official',type=Path,required=True)
    ap.add_argument('--wsl-python',required=True)
    ap.add_argument('--cpus',default='22,23')
    main(ap.parse_args())
