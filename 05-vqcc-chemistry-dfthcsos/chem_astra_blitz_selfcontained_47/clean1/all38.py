# SPDX-License-Identifier: Apache-2.0
"""Re-solve all 3+8 loaders on the changed table, including their pivots.
Each worker's working directory contains source and data only before search.
"""
from pathlib import Path
import os,subprocess,sys,shutil,json
from concurrent.futures import ThreadPoolExecutor
def worker(a):
    data,root,k=a
    d=root/f'w{k}';d.mkdir(parents=True,exist_ok=True)
    (d/'inherited').mkdir(exist_ok=True)
    for f in 'relation.exe cuts.so libfinish.so libnarrow.so libpad.so subalgebra.so'.split():shutil.copyfile(f,d/f)
    shutil.copyfile(data,d/'inherited/guarded.npz')
    script=Path('solve143.py').resolve()
    for attempt in range(5):
        with (d/f'log{attempt}.txt').open('w') as log:
            r=subprocess.run([sys.executable,'-u',str(script),'stage','4',str(k)],cwd=d,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'ALTERNATIVE':str(attempt)})
        report=d/'stage'/f'report{k}.json'
        if r.returncode==0 and report.exists() and json.loads(report.read_text())['high']==143:break
    else:raise ValueError(('failed',k))
    for f in (report,d/'stage'/f'angle_k_{k}.plan'):shutil.copyfile(f,root/f.name)
    print('OK',k,json.loads(report.read_text())['ccx'],attempt,flush=True)
if __name__=='__main__':
    dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as p:list(p.map(worker,[(sys.argv[1],dest,k) for k in [1,5,7,11,0]]))
