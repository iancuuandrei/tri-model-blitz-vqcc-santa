# SPDX-License-Identifier: Apache-2.0
"""Parallelize the identical per-loader #140 searches. The full CLI still verifies every loader."""
import guard140 as guard
from pathlib import Path
import os,json,sys,subprocess,time
import concurrent.futures
ROOT=guard.WORK_DIR
def launch(task):
    name,k=task
    root=ROOT/'compiled'/name
    log=ROOT/'logs'/f'search_{name}_{k}.log'
    if (root/f'angle_k_{k}.kmb').exists():return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    with log.open('wb') as fp:
        proc=subprocess.run([sys.executable,'-B','-u','single142.py',name,str(k)],stdout=fp,stderr=fp,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
    print(name,k,proc.returncode,flush=True)
    if proc.returncode:return
    cache=ROOT/'parallel'/name/str(k)
    a=cache/f'angle_k_{k}.kmb'
    b=cache/f'loader_{k}_search.json'
    root.mkdir(exist_ok=True,parents=True)
    # Windows rename is atomic and refuses to replace an already emitted result.
    for file in (a,b):
        tmp=file.with_suffix('.copy')
        tmp.write_bytes(file.read_bytes())
        try:tmp.rename(root/file.name)
        except FileExistsError:tmp.unlink()
if __name__=='__main__':
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    names=json.loads((ROOT/'receipts'/'selected.json').read_text(encoding="utf-8-sig"))
    todo=[(names[0],k) for k in (3,4,5,6,7,8,9,10,11,12,13,14,2)]+[(names[1],k) for k in range(15)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(launch,todo))


