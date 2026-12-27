# SPDX-License-Identifier: Apache-2.0
"""Search over prefix sizes and nested bank subalgebras, followed by the mixed cache."""
from narrow import narrow
from support38 import build
from archive import dump
from pathlib import Path
import shutil,json,sys,os
from keeper import test
from realize import realize
def search(src,target,k,g,skip,early,seed,runs):
    k,g,skip,early,seed,runs=map(int,[k,g,skip,early,seed,runs])
    src=Path(src).resolve();target=Path(target).resolve();target.mkdir(exist_ok=True)
    for f in [f'paired{k}.json','factor.npz']:
        shutil.copyfile(src/f,target/f)
    for f in 'keeper.dll subalgebra.so libnarrow.so'.split():shutil.copyfile(f,target/f)
    os.chdir(target);os.environ['USE_PAD']='0'
    info=json.loads(Path(f'paired{k}.json').read_text())[1]
    for i in range(runs):
        p=build(k,g,1000,1300,seed+i)
        if not p:continue
        row=json.loads(p.read_text());row[2].update(phi=info['phi'],checks=info['checks']);dump(p,row)
        f=narrow(p,skip,early,913+i,1600000)
        if f:
            test(target,k)
            if (target/'keeper.json').exists():
                realize(target);return
    print('No completed schedule in budget',flush=True)
if __name__=='__main__':search(*sys.argv[1:])