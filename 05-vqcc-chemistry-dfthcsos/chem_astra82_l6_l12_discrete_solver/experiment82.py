# SPDX-License-Identifier: Apache-2.0
from pilot82 import *
from recover82 import recover
import subprocess
def single(x,m,L,its=150,steps=512,prefix='k'):
    t=time.time();name=f'{prefix}_{m}_{L}'
    q,w,info=project(x,m,L,steps)
    print(name,'project',time.time()-t,info['before'],info['after'],info['two_penalty'],flush=True)
    t0=time.time();wf,o,meta=recover(x,q,w,x.o,its=its)
    save('results/'+name+'.json',dict(**reshape_meta(info),fit=meta,project_s=t0-t,refit_s=time.time()-t0,peak=rss()))
    path='tables/'+name+'.npz'
    store_table(path,q,x.e,wf,o)
    print(name,'refit',time.time()-t0,meta,check(),flush=True)
    return path
def readback(names):
    subprocess.run([sys.executable,'-B','-u','score82.py',*names],check=True)
if __name__=='__main__':
    x=inputs()
    for spec in sys.argv[1:]:
        if spec=='all':
            todo=BASELINE
        else:todo=[tuple(map(int,spec.split(',')))]
        for m,L in todo:
            name=f'k_{m}_{L}'
            if not Path('tables/'+name+'.npz').exists():single(x,m,L)
            if not Path('receipts/'+name+'.json').exists():readback(['tables/'+name+'.npz'])
    check()
