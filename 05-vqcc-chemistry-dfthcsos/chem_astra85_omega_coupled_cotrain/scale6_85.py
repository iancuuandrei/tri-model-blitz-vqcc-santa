# SPDX-License-Identifier: Apache-2.0
"""L6 rescue and coupled scaling. Same selected terminal order within a shape."""
from terminal85 import *
from emit85 import make


def compute(c,n,m):
    x=load(c)
    extra=terminal_chart(x)
    name=f'T_{c}_{n}_{m}_6'
    path='tables/'+name+'.npz'
    if Path(path).exists():return name
    if n==1:
        q,w,o,meta=proj85(x,c,n,m,6,10,steps=4,seed=905,learn=False)
        meta.update(mode='T',**extra)
        tighten(x,q,w,o,meta,name,rounds=18,refresh=False,its=105,frac=.015)
    else:
        trials=2 if n<=4 else 1
        q,w,o,meta=projection(x,c,n,6,m,mode='T',trials=trials,seed=905,sweeps=2)
        meta.update(**extra)
        finish(x,q,w,o,meta,name,rounds=4,its=40)
    return name

if __name__=='__main__':
    for s in sys.argv[1:]:
        c,n,m=map(int,s.split(','))
        name=compute(c,n,m)
        gc.collect()
        if not Path('receipts/'+name+'.json').exists():
            readback(['tables/'+name+'.npz'])
        make(name,'full')
    check()
