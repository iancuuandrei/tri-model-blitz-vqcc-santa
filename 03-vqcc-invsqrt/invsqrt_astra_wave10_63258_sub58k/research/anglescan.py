# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from screen import Chart,arr,lib,brief
from router import observable
from folded import correction
import numpy as np,json
t=Chart('root')
t.prepare(correction(),(0,1,3,2),4)
for i in range(0,1048576,65536):
    ix=slice(i,i+65536)
    t.w[ix]=observable(t.w[ix]>>t.k[ix],t.k[ix])
base=t.w.copy()
t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
orig=t.error.copy()
fit,seed=t.lp(mask=0)
print('basis',brief(fit),flush=True)
B=np.array([i.bit_count()&1 for i in range(16)],dtype=np.int64)
best=0
for a in [2,0,1,3,4,5,6,7,8,9,10,11,12,13,14,15]:
    for b in [0,1,2,3,4,5,6,7]:
        ix=slice(0,1048576)
        k=t.k[ix]
        d=B[k&a]^(B[k&b]<<1)
        w=base[ix]^d
        t.w[ix]=w
        t.error[ix]=orig[ix]+((w-base[ix])<<28)
        z,_=t.lp(mask=0,seed=seed)
        if z.get('margin',-1)>best:
            best=z['margin']
            print(a,b,brief(z),flush=True)
        if a&8:break

