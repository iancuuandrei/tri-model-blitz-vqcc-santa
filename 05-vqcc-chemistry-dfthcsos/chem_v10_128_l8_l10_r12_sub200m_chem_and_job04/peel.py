# SPDX-License-Identifier: Apache-2.0
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import numpy as np, psutil,time,json,sys
out=Path(__file__).resolve().parent
def rss():
    mem=psutil.Process().memory_info()
    return getattr(mem,'peak_wset',mem.rss)
I,J=np.tril_indices(76)
start=time.monotonic()
if __name__=='__main__':
    if not (out/'gram.npy').exists():
        m=np.load(out.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy',mmap_mode='r')
        g=m@m.T
        np.save(out/'gram.npy',g)
        del m,g
    g=np.load(out/'gram.npy',mmap_mode='r')
    def tail(chosen):
        ii=np.flatnonzero(np.isin(I,chosen)|np.isin(J,chosen))
        v=np.linalg.eigvalsh(g[np.ix_(ii,ii)])
        return [float(np.sqrt(max(0,v[:-r].sum()))*1000) for r in (120,144,168)]
    off=np.where(I!=J,g.diagonal(),0.)
    order=np.argsort(np.bincount(I,off)+np.bincount(J,off)).tolist()
    base={n:tail(order[:n]) for n in (15,20,25)}
    print('baseline',order,base,rss(),flush=True)
    r=int(sys.argv[1])
    ix=(120,144,168).index(r)
    rec=[]
    chosen=[]
    for n in range(1,26):
        tests={i:tail(chosen+[i]) for i in order if i not in chosen}
        # First 76 rows always fit. Start from the least off-diagonal mass.
        best=order[0] if n==1 else min(tests,key=lambda i:tests[i][ix])
        chosen.append(best)
        rec.append(dict(n=n,added=best,orbitals=chosen[:],tails=tests[best],candidates=tests,peak=rss(),elapsed=time.monotonic()-start))
        print(n,best,tests[best],rss(),time.monotonic()-start,flush=True)
        (out/f'peel{r}.json').write_text(json.dumps(dict(baseline=base,order=order,rank=r,steps=rec)))
