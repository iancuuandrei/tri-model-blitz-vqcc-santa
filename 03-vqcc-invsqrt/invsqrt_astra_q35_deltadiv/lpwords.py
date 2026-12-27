# SPDX-License-Identifier: Apache-2.0
"""Fit realized endpoint word at exactly the verifier's integer precision."""
import numpy as np
from pathlib import Path
import math,sys,json
from rotation_lp import fit,charge
from model import NMAX

def references():
    file=Path('analysis/gold.npz')
    if file.exists():
        r=np.load(file)
        return r['target'],r['tol']
    import qhdl_bitsim as B
    target,tol=B.invsqrt_reference()
    np.savez(file,target=target,tol=tol.astype(np.int64))
    return target,tol.astype(np.int64)

def solve(y,k,out):
    target,tol=references()
    word=((y<<k)&((1<<36)-1)).astype(np.uint64)
    err=((word<<28)-target).view(np.int64)
    assert max(np.abs(err))<2**44
    a=np.stack([((word>>i)&1).astype(np.int8) for i in range(33)])
    print('raw',out,int((abs(err)>tol).sum()),float(max(abs(err)/tol)),flush=True)
    records=[]
    cuts=[]
    for lo in range(3):
        e=err-(((word&((1<<lo)-1))<<28).astype(np.int64))
        f,cuts=fit(a[lo:],e,tol,seed=cuts)
        if f['margin']>0:f['synth']=charge(33-lo,f['margin'])
        if 'delta' in f:
            e=e.copy()
            for j,da in enumerate(f['delta'],lo):e+=a[j]*np.int64(da)
            f['worst_error']=float(np.max(np.abs(e)/tol))
            f['worst_error_x']=int(np.argmax(np.abs(e)/tol))+1
        print(lo,f,flush=True)
        records.append(f)
        Path(out).write_text(json.dumps(records,indent=2))
    return records

if __name__=='__main__':
    for a in sys.argv[1:]:
        data=np.load(a)
        solve(data['y'],data['k'],Path(a).with_suffix('.json'))
