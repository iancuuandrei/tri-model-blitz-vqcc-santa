# SPDX-License-Identifier: Apache-2.0
import os,sys,ctypes as ct,hashlib,time,json
from pathlib import Path
assert __debug__
W=Path(__file__).resolve().parent
assert Path.cwd()==W
sys.dont_write_bytecode=True
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS'.split():os.environ[k]='1'
os.environ.update(TEMP=str(W),TMP=str(W),CUDA_VISIBLE_DEVICES='',RSS131='54000000')
def cap(size):
    assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(1048576),ct.c_size_t(size),ct.c_ulong(4))
cap(int(os.environ.get('LAB138_CAP','169000000')))
def peak():
    v=(ct.c_size_t*11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),v,ct.sizeof(v))
    assert v[1]<=240000000 and not any(i in sys.modules for i in ('torch','cupy','cuda','numba.cuda'))
    return v[1]
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):
    p=Path(p)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,default=lambda v:v.tolist(),allow_nan=False)+'\n')
    tmp.replace(p)
import numpy as np
R=W.parent
V=next(R.glob('chem_v9_113_*/colab_v9_sub200m'))
C=next(R.glob('chem_v10_131_*'))
G=next(R.glob('chem_v10_137_*'))
O=R.parent/'data/official/verifiers'
inputs={11:next(R.glob('chem_v10_134_*/src/inputs/lower.npz')),15:next(R.glob('chem_v10_123_*/exports/margin_fit1.npz'))}
def lib():
    sys.path[:0]=[str(O),str(V)]
if __name__=='__main__':
    lib()
    from lambda_floor_polish import read
    from shared_residue import parity
    for k,p in inputs.items():
        z,u,w,o,one=read(p)
        q=z['angle_words']
        print(k,sha(p),q.shape,w.shape,q.dtype,q.min(),q.max(),np.mean(parity(q),0),np.unique(q).size,z.keys())
        print('same lo bits', [int(np.sum((x^y)&1)) for x,y in zip(np.split(q,15,1),np.split(np.roll(q,5,1),15,1))])
    print(peak())
