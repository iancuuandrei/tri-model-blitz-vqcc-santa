# SPDX-License-Identifier: Apache-2.0
"""Single-core CPU environment. Set the Windows hard working-set maximum before importing numpy."""
import os, ctypes as ct, hashlib, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
for k in ('TEMP','TMP','TMPDIR'): os.environ[k]=str(ROOT)
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
cap=232*1024**2
handle=ct.c_void_p(-1)
win=ct.WinDLL('kernel32',use_last_error=True)
if not win.SetProcessWorkingSetSizeEx(handle,ct.c_size_t(2*1024**2),ct.c_size_t(cap),4):
    raise ct.WinError(ct.get_last_error())
def peak():
    buf=(ct.c_size_t*10)()
    if not ct.windll.psapi.GetProcessMemoryInfo(handle,buf,ct.sizeof(buf)):
        raise ct.WinError()
    return int(buf[1])
def sha(file):
    with open(file,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(file,record):
    tmp=Path(file).with_suffix('.writing')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(file)
P=ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'
V=ROOT.parents[1]/'data/official/verifiers/dfthcsos'
sys.path.insert(0,str(V/'scoreinfra'))
import numpy as np
def matrix():
    m=np.load(P/'M.npy',mmap_mode='r')
    assert m.shape==(2926,2926) and m.dtype==np.float64 and not m.flags.writeable
    return m
def spectral():
    import scipy.linalg as la
    pins=json.loads((P/'inputs.json').read_text())
    for name,key in [('M.npy','packed_sha256'),('context.npz','context_sha256')]:
        assert sha(P/name)==pins[key]
    m=matrix()
    a=m.T.copy(order='F')
    del m
    e,x=la.eigh(a,overwrite_a=True,check_finite=False,driver='evr')
    del a
    ev=e[::-1]
    np.save('eigenvalues.npy',ev)
    np.save('modes.npy',x.T[::-1][:800])
    del x
    m=matrix()
    y=np.load('modes.npy',mmap_mode='r')
    err=max(np.linalg.norm(y[i:i+32]@m-ev[i:i+32,None]*y[i:i+32]) for i in range(0,800,32))
    meta=dict(eigenpair_max_batch_error=float(err),peak_RSS=peak(),M=pins['packed_sha256'],context=pins['context_sha256'],modes=sha('modes.npy'),spectrum=sha('eigenvalues.npy'))
    print(meta,ev[:25],ev[-5:],[(i,np.linalg.norm(ev[i:])*1000) for i in [290,390,414,432,480,520,576,616,784]])
    save('spectrum.json',meta)
if __name__=='__main__': spectral()
