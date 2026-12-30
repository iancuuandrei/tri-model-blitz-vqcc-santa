# Modified by #106 for direct dispatch, host limit and staged locking.
# SPDX-License-Identifier: Apache-2.0
"""Shared numerical conventions. Run from env.ps1 on Windows."""
import os, sys, time, ctypes as ct, hashlib, json, math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MIB=2**20
def limit(mib=614):
    k=ct.WinDLL("kernel32",use_last_error=True)
    if not k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2*MIB),ct.c_size_t(mib*MIB),4):
        raise ct.WinError(ct.get_last_error())
def peak():
    data=(ct.c_size_t*10)()
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),data,ct.sizeof(data)):
        raise ct.WinError()
    return int(data[1])
limit()
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    assert os.environ[key]=='1'
import numpy as np
sys.path.insert(0,str(ROOT.parents[1]/'data/official/verifiers'))
from dfthcsos.scoreinfra import reference as ref, dfthc_math as dm
A=ROOT.parent/'chem_astra_gpu101_r10_r9_shape_cliff_sub250m'
B=ROOT.parent/'chem_astra_gpu91_nonthrash_shape_cliff_scout'
CACHE=A/'fci_cache'
def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def log(kind,**data):
    rec=dict(time=time.time(),pid=os.getpid(),kind=kind,rss_peak=peak(),**data)
    line=json.dumps(rec,allow_nan=False)
    print(line,flush=True)
    with open(ROOT/'events.jsonl','a') as f:f.write(line+'\n')
N=76
I,J=np.tril_indices(N)
D=len(I)
SCALE=np.where(I==J,1.,np.sqrt(2.))
AIM=3.914912
def pack(h): return h[...,I,J]*SCALE
def full(z):
    h=np.empty((*z.shape[:-1],N,N))
    h[...,I,J]=h[...,J,I]=z/SCALE
    return h
def density(base,op,seed=None,n=2200):
    # FISTA for the convex occupation-matrix dual, spectral box [0,2].
    p=old=pack(1.5*np.eye(N)) if seed is None else seed
    h=pack(base)
    age=0
    for i in range(n):
        d,v=np.linalg.eigh(full(p-(op(p)+h)/7.5))
        x=pack((v*d.clip(0,2))@v.T)
        dx=x-old
        if dx@dx<1e-18 and i>15:break
        if (p-x)@dx>0:age=0
        p=x+age/(age+3)*dx
        old=x
        age+=1
    return x
def fixed():
    f=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(f['Hsym_lower'],N).astype(float)
    return f,s,float(f['H1_I'].item())-np.trace(s)/2
def source(r,b,c):
    if (r,b,c)==(9,127,48): folder=A/'runs/depth9/k212'
    else: folder=B/f'runs/{r}_{b}_{c}/s30000'
    s=folder/'state.json'
    meta=json.loads((folder/'cpu.json').read_text())
    assert sha(s)==meta['state_sha256']
    files=json.loads(s.read_text())
    def array(key):
        p=folder/f'{key}.npy'
        assert sha(p)==files[key]
        return np.load(p)
    assert np.array_equal(array('tie'),np.arange(r*b).reshape(r,b))
    return array('u').reshape(r,b,N),array('w')
def build():
    pins=json.loads((CACHE/'receipt.json').read_text())
    assert pins['loader']==sha(ref.__file__) and pins['source']==ref.FCIDUMP_SHA256
    for k,h in pins['arrays'].items(): assert sha(CACHE/f'{k}.npy')==h
    f,s,beta=fixed()
    def read(name):return np.load(CACHE/f'{name}.npy',mmap_mode='r')
    base=read('h1_thc')-.5*read('electrons')*s+beta*np.eye(N)
    g0=ref.UPPER_ENERGY-float(read('ecore'))+float(read('electrons'))*beta
    raw=read('tei')
    M=np.empty((D,D))
    for k in range(0,D,64):
        t=slice(k,k+64)
        M[t]=raw[I[t,None],J[t,None],I,J]*SCALE[t,None]*SCALE
    del raw
    for k in np.flatnonzero(I==J):
        M[k]+=.5*pack(s)
        M[:,k]+=.5*pack(s)
    np.save('M.npy',M)
    d=density(base,lambda x:M@x)
    gap=g0-2*np.minimum(np.linalg.eigvalsh(base+full(M@d)),0).sum()+.5*d@(M@d)
    np.savez('context.npz',base=base,g0=g0,d=d,gap=gap)
    imports={}
    for shape in [(9,127,48),(15,95,29),(14,95,31),(22,63,26),(22,63,30)]:
        u,w=source(*shape)
        imports[str(shape)]=[hashlib.sha256(z.tobytes()).hexdigest() for z in (u,w)]
    log('packed',gap=float(gap),norm=float(np.linalg.norm(d)),peak_bytes=peak())
    save('inputs.json',dict(cache=pins,packed_sha256=sha('M.npy'),context_sha256=sha('context.npz'),starts=imports,peak=peak()))
if __name__=='__main__':build()




SRC=ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'
S106=ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'
S111=ROOT.parent/'chem_v9_111_gpu_15x95_deepfollowers_and_24x63'
S116=ROOT.parent/'chem_v9_116_neon_repair_114_zeroccx_affine_banks'
# #119 external read-only source roots.
