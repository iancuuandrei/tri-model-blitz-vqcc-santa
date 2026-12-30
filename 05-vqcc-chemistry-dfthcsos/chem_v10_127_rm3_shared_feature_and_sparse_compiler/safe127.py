# SPDX-License-Identifier: Apache-2.0
"""Single-process Windows-only runner. Apply limits before scientific imports."""
import os, sys, ctypes as ct, hashlib, json
from pathlib import Path
assert os.name == 'nt' and __debug__ and ct.sizeof(ct.c_size_t)==8
HERE=Path(__file__).resolve().parent
assert Path.cwd().resolve()==HERE
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OMP_NUM_THREADS='1',TEMP=str(HERE),TMP=str(HERE),TMPDIR=str(HERE))
k=ct.WinDLL("kernel32",use_last_error=True)
handle=ct.c_void_p(-1)
def check(ret):
    if not ret: raise ct.WinError(ct.get_last_error())
limit=248_000_000
check(k.SetProcessWorkingSetSizeEx(handle,ct.c_size_t(1<<20),ct.c_size_t(limit),4))
low,high,flags=ct.c_size_t(),ct.c_size_t(),ct.c_ulong()
check(k.GetProcessWorkingSetSizeEx(handle,ct.byref(low),ct.byref(high),ct.byref(flags)))
assert high.value<=260_000_000 and flags.value & 4
def peak():
    buf=(ct.c_size_t*10)()
    check(ct.windll.psapi.GetProcessMemoryInfo(handle,buf,ct.sizeof(buf)))
    assert buf[1]<=260_000_000,buf[1]
    return int(buf[1])
def digest(x):
    return hashlib.sha256(x).hexdigest()
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    p=Path(p)
    assert p.resolve().is_relative_to(HERE)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=int)+'\n',encoding='utf-8')
    tmp.replace(p)
S=HERE.parent
D=S/'chem_v9_106_gpu_v9_locking_strike'
BASE=S/'chem_astra_dualsubspace_sub3250'
OFF=S.parent/'data/official/verifiers'
KM=S.parents[1]/'00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/_km'
sys.path[:0]=[str(OFF),str(KM)]
import numpy as np
paths={1219:BASE/'hybrid/submission.npz',1473:S/'chem_astra100_certify_gpu98_260m_allgreen/src/inputs/N1final.npz',1501:D/'exports/15_95_29_margin.npz',1588:D/'checks/b2joint_3.npz'}
def load(a):
    with np.load(paths[a],allow_pickle=False) as z:
        return {key:z[key] for key in z.files}
def each(x):
    x=int(x)
    while x:
        t=x&-x
        yield t.bit_length()-1
        x^=t
def pack(bits):
    return int.from_bytes(np.packbits(bits,bitorder="little"),'little')
if __name__=='__main__':
    import kickmix as km
    from dfthcsos.scoreinfra import circuits as c
    print(high.value, flags.value,km.__file__,c.__file__)
    for a in paths:
        z=load(a)
        print(a,sha(paths[a]),[(key,item.shape,str(item.dtype)) for key,item in z.items()])
        if 'angle_words' in z:
            w=z['angle_words'].astype('u1')
            print(digest(w.tobytes()),np.unique(w>>5,return_counts=True), ((w>>6)^((w>>5)&1)).sum())
    print(peak())
