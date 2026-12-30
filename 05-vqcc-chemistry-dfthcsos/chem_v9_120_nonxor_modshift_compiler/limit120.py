# SPDX-License-Identifier: Apache-2.0
"""Win64 hard limits. Load before numerical packages. No child processes."""
import os, sys, ctypes as C
from pathlib import Path
assert __debug__ and sys.platform == "win32" and C.sizeof(C.c_void_p)==8
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                  TEMP=str(ROOT),TMP=str(ROOT),TMPDIR=str(ROOT))
win=C.WinDLL('kernel32',use_last_error=True)
win.CreateJobObjectW.restype=C.c_void_p
job=C.c_void_p(win.CreateJobObjectW(None,None))
assert job.value
info=C.create_string_buffer(144)
C.c_uint32.from_buffer(info,16).value=0x100|0x200
C.c_size_t.from_buffer(info,112).value=287000000
C.c_size_t.from_buffer(info,120).value=290000000
me=C.c_void_p(-1)
assert win.SetInformationJobObject(job,9,info,144)
assert win.AssignProcessToJobObject(job,me)
assert win.SetProcessWorkingSetSizeEx(me,C.c_size_t(1048576),C.c_size_t(281000000),4)
def peak():
    v=(C.c_size_t*11)()
    assert C.windll.psapi.GetProcessMemoryInfo(me,v,C.sizeof(v))
    assert v[1] < 300000000
    return v[1]
def peak_commit():
    assert win.QueryInformationJobObject(job,9,info,144,None)
    return C.c_size_t.from_buffer(info,136).value
S=ROOT.parent
P100=S/'chem_astra100_certify_gpu98_260m_allgreen'
P103=S/'chem_v9_103_dynamic38_compiler'
P108=S/'chem_v9_108_sub185_nonlinear_compiler'
P112=S/'chem_v9_112_hybrid_compiler_a1501'
P115=S/'chem_v9_115_j4_and_steered_cache_compiler'
OFF=S.parent/'data/official/verifiers'
KM=Path(r'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km')
sys.path[:0]=list(map(str,[P103,P108,P112,P115,OFF,KM]))
# #112 only needs ROOT as the location of its DLL and the external dependencies.
import types
g=types.ModuleType('guard')
g.ROOT=P112
g.peak=peak
g.peak_commit=peak_commit
sys.modules['guard']=g
if __name__=='__main__':
    import numpy as np,kickmix as km
    import engines, follow112, emit115
    import dfthcsos.verify as verify
    print(km.__file__,np.__version__,peak(),peak_commit())
    with np.load(P100/'release/submission.npz') as z:
        a=z['angle_words']
        for k in range(15):
            b=a[:,k*5:k*5+5]
            d=b if k==0 else b^a[:,k*5-5:k*5]
            X,fan,h,l,sp=follow112.model(d)
            raw=(P100/f'release/angle_k_{k}.kmb').read_bytes()
            nq,nb,ops=engines.codec.decode_kmb(raw)
            print(k,len(fan),len(engines.tensor(d,8)[1]),sp, nq,nb, sum(o[0]=='CCX' for o in ops),
                  sum(o[0]=='CCX' and any(11<=c<46 for c in o[1:3]) for o in ops))
    print(peak(),peak_commit())
