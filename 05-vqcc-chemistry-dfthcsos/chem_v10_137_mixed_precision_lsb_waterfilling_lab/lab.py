# SPDX-License-Identifier: Apache-2.0
import os,sys,ctypes as ct,hashlib,time,json
from pathlib import Path
sys.dont_write_bytecode=True
W=Path(__file__).resolve().parent
R=W.parent
V=R/'chem_v9_113_brot6_jointgroup_and_colab/colab_v9_sub200m'
C=R/'chem_v10_131_neon_cczif_gl11_tensor_rank_1588_compiler'
O=R.parent/'data/official/verifiers'
def cap(n=237000000):
    assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(1048576),ct.c_size_t(n),ct.c_ulong(4))
cap()
def peak():
    v=(ct.c_size_t*11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),v,ct.sizeof(v))
    assert v[1]<=250000000,v[1]
    return v[1]
for name in 'OPENBLAS_NUM_THREADS OMP_NUM_THREADS BLIS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS'.split(): os.environ[name]='1'
os.environ.update(TEMP=str(W),TMP=str(W),CUDA_VISIBLE_DEVICES='',RSS131='85000000')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
import numpy as np
def save(p,d):
    p=Path(p)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,default=lambda v:v.tolist(),allow_nan=False)+'\n')
    tmp.replace(p)
def lib():
    sys.path[:0]=[str(O),str(V)]
inputs={'11':R/'chem_v10_134_certify_3597ccx_259m12_allgreen/src/inputs/lower.npz',
'15':R/'chem_v10_123_rtx5050_deep_15x95_and_fresh_9x127/exports/margin_fit1.npz',
'24':V/'checkpoints/24_63_24.npz',
'22':R/'chem_v10_a100_overnight/a100_continuous_seeds/24_63_22/continuous.npz',
'26':R/'chem_v10_a100_overnight/a100_continuous_seeds/26_63_20/continuous.npz'}
spec=R/'chem_v10_126_neon_phys_graph_tree_and_h2i_snap/handoff_a100/T_phys_spectral_bal.npy'
sched={'uniform':'7'*15,'cons':'7'*5+'6'*5+'5'*5,'aggr':'777666555544444','deep':'776655554443333'}
def cost(b):
    B=np.asarray(b).reshape(15,5)-1
    return np.maximum(B,np.vstack([np.zeros((1,5),int),B[:-1]])).sum(1)
if __name__=='__main__':
    lib()
    from dfthcsos.scoreinfra import dfthc_math as dm
    from raw_check import resource
    for k,p in inputs.items():
        z=np.load(p)
        print(k,sha(p),[(a,z[a].shape,z[a].dtype.str) for a in z])
        if 'tree_edges' in z:
            q=z['angle_words'].astype(int)
            print(z['tree_edges'][:8],np.mean(((q>>6)^(q>>5))&1))
        print(resource(z['W'].shape,46))
    print(resource((24,63,20),46))
    for k,b in sched.items():print(k,cost(np.repeat(list(map(int,b)),5)).sum())
    print(dm.__file__,peak())
