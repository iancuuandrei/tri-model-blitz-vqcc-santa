# SPDX-License-Identifier: Apache-2.0
"""Astra 72. CPU-only bootstrap and official verifier access."""
import os, sys, ctypes, json, hashlib, math
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["TEMP"]=os.environ["TMP"]=str(HERE)
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
if sys.platform!="win32": raise RuntimeError("Run in native Windows Python with the hard working set cap")
k32=ctypes.WinDLL("kernel32",use_last_error=True)
cap=416000000
if not k32.SetProcessWorkingSetSizeEx(ctypes.c_void_p(-1),ctypes.c_size_t(4194304),ctypes.c_size_t(cap),4):
    raise ctypes.WinError(ctypes.get_last_error())
a,b,flags=ctypes.c_size_t(),ctypes.c_size_t(),ctypes.c_uint32()
if not k32.GetProcessWorkingSetSizeEx(ctypes.c_void_p(-1),ctypes.byref(a),ctypes.byref(b),ctypes.byref(flags)):
    raise ctypes.WinError(ctypes.get_last_error())
assert flags.value&4 and b.value<=cap+4096,(a.value,b.value,flags.value)
import psutil
P=psutil.Process()
P.cpu_affinity([int(os.environ.get("A72_CORE","24"))])
def stats():
    m=P.memory_info()
    assert m.peak_wset<500000000 and len(P.cpu_affinity())==1 and "torch" not in sys.modules
    return dict(peak_RSS_bytes=m.peak_wset,cpu_affinity=P.cpu_affinity(),worker_threads=1,os_threads=P.num_threads(),pid=os.getpid(),hard_limit=b.value)
import numpy as np
OFFICIAL=HERE.parents[1]/"data/official/verifiers"
sys.path.insert(0,str(OFFICIAL))
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref, costs_prepare as cp
def sha(f):
    with open(f,'rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()
files=['submission_b63.npz','submission_28_63_24_j5_rank426.npz']
pins=dict(checker=sha(dm.__file__),reference=sha(ref.__file__),costs=sha(cp.__file__),
          FCIDUMP=ref.FCIDUMP_SHA256,shifts=ref.FIXED_SHIFTS_SHA256)
assert pins['checker']=='ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8'
assert pins['reference']=='a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39'
def load(path):
    with np.load(path,allow_pickle=False) as z: return dict(z)
def encode(d,indent=None):
    return json.dumps(d,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item(),allow_nan=False,indent=indent)
def dump(f,d):
    Path(f).write_text(encode(d,2)+'\n',encoding='utf8')
def decode(q,edges):
    v=dm.reconstruct_u_vectors(q.astype(np.float64)/64,edges)
    return v/np.linalg.norm(v,axis=1,keepdims=True)
def resources(shape,N=76):
    r,bb,c=shape
    sf=cp.SpinFreeData_V1(R=r,B=bb,C=c,N=N,chi=10,beta=7)
    o,i=sf.outer_state_prep_qubit_cost(),sf.inner_state_prep_qubit_cost()
    t=[sf.outer_state_prep(),sf.inner_state_prep(),sf.givens_rotations()]
    q=o["persistent"]+i["persistent"]+35+max(o['temporary'],i['temporary'],128-35-(N+r*bb-1).bit_length())
    return dict(Q=q,T=sum(t),parts=t)
def fixed():
    f=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(f['Hsym_lower'],76).astype(float)
    beta=float(f['H1_I'])-np.trace(s)/2
    return f,s,beta
def evaluate(d,raw):
    f,s,beta=fixed()
    par=ref.load_factorization(d)
    for k in f: assert np.array_equal(f[k],par[k])
    q=d["angle_words"]; edges=d['tree_edges']; w=par['W']
    du=float(np.max(np.abs(decode(q[76:],edges).reshape(par['U'].shape)-par['U'])))
    assert du<1e-13
    m=dm.evaluate_dfthc_angle_words(q,w,par["H2_I"]-w.sum(1),s,beta,raw,brot=7,tree_edges=edges,energy_upper=ref.UPPER_ENERGY)
    good=bool(m["gap_in_domain"] and m["E_gap"]>3.914898 and m["Lambda"]>49 and max(m["error_1"],m["error_2"])<.020 and m["lambda_eff"]<=46.935)
    return dict(metrics=m,passed=good,max_U_error=du,resources=resources(w.shape),system=stats())
def reference():
    raw=ref.load_reference(ref.check_fcidump())
    print('Official reference loaded',stats(),flush=True)
    return raw
def compact(raw):
    i,j=np.tril_indices(76); fact=np.where(i==j,1.,np.sqrt(2.))
    _,s,beta=fixed()
    t=raw['tei'][i[:,None],j[:,None],i[None,:],j[None,:]]
    t[:,i==j]+=.5*s[i,j,None]
    t[i==j,:]+=.5*s[i,j][None,:]
    t*=fact[None,:]; t*=fact[:,None]
    np.save('M76.npy',t)
    np.save('A76.npy',raw["h1_thc"]-.5*raw["electrons"]*s+beta*np.eye(76))
    print("Compressed reference",stats(),flush=True)
if __name__=="__main__":
    print(stats(),pins,flush=True)
    raw=reference()
    for path in sys.argv[1:] or files:
        r=evaluate(load(path),raw)
        r.update(archive=path,sha256=sha(path),pins=pins)
        print(encode(r),flush=True)
        dump(Path(path).with_suffix('.official.json'),r)
    if not sys.argv[1:]: compact(raw)
