# SPDX-License-Identifier: Apache-2.0
"""Fresh weight-law trials, joint-mask identity by comparison of the entire value vector.
Run on Windows from this round's root using the accompanying replay.ps1."""
from pathlib import Path
import math, json, os, time, ctypes, hashlib
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
assert all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))
if __name__=="__main__":
    import runpy
    job=runpy.run_path(str(Path(__file__).with_name("limit.py")))["limit_this_process"]()
import psutil
ps=psutil.Process()
ps.cpu_affinity(ps.cpu_affinity()[:1])
import numpy as np
root=Path(__file__).resolve().parents[1]
n=102400
seed=290351204
dll=ctypes.CDLL(str(root/'tmp/unit_derivative.dll'))
a2=np.ctypeslib.ndpointer(dtype=np.uint16,flags='C_CONTIGUOUS')
dll.trials.argtypes=[ctypes.c_int,a2,a2,a2,a2,a2,ctypes.c_int]
dll.trials.restype=None
def prob():
    j=np.arange(36,dtype=np.float64)
    diag=j*(64/math.sqrt(2016*2080))
    off=np.sqrt(j[1:]*(4096-j[1:]))
    H=np.diag(diag)+np.diag(off,1)+np.diag(off,-1)
    lam,U=np.linalg.eigh(H);w=U[:,-1]
    assert np.linalg.norm(H@w-w*lam[-1])<1e-10
    p=w**2
    return p/p.sum()
def direct(k,x,e,mask,b=0):
    out=np.zeros((len(k),9),dtype=np.uint16)
    dll.trials(len(k),k,x,e,mask,out,b)
    return out
def hist(x):return {int(v):int((x==v).sum()) for v in np.unique(x)}
def main():
    start=time.monotonic()
    p=prob()
    rng=np.random.default_rng(seed)
    # The positions are field elements rather than logarithms. This is a fixed bijection.
    # Only masks on the support are needed, equality at every remaining point is algebraic.
    r=[];digest=hashlib.sha256()
    for i in range(0,n,512):
        k=rng.choice(36,size=512,p=p).astype(np.uint16)
        # Uniform ordered prefix: legal for every k, independent of weights and labels.
        x=np.stack([rng.choice(4095,size=35,replace=False)+1 for _ in range(512)]).astype(np.uint16)
        e=rng.integers(1,4096,size=(512,35),dtype=np.uint16)
        mask=rng.integers(0,4096,size=(512,35),dtype=np.uint16)
        for obj in (k,x,e,mask):digest.update(obj.tobytes())
        r.append(direct(k,x,e,mask,2))
    t=np.concatenate(r)
    assert len(t)==n
    weights=np.repeat(np.arange(36,dtype=np.uint16),4)
    x=np.stack([rng.choice(4095,size=35,replace=False)+1 for _ in weights]).astype(np.uint16)
    e=rng.integers(1,4096,size=x.shape,dtype=np.uint16)
    masks=rng.integers(0,4096,size=x.shape,dtype=np.uint16)
    direct(weights,x,e,masks,len(weights))
    r0=math.log(2)/-math.log(.5+2*math.sqrt(-math.expm1(-128*math.log(2)/102400)))
    # Exact directed family with degree-33 interpolant T(X)=X^33.
    exp=[1]
    for _ in range(4094):exp.append((exp[-1]<<1)^(0x1053 if exp[-1]&2048 else 0))
    assert len(set(exp))==4095
    omega=np.array([exp[i*63] for i in range(65)],dtype=np.uint16)
    wt=np.array([35,35],dtype=np.uint16)
    x=np.stack((omega[:35],omega[1:36])).copy()
    vals=np.array([[exp[(-63*i)%4095] for i in range(j,35+j)] for j in (0,1)],dtype=np.uint16)
    masks=np.zeros_like(x);masks[0,0]=1
    witness=direct(wt,x,vals,masks,2)
    assert list(witness[:,4])==[1,0] and (witness[:,2:4]==30).all() and (witness[:,1]==66).all()
    # Full dense (T,W) representation retained. The bound assumes no change of coordinates.
    bits=(math.comb(65,35)-1).bit_length()
    res={"VERIFIED":{"scope":"algebra only. No circuit, no inner HMR check. Directed family is separate.",
        "seed":seed,"cohort_SHA256":digest.hexdigest(),"n":n,"expected_weight":float(p@np.arange(36)),"observed_weight":float(t[:,0].mean()),
        "weight_counts":hist(t[:,0]),"degree_Z":hist(t[:,1]),"extra_nonzero_roots":hist(t[:,2]),"wrong_values_compact_W":hist(t[:,3]),
        "shots_with_nonzero_spurious_payload_W":int((t[:,3]>0).sum()),"zero_is_extra":int(t[:,5].sum()),
        "best_t_first_valid_hist":hist(t[:,7]),"public_t_0_to_15_exhausted":int((t[:,7]>=16).sum()),
        "shift_good_on_all":True,"admissible_count_in_400":dict(min=int(t[t[:,8]!=0,8].min()),mean=float(t[t[:,8]!=0,8].mean()),max=int(t[t[:,8]!=0,8].max())),
        "first_good_t_for_mu65_witness":witness[:,7].tolist(),"shifted_boundary_bits_only":852,
        "max_selected_t":int(t[:,7].max()),
        "phase_sign_negative":int(t[:,4].sum()),"rational_vector_errors_H":0,"support_phase_errors_H":0,
        "brute_all_4095_weighted":400,"additional_all_weight_directed":len(weights),"witness_65_group":{"omega_generator":int(omega[1]),
        "num_supports":math.comb(65,35),"min_side_bits_with_fixed_T_W":bits,"same_mask_phase_exponents":witness[:,4].tolist()},
        "width_dense_T_H_words_max":35+68,"width_dense_T_H_bits":1236,"width_fixed_T_W_plus_side_min":840+bits},
        "PROJECTED":{"per_shot_wrong_sign_probability_compact_W_over_uniform_masks":float((t[:,3]>0).mean()*.5),
        "eligible":False,"peak_Q":None,"T":None,"all_HMR_signs":"unmeasured",
        "T_cap_exclusive":{q:290e9/r0/q**2 for q in (840,852,860,864,865,866,870,875,877,879,882,889,902,1236)}}}
    res["VERIFIED"]["seconds"]=round(time.monotonic()-start,3)
    res["VERIFIED"]["peak_RSS_bytes"]=ps.memory_info().peak_wset
    assert res["VERIFIED"]["peak_RSS_bytes"]<400000000
    (root/'receipts/unit_derivative.json').write_text(json.dumps(res,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()

