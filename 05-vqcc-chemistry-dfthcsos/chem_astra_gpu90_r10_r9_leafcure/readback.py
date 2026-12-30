# Modified 2026 by V7-APEX contributors.
#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
# V5 restricts shape and enforces a single strict cap.
"""CPU-only archive readback. The official modules are imported unchanged."""
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
if __name__=="__main__": __import__("cpu_slot90").acquire()
if __name__=="__main__": __import__("headroom90").wait(380,900)
assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from working_set import limit_rss,peak_rss
if __name__=="__main__": limit_rss(490)
import numpy as np

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE.parents[1] / "data/official/verifiers/dfthcsos"
sys.path.insert(0,str(OFFICIAL.parent))
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref

PINS = {
    "FCIDUMP": "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd",
    "shifts": "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87",
    "checker": "ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8",
    "reference": "a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39"
}
N = 76


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load():
    hashes = dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),
                  shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),
                  reference=digest(ref.__file__))
    if hashes!=PINS:
        raise ValueError(hashes)
    return __import__("fcicache90").reference(ref),ref.load_fixed_shifts()


def check(inputs,path):
    raw,fixed = inputs
    params = ref.load_factorization(path)
    w = params["W"]
    r,b,c = w.shape
    with np.load(path,allow_pickle=False) as z:
        q = z["angle_words"]
        edges = z["tree_edges"]
        dtype = {k:z[k].dtype.str for k in z.files}
        for key in ("H1_I","Hsym_lower"):
            if not np.array_equal(z[key],fixed[key]):
                raise ValueError(key)
    if not (dtype["W"]==dtype["H2_I"]==dtype["U"]=="<f8" and dtype["angle_words"]=="|u1"
            and dtype["tree_edges"]=="<i8" and q.shape==(N+r*b,N-1) and N+r*b<=1473 and 9<=r<=12 and 36<=c<=62):
        raise ValueError(dtype)
    address = np.arange(len(q))
    u = dm.reconstruct_u_vectors(q[N:].astype(float)/64,edges)
    u /= np.linalg.norm(u,axis=1,keepdims=True)
    udiff = float(np.max(np.abs(params["U"]-u.reshape(r,b,N))))
    if udiff>1.e-13:
        raise ValueError("inconsistent U")
    s = dm.symmetric_from_lower(fixed["Hsym_lower"],N).astype(float)
    beta = float(fixed["H1_I"].item())-np.trace(s)/2
    actual = dm.evaluate_dfthc_angle_words(q,w,params["H2_I"]-w.sum(1),s,beta,raw,
                        brot=7,tree_edges=edges,energy_upper=ref.UPPER_ENERGY)
    err = max(actual["error_1"],actual["error_2"])
    passed = bool(actual["gap_in_domain"] and actual["Lambda"]>49. and actual["E_gap"]>3.914898
                  and err<=.020 and np.isfinite(actual["lambda_eff"]))
    cap = 46.935
    target = bool(passed and err <= .02000 and actual["lambda_eff"]<=cap)
    if "torch" in sys.modules:
        raise RuntimeError("CPU reader imported torch")
    from orientation import plant,pure
    post,vec=plant(q,edges)
    after=dm.evaluate_dfthc_angle_words(post,w,params["H2_I"]-w.sum(1),s,beta,raw,
                        brot=7,tree_edges=edges,energy_upper=ref.UPPER_ENERGY)
    differences={k:abs(float(actual[k])-float(after[k])) for k in ["error_1","error_2","lambda_eff","Lambda","E_gap"]}
    assert max(differences.values())<2e-9 and actual['gap_in_domain']==after['gap_in_domain']
    target=bool(target and max(after['error_1'],after['error_2'])<=.020 and after['Lambda']>49 and after['E_gap']>3.914898 and after['lambda_eff']<=cap)
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1' and peak_rss()<500000000
    return dict(post_sign=after,sign_differences=differences,mixed_at_M16=pure(post),post_sha256=hashlib.sha256(post.tobytes()).hexdigest(),official=actual,passes_chemistry=passed,target=target,
                shape_target=target,gate=target,pruning_gate=target,
                lambda_cap=cap,canonical=bool(np.all((q>>6)==((q>>5)&1))),
                archive_sha256=digest(path),input_sha256=PINS,dtypes=dtype,archive=path.name,
                shape=list(w.shape),words=list(q.shape),distinct_addresses=len(np.unique(address)),
                expanded_rows_match=True,max_U_difference=udiff,brot=7,
                tree_sha256=hashlib.sha256(edges.tobytes()).hexdigest(),
                checker="dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words",
                process=dict(CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),parent=os.getppid(),peak_host_bytes=peak_rss(),device="cpu",torch_imported="torch" in sys.modules,
                             script_sha256=digest(__file__)),
                status="chemistry_pass" if passed else "chemistry_miss")


def encode(rec):
    return json.dumps(rec,allow_nan=False,default=lambda v:v.item())


if __name__=="__main__":
    inputs = load()
    if sys.argv[1:]==["--stream"]:
        for line in sys.stdin:
            print(encode(check(inputs,Path(json.loads(line)))),flush=True)
    else:
        for path in sys.argv[1:]:
            print(encode(check(inputs,Path(path))),flush=True)

