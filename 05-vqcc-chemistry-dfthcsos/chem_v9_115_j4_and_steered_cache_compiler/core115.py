# SPDX-License-Identifier: Apache-2.0
"""Measured whole-chain comparison. Use CPython -B, assertions on."""
import os,sys,time,json,gc,hashlib,traceback
from pathlib import Path
assert __debug__
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import psutil,numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
SRC=BASE/'chem_v9_103_dynamic38_compiler'
OFF=BASE.parent/'data/official/verifiers/dfthcsos/scoreinfra'
sys.path[:0]=[str(SRC),str(OFF)]
import compile_table as ct, kmb_codec as kc
from costs_prepare import SpinFreeData_V1
D106=BASE/'chem_v9_106_gpu_v9_locking_strike'
DS=BASE/'chem_astra_dualsubspace_sub3250'
D60=BASE/'chem_astra_v4apex_rtx5050_allgreen'
FILES={1219:DS/'hybrid/submission.npz',1501:D106/'exports/15_95_29_compressed.npz',1588:D106/'checks/b2joint_3.npz',1840:D60/'submission_28_63_24_tight.npz'}
def digest(data):return hashlib.sha256(data).hexdigest()
def load(a):
 with np.load(FILES[a]) as d:
  w=d['angle_words'].astype(np.int64)
  assert w.shape==(a,75) and 0<=w.min()<=w.max()<128
  assert d['W'].shape in ((9,127,45),(15,95,29),(24,63,24),(28,63,24))
  return w
def peak():return psutil.Process().memory_info().peak_wset
def chunks(w,j):
 z=np.zeros((len(w),j),np.int64)
 prv=z
 for k in range(0,75,j):
  nxt=z.copy()
  nxt[:,:min(75-k,j)]=w[:,k:k+j]
  yield k//j,prv,nxt
  prv=nxt
def check(raw,p,n,seed,strict=False):
 v=kc.verify_kmb_full(raw,len(n),p,n,J=n.shape[1],strict_xor=strict,shots_per_address=64,seed=seed)
 assert v['kickmix_pass'] and v['kickmix_shots_per_dir']==64*len(p) and v['mutations_total']==v['mutations_rejected']>0 and v['nq']<=128 and v['z_pow']==0
 return v
def save(path,row,p,n,seed):
 path.parent.mkdir(parents=True,exist_ok=True)
 raw=row.pop('kmb')
 t=time.time()
 v=check(raw,p,n,seed,strict=row.get('mode')=='strict_xor')
 assert v['ccx']==row['ccx']
 row.update(verify=v,verification_s=round(time.time()-t,3),peak_bytes=peak(),seed=seed,J=n.shape[1],A=len(n),path=str(path.relative_to(ROOT)))
 path.write_bytes(raw)
 path.with_suffix('.json').write_text(json.dumps(row,indent=2))
 print(path.relative_to(ROOT),row['ccx'],row['engine'],row.get('elapsed_s'),row['verification_s'],peak(),flush=True)
def chain(a,j,idx=None):
 w=load(a)
 for k,p,n in chunks(w,j):
  if idx is not None and k!=idx:continue
  path=ROOT/f'chains/{a}_J{j}/angle_k_{k}.kmb'
  if path.with_suffix('.json').exists():continue
  gc.collect()
  seed=115+17*k
  try:
   r=ct.compile_dynamic_38(p,n,J=j,carrier_mode=True,n_threads=1,beam_w=20,restarts=1,seed=seed,verify=False)
   print('compiled',a,j,k,r['ccx'],r['elapsed_s'],peak(),flush=True)
   r.update(k=k,input_sha256=digest(FILES[a].read_bytes()))
   save(path,r,p,n,seed)
  except Exception:
   print('failure',a,j,k,flush=True)
   traceback.print_exc()
if __name__=='__main__':
 for s in sys.argv[1:]:
  if s=='all':
   for j in (4,3,5):
    for a in (1219,1501,1588,1840):
     chain(a,j)
  else:chain(*map(int,s.split(',')))
