# SPDX-License-Identifier: Apache-2.0
import guard166 as g
import sys, json, zipfile, time, io, gc
from pathlib import Path
import numpy as np
import v10_hybrid_compile_v166 as comp
import d3_minrank_h1refit as h
import d3_soften_verify as soft
from dfthcsos.verify import verify,native_inputs
from verify153 import verify_single_kmb
root=g.WORK_DIR
zpath=g.SOTA_DIR/'chem_v10_167_certify_166_255m22_allgreen/release/best.zip'
names=['167','11_127_37','11_127_35','11_127_33','12_111_35','15_95_29','12_111_33','15_95_27']
def load(n):
 if n=='167':
  with zipfile.ZipFile(zpath) as z:
   f=dict(np.load(io.BytesIO(z.read('submission.npz'))))
   if 'tree_edges' not in f:f['tree_edges']=np.load(io.BytesIO(z.read('tree_edges.npy')))
  return f
 if n in names:return dict(np.load(g.DIR_A100/n/'candidate.npz' if n in names[1:3] else g.DIR_A100.parent/'passing_bases'/(n+'_base.npz')))
 return dict(np.load(n+'.npz'))
def pair(q,k):return (q[:,5*k-5:5*k] if k else np.zeros_like(q[:,:5]),q[:,5*k:5*k+5])
def dump(p,r):g.safe_dump_json(root/p,r)
def read(p):return json.loads(Path(p).read_text())
if __name__=='__main__':
 print(zipfile.ZipFile(zpath).namelist())
 for n in names:
  f=load(n);print(n,{k:v.shape for k,v in f.items()})
  q=f['angle_words'];dead=comp.compute_givens_deadmask(q,f['tree_edges'])
  m=h.eval_official_raw_fcidump(f)
  b=[comp.inspect_batch_v166(*pair(q,k)) for k in range(15)]
  print(n,dead.sum(),m,[(x['m'],x['L'],x['n_planted_high']) for x in b])
  dump(n+'.base.json',dict(raw=m,dead=dead.sum(),dead1=dead[:76].sum(),b=b))

