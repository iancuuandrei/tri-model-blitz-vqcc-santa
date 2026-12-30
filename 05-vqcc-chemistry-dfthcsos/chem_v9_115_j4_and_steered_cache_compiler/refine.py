# SPDX-License-Identifier: Apache-2.0
"""Reseed only outliers in measured low-rank chains, rechecking new KMBs."""
from campaign import *
for A,J,r,want in [(1501,5,16,174),(1588,5,20,199),(1501,4,20,196)]:
 w=table(A,J,r,68)
 folder='additional' if J==5 else 'steered'
 for k,p,n in chunks(w,J):
  path=ROOT/f'{folder}/{A}_J{J}_r{r}_K68/angle_k_{k}.kmb'
  base=json.loads(path.with_suffix('.json').read_text())
  if base['ccx']<=want:continue
  for it in range(1,8):
   seed=115+17*k+it*2027
   q=compile_mixed(p,n,r,68,seed,1,base.get('swaps',24),base.get('search',2))
   if q['ccx']<=want:
    q.update(k=k,input_sha256=base['input_sha256'],table_sha256=base['table_sha256'],before_refine=base['ccx'])
    save(path,q,p,n,seed)
    break
