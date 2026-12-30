# SPDX-License-Identifier: Apache-2.0
from emit115 import *
import core115
core115.check=verify
def job(A,J,r,K=None,k=0,tries=1):
 seed=115+17*k
 w=table(A,J,r,K)
 name=f'{A}_J{J}_r{r}_K{K or 0}'
 path=ROOT/f'steered/{name}/angle_k_{k}.kmb'
 if path.with_suffix('.json').exists():return
 _,p,n=list(chunks(w,J))[k]
 row=compile_mixed(p,n,r,K,seed,tries)
 row.update(k=k,input_sha256=digest(FILES[A].read_bytes()),table_sha256=digest(w.astype('u1').tobytes()))
 print(name,k,{x:y for x,y in row.items() if x not in ('kmb','input_sha256','table_sha256')},flush=True)
 save(path,row,p,n,seed)
 gc.collect()
if __name__=='__main__':
 for arg in sys.argv[1:]:
  if arg=='probes':
   for j,r in ((5,30),(4,24),(5,24),(4,20),(5,20)):job(1219,j,r,tries=3)
   for a in (1501,1588):
    for j in (5,4):job(a,j,6*j,tries=2)
  elif arg=='alias':
   for k in range(15):
    for a in (1501,1588):
     for K in (68,72,74):
      try:job(a,5,30,K,k)
      except Exception:traceback.print_exc()
  elif arg=='extra':
   for a in (1501,1588):
    for K in (68,72,74):
     for j,r in ((4,24),(5,20),(5,24)):job(a,j,r,K)
  else:job(*map(int,arg.split(',')))

