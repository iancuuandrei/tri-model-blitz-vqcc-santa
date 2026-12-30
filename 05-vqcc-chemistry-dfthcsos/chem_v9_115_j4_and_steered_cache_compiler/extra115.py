# SPDX-License-Identifier: Apache-2.0
"""Full rank-limited stress passes, solely compiler experiments."""
from campaign import *
def stress(A,J,r,K=68):
 w=table(A,J,r,K)
 name=f'{A}_J{J}_r{r}_K{K}'
 for k,p,n in chunks(w,J):
  path=ROOT/('additional' if J==5 else 'steered')/name/f'angle_k_{k}.kmb'
  if path.with_suffix('.json').exists():continue
  seed=115+k*17
  q=compile_mixed(p,n,r,K,seed,1,32 if J==5 else 24,20 if J==5 else 2)
  q.update(k=k,input_sha256=digest(FILES[A].read_bytes()),table_sha256=digest(w.astype('u1').tobytes()))
  save(path,q,p,n,seed)
  gc.collect()
if __name__=='__main__':
 for arg in sys.argv[1:]:stress(*map(int,arg.split(',')))
