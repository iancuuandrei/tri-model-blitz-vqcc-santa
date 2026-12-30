# SPDX-License-Identifier: Apache-2.0
"""Re-emit any saved loader and compare every byte. One invocation per case."""
from core115 import *
def replay(path):
 path=ROOT/path
 row=json.loads(path.with_suffix('.json').read_text())
 a,j,k,seed=row['A'],row['J'],row['k'],row['seed']
 assert digest(FILES[a].read_bytes())==row['input_sha256']
 if row['engine']=='steered_permutation_47':
  from emit115 import table,compile_mixed
  K=row['K'] if row['shared'] else None
  w=table(a,j,row['r'],K)
  assert digest(w.astype('u1').tobytes())==row['table_sha256']
  _,p,n=list(chunks(w,j))[k]
  new=compile_mixed(p,n,row['r'],K,seed,row['tries'],row.get('swaps',24),row.get('search',2))
 else:
  _,p,n=list(chunks(load(a),j))[k]
  if row['engine']=='47_combo_hmr':
   from combo115 import combo
   new=combo(p,n,J=j,seed=seed,group_sizes=row['group_sizes'],carrier_mode=True,beam_w=8,restarts=1,verify=False)
  else:
   if j==5 or (a==1219 and ((j==3 and k>=2) or (j==4 and k>=6))) or (a==1840 and j==4 and k>=15):
    import runplane
   elif not (a==1501 and j==4 and k<5):
    import run115
    if a==1219 and j==4:
     def original_beam(m,d,dt,bw,phi,sd,reps,nt,*args):
      if dt>min(20,(m+8)//2) or (k>=4 and 2*dt<m-4):return 0
      return run115.pairs(m,d,dt,10,phi,sd,1,1,*args)
     ct._lib.solve_pairs_l7_fwht=original_beam
   new=ct.compile_dynamic_38(p,n,J=j,seed=seed,n_threads=1,carrier_mode=True,beam_w=20,restarts=1,verify=False)
 raw=new['kmb']
 assert raw==path.read_bytes() and digest(raw)==row['verify']['sha256']
 from fast115 import verify
 v=verify(raw,p,n,seed,strict=True)
 assert v['ccx']==row['ccx']
 print('PASS',path.name,digest(raw),v['ccx'],peak())
if __name__=='__main__':replay(sys.argv[1])
