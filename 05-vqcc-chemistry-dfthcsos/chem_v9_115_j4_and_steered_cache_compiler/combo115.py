# SPDX-License-Identifier: Apache-2.0
"""Run the read-only #103 combo engine with the J-dependent wire limit."""
import inspect
import core115 as c
from fast115 import verify
c.check=verify
ct=c.ct
# The upstream early exit is fixed at the J=5 threshold. The allocator
# below it already computes both the dedicated and encoded counts from J.
func=inspect.getsource(ct.compile_47_combo)
assert func.count('if C_hi > 76:')==1
func=func.replace('for trial in range(16):','for trial in range(1):')
# The final greedy batch can borrow address wires. A terminal mask must
# leave them clean before reverse HMR, even if a GF(2) schedule exists.
func=func.replace('st_test = state_A.copy()', 'if any(w & ((1 << first_scr) - 1) for w in cand_term): continue\n                st_test = state_A.copy()')
ns=vars(ct).copy()
exec(compile(func.replace('if C_hi > 76:', 'if C_hi > 128 - ns - brot * J - 6:'),'combo_J_dependent','exec'),ns)
combo=ns['compile_47_combo']
original=ct._lib.solve_pairs_l15_group
def compact(L,m,d,t,bw,phi,seed,restarts,*args):
 if t>min(17,L+2) or t<max(1,L-5):return 0
 return original(L,m,d,t,8,phi,seed,1,*args)
ct._lib.solve_pairs_l15_group=compact
def sweep(a,j,limit=99):
 for k,p,n in c.chunks(c.load(a),j):
  if k>=limit:break
  path=c.ROOT/f'combo/{a}_J{j}/angle_k_{k}.kmb'
  if path.with_suffix('.json').exists():continue
  seed=115+17*k
  try:
   row=combo(p,n,J=j,seed=seed,group_sizes=[7]*5 if j==3 and a==1219 else [8]*5,
     carrier_mode=True,beam_w=8,restarts=1,verify=False)
   row.update(k=k,input_sha256=c.digest(c.FILES[a].read_bytes()))
   print('candidate',a,j,k,row['ccx'],row['elapsed_s'],row['n_enc_lo'],flush=True)
   c.save(path,row,p,n,seed)
   c.gc.collect()
  except Exception:c.traceback.print_exc()
if __name__=='__main__':
 for arg in c.sys.argv[1:]:sweep(*map(int,arg.split(',')))


