# SPDX-License-Identifier: Apache-2.0
from common150 import *
import priority66_143 as p
from car5_quad_143 import make_car5_quad_rows
from bench_price_table_140 import make_pure_l15_pair,make_omitted_pair
from t_hyperplane_140 import contract_general,detect_invariant_controls,synthesize_word_basis_transform,pack_bits_35,unpack_bits_35
def fixture(A,L,m):
 cq=(make_car5_quad_rows(A)<<6).astype('u1')
 def gen(seed):
  return make_pure_l15_pair(A,m=m,seed=seed) if L==15 else make_omitted_pair(A,m=m,L_target=L,seed=seed)
 u,v=gen(1400+10*L+m)
 if m==30:
  # Two independent absolute low-L leaders, same sign gauge, no shared data bits.
  u2,v2=gen(7400+10*L+m)
  x,y=u^v^cq,u2^v2^cq
  assert all(len(contract_general(z,4)[4])==L for z in [x,y])
 else:x,y=u^cq,v^cq
 assert all(np.any((x^y)>>j&1,axis=0).sum()==max(0,min(5,m-(5-j)*5)) for j in range(6))
 return x,y
def four(x,y,L,m,option=0):
 A=len(x)
 det=detect_invariant_controls(x,y,low_bits=4)
 zero=det['is_zero_carrier']
 ctrls=[96<<(7*j) for j in range(5)] if zero else det['planted_high_masks']
 assert len(ctrls)==5
 ops,wires,M=synthesize_word_basis_transform(ctrls,n_word_bits=35,word_offset=11)
 dt=pack_bits_35((unpack_bits_35(x^y)@M.T)&1,j=5)
 xp=(unpack_bits_35(x)@M.T)&1
 ph=[(qw,p.pack(xp[::16,qw-11])) for qw in wires]
 full=contract_general(dt,4)
 X,fan,_,_,act=full
 assert len(fan)==m and len(act)==L
 if A%16==1:X=X[:-1]
 grp={15:p.G555,14:[p.G555[0],p.G555[1],[5,6,9,10]],13:[[1,2,3,7,11],[4,8,12,13],[5,6,9,10]],12:[[1,3,5,7],[2,4,8,6],[10,12,14,15]]}[L]
 if option==1 or (not option and L==12 and m<=24) or (not option and L==13 and m<=22):
  grp={12:[p.P66,p.Q66],13:[p.P66,[8,6,9,10,12,11,13]],14:[p.P66,[8,6,9,10,12,11,13,14]],15:[list(range(1,8)),[8,9,10,12,11,13,14,15]]}[L]
 ls=[[i for i in gs if i not in (1,2,4,8)] for gs in grp]
 stages=[];dims=[]
 for gi,gs in enumerate(grp):
  basis=[1<<i for i in gs]
  closed=all(i|j in act for i in gs for j in gs)
  top=m//2+len(gs)+2
  sol=p.solve_block_plane143(X[:,gs],fan,list(range(top,0,-1)),allowed_masks=None if closed else tuple(act),basis_masks=basis,seed=150+gi,bw=7,tries=2)
  if sol is None:
   # Exact matching, allowing a spill only if included in the synthesized low basis
   import itertools
   pair=next((z for z in itertools.permutations(gs) if all(i|j in act for i,j in zip(z[::2],z[1::2]))),None)
   if pair is None: raise ValueError('no matching')
   stages.append([(o,1<<i,1<<j if j else 0,p.pack(X[:,i,r]),p.pack(X[:,j,r]) if j else 0) for r,o in enumerate(fan) for i,j in itertools.zip_longest(pair[::2],pair[1::2],fillvalue=0)])
   dims.append(len(gs)*m-2*len(stages[-1]))
  else:
   stages.append(p._mapped_pairs(sol[0],basis));dims.append(sol[1])
 print('4|7',grp,dims,flush=True)
 out=p.emit_staged_47_143(dt,full,stages,ls,borrow_wires=wires if zero else [],planted_high=[] if zero else ph,word_cx_ops=ops,gl11_cx_ops=[],use_t_post=A%16==1,seed=150)
 if out is None:raise ValueError('failed schedule')
 raw,meta=out
 meta.update(plan=grp,dts=dims)
 return raw,meta,'sign' if zero else 'trajectory'

def actual(k):
 tag,method,name,kk,m=k.split('_')
 src='_'.join(k.split('_')[1:])
 q=np.load('chem/'+src+'.npz')['angle_words']
 assert g.sha256_bytes(q.tobytes())==json.load(open('chem/'+src+'.json'))['sha256']
 idx=5*int(kk);x=q[:,idx-5:idx].copy();y=q[:,idx:idx+5].copy()
 raw,meta,md=four(x,y,15,int(m))
 save(k,x,y,raw,meta,md,{'source':src})
run(sys.argv[1:],actual)
