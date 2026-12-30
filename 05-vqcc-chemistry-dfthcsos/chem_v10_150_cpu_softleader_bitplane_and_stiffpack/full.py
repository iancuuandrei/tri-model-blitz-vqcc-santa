# SPDX-License-Identifier: Apache-2.0
from common150 import *
import roll150 as l
from car5_quad_143 import make_car5_quad_rows
from bench_price_table_140 import make_zc_dense_pair
def do(k):
 A,i,s=map(int,k.split('_')[1:])
 if A==1473:
  t=np.load(w/'chem/tune_mix_top_11_26.npz')['angle_words'].astype('u1')
  y=t[:,5*i:5*i+5].copy()
  x=t[:,5*i-5:5*i].copy() if i else np.zeros_like(y)
 else:
  z=make_zc_dense_pair(A,1400)[0]
  y=z^(make_car5_quad_rows(A)<<6).astype('u1')
  x=np.zeros_like(y)
 raw,meta,md=l.compile_cache89_143(x,y,mode='planted' if i else 'strict',seed=s,max_gap_lock=22,stream_budget=180000,prefix_budget=3000000,max_ccz=4,n_keep_anc=4,cut=None,debug=True)
 print(meta,flush=True)
 save(k,x,y,raw,meta,md)
run(sys.argv[1:],do)



