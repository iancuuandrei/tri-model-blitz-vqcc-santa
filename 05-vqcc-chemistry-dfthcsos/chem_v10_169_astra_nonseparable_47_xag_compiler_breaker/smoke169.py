# SPDX-License-Identifier: Apache-2.0
from v10_compiler_v169 import *
from bench169 import make_pure_l15_pair,make_car5_quad_rows
A=1219
cq=make_car5_quad_rows(A).astype(np.uint8)<<6
x,y=[u^cq for u in make_pure_l15_pair(A,m=18,seed=172901)]
np.save('fresh18.npy',np.hstack([x,y]))
main(['--input','fresh18.npy','--out','fresh18','--batches','1','--fast'])
