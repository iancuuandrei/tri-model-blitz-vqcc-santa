# SPDX-License-Identifier: Apache-2.0
from common import *
for n in names:
 f=load(n);q=f['angle_words'];dead=comp.compute_givens_deadmask(q,f['tree_edges'])
 st=h.compute_schur_stiffness(q,f['tree_edges'],f['W'])
 cost=h._bit_flip_cost_table(st,dead)
 np.save(n+'.cost.npy',cost)
 print(n,st.mean(),flush=True)

