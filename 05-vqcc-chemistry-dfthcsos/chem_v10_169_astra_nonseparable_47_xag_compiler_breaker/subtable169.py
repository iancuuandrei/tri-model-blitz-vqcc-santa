# SPDX-License-Identifier: Apache-2.0
from fold169 import *
from car5_quad_143 import convert_words_to_car5,make_car5_quad_rows
def run():
    w,fac,_=load_candidate_input(Z)
    tree=fac['tree_edges']
    quad,diff=convert_words_to_car5(w,tree,make_car5_quad_rows(len(w)))
    assert diff<1e-14
    dead=compute_givens_deadmask(quad,tree)
    print('quad',diff,int(dead[:,:5].sum()),[inspect_batch_v166(*pair(quad,k))['m'] for k in range(15)],flush=True)
    for k in [1,4,0]:
        x,y=pair(quad if k==0 else w,k)
        if k==0:
            y=y.copy()
            y[dead[:,:5]]&=96
            q=quad.copy()
            q[:,:5]=y
            assert np.array_equal(dead,compute_givens_deadmask(q,tree))
            ref=dm.reconstruct_u_vectors(quad/64.,tree)
            assert np.max(abs(ref-dm.reconstruct_u_vectors(q/64.,tree)))<1e-14
            # A strict high basis has fewer slots than a trajectory using five carriers.
            # Use cache89 with a bounded prefix search and rolling carrier cleanup.
            out=compile_cache89_153(x,y,mode='strict',seed=1210,cut=19,max_gap_lock=19,prefix_budget=2500000,use_rolling_b0=True)
            out[1].update(carrier_diff=diff,b0_dead=int(dead[:,:5].sum()))
        else:out=qfold(x,y)
        if out:bench(f'subtable_B{k}',x,y,out)
if __name__=='__main__':run()
