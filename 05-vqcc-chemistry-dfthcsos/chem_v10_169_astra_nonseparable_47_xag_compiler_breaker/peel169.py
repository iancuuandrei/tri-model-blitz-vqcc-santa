# SPDX-License-Identifier: Apache-2.0
from bench169 import *
from fold169 import qfold
def peel18(x,y,seed=169):
    assert inspect_batch_v166(x,y)['m']==18
    cand=[]
    for p in (3,2,0):
        out=compile_gentle_47_global_166(x,y,peel_count=p,stage_plans=[[6,6,6],[7,6,5],[8,6,4]],seed=seed)
        if out:cand.append(out)
    return min(cand,key=lambda q:q[1]['expected_one_way']) if cand else None
if __name__=='__main__':
    for A in [1219,1297,1408,1473,1501]:
        cq=make_car5_quad_rows(A).astype(np.uint8)<<6
        x,y=[u^cq for u in make_pure_l15_pair(A,m=18,seed=1690+A)]
        out=peel18(x,y)
        print(A,out and out[1],flush=True)
        if out:bench(f'peel18_{A}',x,y,out)
