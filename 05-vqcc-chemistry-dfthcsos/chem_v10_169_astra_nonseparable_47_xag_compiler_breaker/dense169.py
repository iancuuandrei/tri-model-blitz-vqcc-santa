# SPDX-License-Identifier: Apache-2.0
from joint import *
from bench169 import bench
def dense(x,y):
    for sd in (169,166,153,1210,1207):
        try:
            out=compile_cache89_153(x,y,mode="planted",seed=sd,dt_targets=[18,16],max_gap_lock=26,prefix_budget=45000000)
            print(sd,out[1]['expected_one_way'],flush=True)
            if out[1]['expected_one_way']<=270:return out
        except Exception as e:print(type(e),e,flush=True)
    return None
if __name__=='__main__':
    w=np.load('trial8.npy')
    for k in (3,6,9):
        x,y=pair(w,k)
        if k in [6,9]:
            from cache169 import compile_cache89_153 as comp
            out=comp(x,y,mode="planted",n_pref_lock=11,seed=169+k,dt_targets=[18,16],prefix_budget=35000000)
            bench(f'order_B{k}',x,y,out)
        else:
            out=dense(x,y)
            if out is not None:bench(f'dense_B{k}',x,y,out)

