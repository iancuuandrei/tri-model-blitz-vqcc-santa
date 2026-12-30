# SPDX-License-Identifier: Apache-2.0
from dense169 import *
def joined():
    w=np.load('trial8.npy')
    for k in (10,12,14):
        path=Path(f'bench/matched_B{k}.npz')
        if path.exists():
            a=np.load(path)
            w[:,k*5-5:k*5]=a['prev']
            w[:,k*5:k*5+5]=a['nxt']
    return w
if __name__=='__main__':
    w=joined()
    for k in (13,):
        x,y=pair(w,k)
        for sd in (179,169,166,153):
            out=compile_cache89_153(x,y,mode="planted",seed=sd,dt_targets=[18,16],max_gap_lock=26,prefix_budget=150000000,debug=True)
            print(sd,out[1],flush=True)
            if out[1]['expected_one_way']<=270:
                bench(f'dense_B{k}',x,y,out)
                break
