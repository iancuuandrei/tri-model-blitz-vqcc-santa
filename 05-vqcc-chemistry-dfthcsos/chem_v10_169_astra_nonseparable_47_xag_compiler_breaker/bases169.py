# SPDX-License-Identifier: Apache-2.0
from extra169 import *
from cache169 import compile_cache89_153 as comp
if __name__=='__main__':
    for A,n in [(1297,22),(1408,15),(1219,26)]:
        w=load_candidate_input({1297:Z,1408:sources[1],1219:sources[3]}[A])[0][:A]
        x,y=pair(w,1)
        try:
            if A==1219:
                from fold169 import qfold
                out=qfold(x,y)
                if out:bench('fold1219_B1',x,y,out)
                continue
            out=comp(x,y,mode='planted',n_pref_lock=n,seed=173,dt_targets=[18,16],prefix_budget=55000000,debug=True)
            print(A,out[1],flush=True)
            bench(f'order{A}_B1',x,y,out)
        except Exception:
            import traceback
            traceback.print_exc()
