# SPDX-License-Identifier: Apache-2.0
from floor169 import *
from bench169 import bench
if __name__=='__main__':
    for k in [10,12]:
        x,y=pair(load_candidate_input(Z)[0],k)
        out=compile_47_l12_deep_166(x,y)
        print(k,out and out[1],flush=True)
        if out:bench(f'fixed_B{k}',x,y,out)
