# SPDX-License-Identifier: Apache-2.0
"""Independent re-annealing control alongside the fully discrete shrink path."""
from thermal import *
def reduce():
    M,A,G,D=reference()
    q,W,E=load_grid('reheat170')
    for b,c in [(150,51),(135,49),(127,48)]:
        q,W=prune(q,W,E,b)
        W=cuts(q,W,E,c)
        print('after deletion',b,exact(q,W,E,M),flush=True)
        q,W=cool(M,D,q,W,E,'reheat'+str(b),48,133,.80,1.05e-6,9.,2200)
        clear()
if __name__=='__main__':
    init()
    reduce()
