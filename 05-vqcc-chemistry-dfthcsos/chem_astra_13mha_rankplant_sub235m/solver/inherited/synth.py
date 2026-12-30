# SPDX-License-Identifier: Apache-2.0
"""Build a cache of address functions, fit mixed planes and emit source plans."""
from group import *

A=1219
ALL=(1<<A)-1
AH=(1<<76)-1
AL=(1<<15)-1
CODED=[2,3,4,6,8,9,10,12,13,14]
def pack(a):return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
def wordcols(d):
    return [pack((d[:,j]>>t)&1) for j in range(5) for t in range(7)]
def deadmask(w,tree):
    live=np.zeros((A,76),bool);live[:,0]=1
    out=np.zeros_like(w,bool)
    for i,(a,b) in enumerate(tree):
        out[:,i]=~live[:,a]
        live[:,b]=live[:,a] & (w[:,i]%64!=0)
        live[:,a]&=w[:,i]%64!=32
    return out
