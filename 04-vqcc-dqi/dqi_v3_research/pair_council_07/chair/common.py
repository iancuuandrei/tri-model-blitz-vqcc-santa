# SPDX-License-Identifier: Apache-2.0
"""Fixed local suite. Other rounds are read-only."""
from pathlib import Path
import sys,ctypes as C,hashlib,time,json
import numpy as np
import psutil
HOME=Path(__file__).resolve().parents[1]
R6=HOME.parent/'pair_council_06'
R5=HOME.parent/'pair_council_05'
R3=HOME.parent/'pair_council_03'
R2=HOME.parent/'pair_council_02'
sys.path.insert(0,str(R6/'chair'))
from tower import fixtures,COORD,ELEM,ordered,BASIS
from fixtures import sha,pack,unpack,mul,matrix_ops,load
from check import terms,vmul
from archive7 import write
def peak():return int(psutil.Process().memory_info().peak_wset)
def inp(fast):
    x=fixtures(fast)
    if fast:return np.vstack((x[:114],x[2165:2237],x[-80:]))
    info=load(R6/'receipts'/'tower.json')
    assert sha(x)==info['sha_pairs'] and len(x)==116993
    return x
def call(fn,*vs):
    fn.argtypes=[C.c_int]+[C.c_void_p]*len(vs)
    assert all(v.flags.c_contiguous for v in vs)
    rc=fn(len(vs[0]),*(v.ctypes.data for v in vs))
    assert rc==0,(fn,rc)
def dll(name):
    return C.CDLL(str(HOME/'tmp'/(name+'.dll')))
def get_tower_ref():
    info=load(R6/'receipts'/'tower.json')
    a=np.load(R6/'tmp'/'tower9.npy',allow_pickle=False,mmap_mode='r')
    assert hashlib.sha256(memoryview(a)).hexdigest()==info['sha_h9']
    return a
def mixed_ops():
    # Moving from S to mixed moments in descending degree preserves all sources.
    return [(i-7*(j-k),i) for i in range(69,-1,-1) for j in [i//8]
            for k in range(j) if k&j==k]
def mixed(s,reverse=False):
    a=s.copy();steps=mixed_ops()
    for i,j in (reversed(steps) if reverse else steps):a[:,j]^=a[:,i]
    return a
