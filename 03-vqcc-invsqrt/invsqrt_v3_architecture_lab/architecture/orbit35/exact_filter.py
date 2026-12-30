# SPDX-License-Identifier: Apache-2.0
"""Exact search for a sparse error set of an affine selector on <=128 rows."""
from env35 import *
import ctypes as ct
from synth import pack
def select(X,y,rng=None,n_trials=0,threshold=29,cap=4096):
    m,n=X.shape
    if m>128:return []
    dll=ct.CDLL(str(ROOT/'nearest.dll'))
    void=ct.c_void_p
    dll.nearest.argtypes=[void,void,ct.c_uint,ct.c_uint,ct.c_uint,ct.c_uint,void]
    dll.nearest.restype=ct.c_uint
    a=np.packbits(np.pad(X.T,((0,0),(0,128-m))),axis=1,bitorder='little').copy()
    t=np.packbits(np.pad(y,(0,128-m)),bitorder='little').copy()
    out=np.zeros(cap,np.uint32)
    assert np.all(X[:,0]) and a.nbytes==n*16
    count=dll.nearest(a.ctypes.data,t.ctypes.data,n,m,threshold,len(out),out.ctypes.data)
    cols=[pack(z) for z in X.T]
    target=pack(y)
    choices=[]
    for h in out[:count]:
        z=int(h);err=target
        while z:
            p=z&-z
            err^=cols[p.bit_length()-1];z^=p
        assert err.bit_count()<=threshold
        choices.append((err.bit_count(),int(h),err))
    return sorted(choices)
