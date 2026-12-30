# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Specialized exact fast path for identical parity maps on both endpoints."""
import ctypes as ct
from pathlib import Path
import numpy as np
from codes import lookup,parity,solve as original
lib=ct.CDLL(str(Path(__file__).with_name(('pair96.dll' if __import__('os').name=='nt' else 'pair96.so'))))
lib.ten.argtypes=[ct.c_int]*2+[ct.c_void_p]*7+[ct.c_int,ct.c_double]
def solve(q,g,h,P,k,goals=None,radius=6,floor=.03):
    if q.shape[1]!=10 or not np.array_equal(P[:5],P[5:]):
        return original(q,g,h,P,k,goals,radius,floor)
    q=np.ascontiguousarray(q,'u1');g=np.ascontiguousarray(g,'f8');h=np.ascontiguousarray(h,'f8')
    n=len(q)
    tbl=np.ascontiguousarray(lookup(P[:5]),'u2')
    assert tbl.shape==(5,64) and tbl.max()<1<<k and g.shape==h.shape==q.shape and np.all(q>>6==(q>>5)&1)
    out=np.empty_like(q)
    price=np.empty((n,1<<k) if goals is None else n,'f8')
    if goals is not None:
        goals=np.ascontiguousarray(goals,'u2');assert goals.shape==(n,) and goals.max()<1<<k
    code=lib.ten(n,k,q.ctypes.data,g.ctypes.data,h.ctypes.data,tbl.ctypes.data,price.ctypes.data,None if goals is None else goals.ctypes.data,out.ctypes.data,radius,floor)
    if code or (goals is None and price.max()>1e90):
        if radius!=63:return solve(q,g,h,P,k,goals,63,floor)
        raise ValueError(code)
    if goals is None:return price
    assert np.array_equal(parity(out,P),goals)
    return out,price

