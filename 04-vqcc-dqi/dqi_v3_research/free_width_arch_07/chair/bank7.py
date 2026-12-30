# SPDX-License-Identifier: Apache-2.0
"""Stream a polarized family through transient H taps. No persistent
products. Reuse the Apache-2.0 tensor construction from source76."""
from local7 import *
from rows35 import pa
from pivot import xorprod
from functools import cache
import importlib.util
def local_tensor():
    path=OLD6.parent/'source76'/'tensor.py'
    spec=importlib.util.spec_from_file_location('dqi_local_mixed_tensor',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
tt=local_tensor()
@cache
def plan():
    groups,_=tt.lift()
    lin=tt.check(sum(groups,[]))
    cross,lhs,rhs=groups
    assert list(map(len,groups))==[25,17,17]
    return (cross,lhs,[(x>>12,y>>12,w) for x,y,w in rhs],lin[:12],lin[12:])
def share(s,x,dests,terms,lin):
    n=len(dests)
    assert n>0
    for v in dests:s.xor_linear_cols(x,v,lin)
    mask=sum(1<<(12*j) for j in range(n))
    s.emit_mixed(x,sum(dests,[]),[(u,v,mask*w) for u,v,w in terms])
def square_pair(s,z,L,M,dst,compressed):
    if not compressed:
        ag.times_square(s,z,L,dst[0]);ag.times_square(s,z,M,dst[1]);return
    cross,left,right,lin1,lin2=plan()
    start=s.t_count()
    ops=ag.square_ops()
    s.apply_linear(z,ops)
    share(s,z,dst,right,lin2)
    s.emit_mixed(L+z,dst[0],cross)
    s.emit_mixed(M+z,dst[1],cross)
    s.apply_linear(z,ops[::-1])
    assert s.t_count()-start==67
def settle(s,L,M,H,taps):
    if not taps:return
    cross,left,right,lin1,lin2=plan()
    start=s.t_count()
    for idx,word in enumerate((L,M)):
        share(s,word,[H[2*j+idx] for j in taps],left,lin1)
    assert s.t_count()-start==34
