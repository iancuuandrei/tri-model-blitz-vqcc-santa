# SPDX-License-Identifier: Apache-2.0
# Modified for the cold ADMM study. See NOTICE.wave10.
"""Exact offset projection and constrained one-body coordinate refinement."""

from refine import *
from offset import signed_offsets

from pathlib import Path
import json
def one(A,Y,o0,b,stride,chain,rounds,counts):
    H=A-unpack(o0@Y)
    d,V=np.linalg.eigh(H)
    a=encode(V.T)
    dz=2*np.pi/(1<<b)
    active=np.zeros((n,n));active[:,0]=1.
    amp=np.empty_like(a)
    for k,(p,q) in enumerate(edges):
        amp[:,k]=active[:,p]
        active[:,q]=active[:,p]*np.sin(a[:,k])
        active[:,p]*=np.cos(a[:,k])
    assert not counts and np.all(stride==1)
    origin=0

    q=(np.rint((a/dz-origin)/stride).astype(np.int64)*stride+origin)%(1<<b)
    first=assignment(H,from_words(q,b))
    q,e=polish(H,q,b,steps=49,seed=192,stride=stride)
    trace=[float(first),float(e)]
    print('one',trace,flush=True)
    o=o0.copy()
    for k in range(rounds):
        if e<.01895:break
        row=from_words(q,b)
        _,o=offsets(A,Y,o,row,o0,ridge=.0004 if k<5 else .00008)
        H=A-unpack(o@Y)
        q,e=polish(H,q,b,steps=13,seed=193+k,stride=stride)
        trace.append(float(e))


    return o,q,trace




