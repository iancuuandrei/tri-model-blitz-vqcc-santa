# SPDX-License-Identifier: Apache-2.0
"""FeMoCo data in an orthonormal basis for Sym(76), and Givens chart."""
from pathlib import Path
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
VERIFIERS = PROJECT / "data/official/verifiers"
N = 76
i, j = np.tril_indices(N)
P = len(i)
scale = np.where(i == j, 1., np.sqrt(2.))
index = np.empty((N,N), np.int64)
index[i,j] = index[j,i] = np.arange(P)
step = np.pi/64.

def pack(u):
    return u[...,i]*u[...,j]*scale

def square(x):
    return (x/scale)[...,index]

def factors(u,w):
    return (w.swapaxes(-1,-2) @ pack(u)).reshape(-1,P)

def exact(u,w,G):
    v = factors(u,w)
    return np.linalg.norm(v.T@v-G)

def tree(permutation=None):
    if permutation is None:
        permutation=np.arange(N)
    assert permutation[0]==0
    return np.array([(permutation[a],permutation[a+span]) for span in (1,2,4,8,16,32,64)
                     for a in range(min(span,N-span))],dtype=np.int64)

def encode(u,edges):
    t = np.empty((*u.shape[:-1],N-1))
    u = u.copy()
    for k in reversed(range(N-1)):
        a,b = edges[k]
        x,y = u[...,a], u[...,b]
        theta = np.arctan2(y,x) % np.pi
        t[...,k] = theta
        u[...,a] = x*np.cos(theta)+y*np.sin(theta)
    return t

def decode(t,edges):
    u = np.zeros((*t.shape[:-1],N))
    u[...,0] = 1.
    co,si = np.cos(t),np.sin(t)
    for k,(a,b) in enumerate(edges):
        u[...,b]=u[...,a]*si[...,k]
        u[...,a]*=co[...,k]
    return u

def canonical(t,edges):
    """Signed subtree radii absorb multiples of pi into the preceding rotation."""
    return np.rint(encode(decode(t,edges), edges)/step).astype(np.int64) % 128

