# SPDX-License-Identifier: Apache-2.0
"""FeMoCo data in an orthonormal basis for Sym(76), and Givens chart."""
from pathlib import Path
from functools import lru_cache
import io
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

@lru_cache(maxsize=1)
def problem():
    if (HERE / 'reference.npz').exists():
        return dict(np.load(io.BytesIO((HERE / 'reference.npz').read_bytes())))
    # Read-only acceleration for the first fit. make_reference regenerates from FCIDUMP.
    with np.load(PROJECT / "moonshot_dfthcsos/femoco_cache.npz") as data:
        h = data['h1_thc'] - (113/2) * data['S'] + np.eye(N)*float(data['beta_1'])
        const = -22140.27335 - float(data['ecore']) + 113*float(data['beta_1'])
    return dict(G=np.load(PROJECT / "moonshot_dfthcsos/femoco_eigh.npz")['G_target'], h=h, const=const)

def make_reference():
    sys.path.insert(0,str(VERIFIERS))
    from dfthcsos.verify import load_inputs
    z = load_inputs(PROJECT / 'data/official/sample_submission/dfthcsos/submission.npz')
    M = z.ref['tei'][i[:,None],j[:,None],i,j]
    shift = np.outer(z.S[i,j], i==j)
    G = ((M + .5 * (shift + shift.T))*scale)*scale[:,None]
    h = z.ref['h1_thc'] - z.ref['electrons']*.5*z.S + z.beta_1*np.eye(N)
    const = z.energy_upper - float(z.ref['ecore']) + z.ref['electrons']*z.beta_1
    print('Official G,h,c', np.linalg.norm(G), np.linalg.norm(h), const)
    np.savez(HERE / 'reference.npz', G=G,h=h,const=const)
    if (PROJECT / 'moonshot_dfthcsos/femoco_eigh.npz').exists():
        print('cache G deviation', np.linalg.norm(G - np.load(PROJECT / 'moonshot_dfthcsos/femoco_eigh.npz')['G_target']))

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

if __name__ == '__main__':
    make_reference()
