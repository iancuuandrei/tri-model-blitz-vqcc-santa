# SPDX-License-Identifier: Apache-2.0
"""Pack the checked official coefficients into an orthonormal pair basis."""
import os
from pathlib import Path
import numpy as np
import sys
infra = Path(os.environ["VERIFY"]).parent / 'scoreinfra'
sys.path.insert(0,str(infra))
import reference
from dfthc_math import symmetric_from_lower

N=76
P,Q=np.tril_indices(N)
D=len(P)
SCALE=np.where(P==Q,1.,np.sqrt(2.))
def pack(x):
    return x[...,P,Q]*SCALE

def unpack(x):
    y=np.zeros((*x.shape[:-1],N,N))
    y[...,Q,P]=y[...,P,Q]=x/SCALE
    return y

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def setup():
    samples=Path(os.environ["SAMPLE"])/'submission.npz'
    f=np.load(samples)
    p=reference.load_fixed_shifts()
    s=symmetric_from_lower(p["Hsym_lower"],N).astype(float)
    beta=float(p["H1_I"])-.5*np.trace(s)
    ref=reference.load_reference(reference.check_fcidump())
    v=ref["tei"][P[:,None],Q[:,None],P,Q].astype(float)
    v*=SCALE[:,None]
    v*=SCALE
    eye=pack(np.eye(N))
    v+=.5*(np.outer(pack(s),eye)+np.outer(eye,pack(s)))
    h1=ref["oei"]-.5*np.einsum("prrq->pq",ref["tei"].astype(float))-56.5*s+beta*np.eye(N)
    gap0=reference.UPPER_ENERGY-ref["ecore"]+113*beta
    w=f["W"].astype(float)
    np.savez("problem.npz",v=v,h1=h1,gap0=gap0,w=w,o=f["H2_I"]-w.sum(1),
             u=unit(f["U"].astype(float)),edges=f["tree_edges"],words=f["angle_words"],**p)
    print("Pair-space input prepared",np.linalg.norm(v),np.linalg.norm(h1),gap0,flush=True)

if __name__=="__main__":
    setup()
