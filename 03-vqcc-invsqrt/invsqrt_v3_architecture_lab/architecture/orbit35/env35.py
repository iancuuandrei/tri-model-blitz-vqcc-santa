# SPDX-License-Identifier: Apache-2.0
"""InvSqrt experiment on the short divisor, with a physical middle."""
from pathlib import Path
import math,sys,os,json,hashlib
for tag in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[tag]='1'
ROOT=Path(__file__).resolve().parent
W=ROOT.parent/'council58'
sys.path[:0]=[str(W),str(W/'engine')]
import numpy as np
from short_audit import formula, front, N, batches, reference
import core
from core import ONE,K,NW
from audit_cost import count
from binary import encode
from functools import lru_cache
def read(p):return json.loads(Path(p).read_text())
def save(p,doc):
    f=ROOT/p;f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(json.dumps(doc,indent=2)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
@lru_cache(None)
def specs():
    t,q,c=formula(0)
    return t,q,np.minimum(c,60)
def delta(t):
    _,q,c=specs()
    return ((q[(t+8192)&16383]+c[(t+8192)&16383]+1)>>1)
def transform(p):
    t=p>>6
    return ((p+delta(t))<<1)+(t&1)
def sign(x,n):return (x%(1<<n)^(1<<(n-1)))-(1<<(n-1))
def price(c):
    return dict(peak=c.peak,stages=c.summary(),products=c.toffolis_exp()+c.toffolis_exp(c.rev(c.ops)))
@lru_cache(None)
def values():
    p=front(0)['p'].astype(np.int64)
    occ=np.zeros(1<<20,np.uint8);occ[p]=1
    return sign(np.flatnonzero(occ),20)

