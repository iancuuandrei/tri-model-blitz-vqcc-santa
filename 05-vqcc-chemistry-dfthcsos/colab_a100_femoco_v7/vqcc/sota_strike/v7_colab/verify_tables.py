# SPDX-License-Identifier: Apache-2.0
"""Independent row reduction, fan-map decoding and hard-constraint replay."""
import csv, json, hashlib, sys, os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from schedule import plant_sign_gauge
HERE=Path(__file__).resolve().parent

def rank(items):
    # This implementation eliminates truth rows, unlike the producer which
    # packs full truth columns. All arithmetic is XOR.
    basis={}
    for x in map(int,items):
        while x:
            pivot=x&-x
            if pivot not in basis:
                basis[pivot]=x
                break
            x^=basis[pivot]
    return len(basis)

def physical(q):
    words=q.reshape(len(q),15,5).astype(np.int64)
    x=words@(1<<(7*np.arange(5)))
    return x^np.c_[np.zeros(len(x),dtype=np.int64),x[:,:-1]]

def ranks(q,bank):
    y=physical(q)
    addr=np.arange(len(y))
    delta=y^y[addr-addr%bank]^y[addr%bank]^y[:1]
    return [rank(col) for col in delta.T]

def check_file(path):
    from certify import verify_release
    return verify_release(Path(path),repeat=True)

if __name__=='__main__':
    from variants import audit
    audit()
