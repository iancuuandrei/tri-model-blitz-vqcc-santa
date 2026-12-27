# SPDX-License-Identifier: Apache-2.0
"""Alternate discrete updates, sparse weights, and a new identity-offset optimum."""
from discrete import *
from promote import fromref
def lower():
    for k in (11,10):
        src=f'r3b316c139_s3_fix{k}_pol'
        out=src+'_sparse'
        polish(src,out,k,iters=24,cycles=4,pen=1.5e-6)
        fromref(out,k,force=True)
if __name__=='__main__':lower()

