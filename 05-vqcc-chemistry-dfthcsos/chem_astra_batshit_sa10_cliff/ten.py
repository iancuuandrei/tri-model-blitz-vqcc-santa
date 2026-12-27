# SPDX-License-Identifier: Apache-2.0
"""Continue the 10-bit grid past the initial 20.67 mHa stopping point."""
from discrete import *
from promote import fromref
from canonical import run as canonicalize
from screen import screen
def ten():
    src='r3b316c139_s3_fix10_pol_sparse'
    for k in range(2):
        out=src+'_more'
        polish(src,out,10,iters=24,cycles=5,pen=1.6e-6)
        name,rep=fromref(out,10,force=True)
        if rep['passed_screen'] and rep['lambda_eff']<47.5:
            canonicalize(name,10,'clean10')
            break
        src=out
if __name__=='__main__':ten()

