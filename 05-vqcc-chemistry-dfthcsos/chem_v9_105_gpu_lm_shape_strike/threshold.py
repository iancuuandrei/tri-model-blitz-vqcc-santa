# SPDX-License-Identifier: Apache-2.0
"""Extend the strongest low-cost shape at the remaining normalization margin."""
from finalists import *
def close():
    p=Problem()
    shape=(24,63,24)
    u,w=bestfit(*shape)
    log('threshold',shape=list(shape))
    # Stay close to the observed margin and evaluate the exact gap retraction.
    u,w,v=signed(p,u,w,'threshold24',315,5.25e-7,eps=5.e-5)
    if v['lambda_eff']>=47. or v['e_c_mHa']>13.49:
        beta=6.9e-7 if v['lambda_eff']>=46.996 else 5.3e-7
        u,w,v=signed(p,u,w,'threshold24_extra',112,beta,eps=5.e-5)
    if v['lambda_eff']>=47:
        fit(p,u,w,'normalization24',42,[(1.,9e-7,5e-5,120)])
if __name__=='__main__':
    start()
    try:close()
    finally:finish()

