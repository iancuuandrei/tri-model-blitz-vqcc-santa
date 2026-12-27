# SPDX-License-Identifier: Apache-2.0
"""Retain the inner state-preparation cliff at the first qualifying B."""
from cone9 import *
def tighten():
    t.manual_seed(6841);t.use_deterministic_algorithms(True)
    M=np.load('reference.npz')['v']
    u,w=loadvw('p133long1')
    u,w=cone_step(M,u,w,11200,'p129',129,48)
    cleanup()
    u,w=cone_step(M,u,w,14400,'p129long')
if __name__=='__main__':entry(tighten)
