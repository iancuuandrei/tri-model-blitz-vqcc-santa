# SPDX-License-Identifier: Apache-2.0
"""Ten-bit positive-cone continuation with a larger copy budget."""
from cone9 import *
def fit7():
    t.manual_seed(6841);t.use_deterministic_algorithms(True)
    M=np.load('reference.npz')['v']
    u,w=overparam_psd_init(7,208,76,M,seed=42)
    u,w=cone_step(M,u,w,5400,'c208')
    for b,c,steps in [(177,72,2600),(152,68,3800),(135,66,10000)]:
        cleanup()
        u,w=cone_step(M,u,w,steps,'c'+str(b),b,c)
    for k in range(2):
        cleanup()
        u,w=cone_step(M,u,w,15500,'c135long'+str(k))
if __name__=='__main__':entry(fit7)
