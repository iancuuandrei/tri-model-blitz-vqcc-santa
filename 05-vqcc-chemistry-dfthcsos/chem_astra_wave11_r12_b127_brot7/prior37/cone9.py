# SPDX-License-Identifier: Apache-2.0
"""Independent 8-bit fallback, retaining the k2 boundary at the cost of a selector bit."""
from fresh import *
from cold import entry,cleanup
def fit9():
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    print('GPU',t.cuda.get_device_name(),t.__version__,t.cuda.mem_get_info(),flush=True)
    M=np.load('reference.npz')['v']
    u,w=overparam_psd_init(9,186,56,M,seed=42)
    u,w=cone_step(M,u,w,5600,'p186')
    for b,c,steps in [(155,52,2400),(139,50,2400),(133,48,6400)]:
        cleanup()
        u,w=cone_step(M,u,w,steps,'p'+str(b),b,c)
    for k in range(2):
        cleanup()
        u,w=cone_step(M,u,w,14400,'p133long'+str(k))
if __name__=='__main__':entry(fit9)
