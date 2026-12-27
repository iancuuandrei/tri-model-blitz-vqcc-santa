# SPDX-License-Identifier: Apache-2.0
"""Only run on newly computed references in the caller's working directory."""
from fresh import *
import gc
def begin():
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    print(t.cuda.get_device_name(),t.__version__,t.cuda.mem_get_info(),flush=True)
    M=np.load('reference.npz')['v']
    u,w=overparam_psd_init(9,200,52,M,seed=42)
    for tag,b,c,steps in [('wide',None,None,7200),('mid',163,51,2900),('bridge',141,49,3600),
            ('thin',127,48,7200),('base',None,None,9300)]:
        gc.collect()
        t.cuda.empty_cache()
        u,w=cone_step(M,u,w,steps,tag,b,c)
        print(tag,'IPR',(1/(u**4).sum(2)).mean(),'peak',t.cuda.max_memory_reserved(),flush=True)
if __name__=='__main__': begin()
