# SPDX-License-Identifier: Apache-2.0
"""Remove five copy directions from strict11 without changing its measured angle words."""
from measure import *
def compress():
    raw=rawref()
    z,m,q,e,w,o,y=strict()
    u=decode(y[76:],e)
    a=tensor(u,w).reshape(11,42,-1)
    U=np.linalg.eigh(a@a.transpose(0,2,1))[1][:,:,-37:]
    v=w@U;off=(o[:,None]@U)[:,0]
    direct=metrics(y,e,v,off,raw)
    M=np.load('cache/M.npy',mmap_mode='r')
    v=exact_refit(u,v,M,25)
    b=tensor(u,v)
    d=density(base_h(),lambda x:(b@x)@b,steps=450)
    off=-(b@d).reshape(11,37)
    fit=metrics(y,e,v,off,raw)
    print(direct,fit,flush=True)
    save('results/C37_ablation.json',dict(original_unchanged_words=True,projection=direct,refit_25=fit,peak=check()))
if __name__=='__main__':compress()
