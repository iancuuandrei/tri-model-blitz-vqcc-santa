# SPDX-License-Identifier: Apache-2.0
"""Independent raw seed. The two input arrays are computed by raw.py."""
from fit import *
from dual import makeY

def train_raw(steps=5400):
    t.manual_seed(314159)
    t.backends.cuda.matmul.allow_tf32=False
    print('GPU',t.__version__,t.cuda.get_device_name(),flush=True)
    with np.load('reference.npz',allow_pickle=False) as f:
        v=f['v']
        u,w=seed(f,9,127,48,1549)
    F=Fit(v,w.shape)
    x=asvec(gpu(u),gpu(w))
    def record(x,k):
        u,w=F.split(x)
        u=cpu(norm(u)).astype(float)
        w=cpu(w).astype(float)
        u/=np.linalg.norm(u,axis=2,keepdims=True)
        np.savez('rawfit_progress.npz',V=u,W=w,it=k)
    x=train(F,x,steps=steps,update=180,hist=10,eps=.0016,report=900,callback=record)
    u,w=F.split(x)
    u=cpu(norm(u)).astype(float)
    u/=np.linalg.norm(u,axis=2,keepdims=True)
    w=cpu(w).astype(float)
    y=makeY(u,w)
    e=np.linalg.norm(y.T@y-v)
    print('FP64 rawfit',e,'peak GPU bytes',t.cuda.max_memory_allocated(),flush=True)
    np.savez('rawfit.npz',V=u,W=w,err2=e)

if __name__=='__main__': train_raw()
