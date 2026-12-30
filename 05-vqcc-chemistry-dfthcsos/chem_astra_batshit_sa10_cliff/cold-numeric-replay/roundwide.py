# SPDX-License-Identifier: Apache-2.0
from promote import fromref
from discrete import *
def refine(name,bits,rounds):
    z=np.load(name+'.npz')
    u=z['u'].astype(float);W=z['w'].astype(float)
    words=signed(u,bits).reshape(-1,75).astype(np.int64)
    U=decode(words*(np.pi/2**(bits-1)),tree()).reshape(*W.shape[:2],n)
    V=np.load('reference.npz')['v']
    F=Frozen(V,W.shape,gpu(U),3.e-7)
    w=train(F,gpu(W).flatten().clone(),steps=540,hist=10,eps=.00025,report=540).reshape(W.shape)
    tag=name+'_fix'+str(bits)
    np.savez(tag,u=U,w=cpu(w).astype(float),words=words)
    out,report=fromref(tag,bits)
    if rounds:
        polish(tag,tag+'_pol',bits,iters=14,cycles=rounds,pen=1.5e-7)
        fromref(tag+'_pol',bits)
if __name__=='__main__':
    for b in (13,12,11,10,8,7):
        refine('r3b316c139_s3',b,0 if b>=12 else 1)

