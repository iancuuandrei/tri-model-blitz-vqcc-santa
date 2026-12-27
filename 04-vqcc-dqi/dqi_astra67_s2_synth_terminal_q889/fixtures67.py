# SPDX-License-Identifier: Apache-2.0
"""Samples for the key circuit. No MBUC masks are needed here."""
import numpy as np
import kickmix as km
import hashlib
def initialize(sim,regs,n):
    rng=np.random.default_rng(670035)
    f=km.GF2Field(12)
    anti=np.array([f.pow(f.primitive_element,i) for i in range(4095)],np.int32)
    logs=np.zeros(4096,dtype=np.int32);logs[anti]=np.arange(4095)
    k=np.arange(36); off=np.sqrt(k[1:]*(4096-k[1:]))
    dist=np.linalg.eigh(np.diag(k*64/np.sqrt(2016*2080))+np.diag(off,1)+np.diag(off,-1))[1][:,-1]**2
    weights=rng.choice(36,size=n,p=dist)
    count=min(50000,n-256) if n>=512 else n//2
    weights[:count]=31+np.arange(count)%5
    boundary=[(i,j)for i in range(31,36)for j in range(4)]+[(i,i%4) for i in range(31)]
    syn=np.zeros((70,n),np.uint16)
    rows=np.arange(1,71,dtype=np.int32)[:,None]
    for i in range(n):
        if i>=n-len(boundary):
            w,mode=boundary[i-n]
            weights[i]=w
            pos=[np.arange(w),4094-np.arange(w),np.arange(w)*113,(4094+np.arange(w)*127)%4095][mode].astype(np.int32)
            val=[np.ones(w),np.full(w,4095),1<<(np.arange(w)%12),1+(np.arange(w)*67)%4095][mode].astype(np.int32)
        else:
            w=int(weights[i]);pos=rng.choice(4095,w,replace=False).astype(np.int32)
            val=rng.integers(1,4096,size=w,dtype=np.int32)
        syn[:,i]=np.bitwise_xor.reduce(anti[(logs[val]+rows*pos)%4095],axis=1)
    def bits(i):return (syn[i]>>np.arange(12,dtype=np.uint16)[:,None])&1==1
    for i,reg in enumerate(regs):sim.write_across_shots(reg,bits(i))
    print('syndrome SHA256',hashlib.sha256(memoryview(syn)).hexdigest(),flush=True)
    return bits,weights
