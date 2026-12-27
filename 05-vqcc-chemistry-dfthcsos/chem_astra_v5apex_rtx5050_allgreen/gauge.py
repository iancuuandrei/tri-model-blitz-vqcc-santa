# SPDX-License-Identifier: Apache-2.0
"""Exact seven-bit change of signs in a Givens tree.

Based on the cos >= 0 gauge in Opus #3. Integer sign propagation also
handles quarter turns and zero input amplitudes, without tolerance tests.
"""
import numpy as np

def gauge(q,edges):
    q=np.asarray(q,np.int64)
    assert q.shape[1]==75 and np.all((q>=0)&(q<128))
    left=np.ones(len(q),bool)
    live=np.zeros((len(q),76),bool)
    live[:,0]=True
    a=np.minimum(q%64,64-q%64)
    for k,(p,c) in enumerate(edges):
        left=live[:,p].copy()
        a[~left,k]=0
        live[:,c]=left & (a[:,k]!=0)
        live[:,p]=left & (a[:,k]!=32)
    signs=np.ones((len(q),76),np.int8)
    out=np.empty(q.shape,dtype=np.uint8)
    for k in range(74,-1,-1):
        p,c=edges[k]
        x=q[:,k]
        s=np.where(x<64,1,-1)
        co=np.where((x>32)&(x<96),-1,1)
        # Input sign derived from the left output unless cos=0. In
        # that case choose the right sign so that the new word is -32.
        h=np.where(a[:,k]==32,-s*signs[:,c],co*signs[:,p])
        out[:,k]=(s*signs[:,c]*h*a[:,k])%128
        signs[:,p]=h
    assert np.array_equal(out>>6,(out>>5)&1)
    return out,signs[:,0]

def test():
    from readback import dm
    rng=np.random.default_rng(58)
    err=0.
    for family in range(3):
        edges=np.array([((i-1)//2 if family==0 else (i-1 if family==1 else rng.integers(i)),i)
                        for i in range(1,76)],dtype=int)
        q=rng.integers(128,size=(8192,75))
        q[:1024]=rng.integers(4,size=(1024,75))*32
        q[1024:1152]=np.arange(128)[:,None]
        u=dm.reconstruct_u_vectors(q/64.,edges)
        z,s=gauge(q,edges)
        v=dm.reconstruct_u_vectors(z/64.,edges)
        err=max(err,float(np.max(abs(v-u*s[:,None]))))
        assert np.array_equal(gauge(z,edges)[0],z)
        assert err<1.e-13
    print("Integer sign gauge: 24576 test rows, max abs difference",err)
if __name__=="__main__":
    test()
