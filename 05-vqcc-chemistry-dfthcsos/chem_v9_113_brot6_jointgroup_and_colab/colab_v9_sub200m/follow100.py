# SPDX-License-Identifier: Apache-2.0
"""#113 projection onto #100's M16 rank and low-ANF conditions.
This is a numerical target for loader synthesis, not a circuit compiler.
"""
import numpy as np
from shared_residue import parity
from table import audit
QUADS=np.array([[0,1,8,9],[2,3,10,11],[4,5,12,13]])
def project_column(q,prev,weight,bits):
    # Signed physical chart centered on 0 or 64. Lower bits match previous.
    assert bits in (2,3) and np.array_equal(parity(q),parity(prev))
    size=1<<(6-bits);n=len(q);padded=(n+15)//16*16
    words=np.pad(q.astype(int),(0,padded-n))
    old=np.pad(prev.astype(int),(0,padded-n))
    mid=64*parity(words)
    x=(words-mid+64)%128-64
    stride=1<<bits
    values=(((np.arange(size)*stride)+32)%64-32)[None,:]+(old[:,None]%stride)
    price=(values-x[:,None])**2*np.pad(weight,(0,padded-n))[:,None]
    ix=price.argmin(1)
    # Force each XOR quartet on transitions to zero. This also covers masks
    # 11 and 13 as XORs of two quartets. A short bank uses zero-cost padding.
    rows=(QUADS[None]+np.arange(0,padded,16)[:,None,None]).reshape(-1,4)
    goal=np.bitwise_xor.reduce((old[rows]&63)>>bits,axis=1)
    labels=np.arange(size)
    mix=labels[:,None]^labels[None,:]
    def pair(a,b):
        costs=price[rows[:,a],None,:]+price[rows[:,b]][:,mix]
        return costs.min(2),costs.argmin(2)
    left,L=pair(0,1);right,R=pair(2,3)
    ar=np.arange(len(rows))
    j=(left+right[ar[:,None],goal[:,None]^labels]).argmin(1)
    k=goal^j
    a=L[ar,j];b=R[ar,k]
    ix[rows]=np.stack((a,a^j,b,b^k),axis=1)
    z=((values[np.arange(padded),ix]+mid)%128).astype('u1')
    assert not np.bitwise_xor.reduce((z.astype(int)^old)[rows],axis=1).any()
    return z[:n]
def profile(n):
    if not 1<=n<=14:raise ValueError(n)
    return {j:16 if j>=13 else 20 for j in range(15-n,15)}
def enforce(q,wgt,n):
    out=q.astype('u1',copy=True)
    for j,m in profile(n).items():
        for lane in range(5):
            i=j*5+lane
            out[:,i]=project_column(out[:,i],out[:,i-5],wgt[:,i],3 if m==16 and lane<4 else 2)
    validate(out,n)
    return out
def validate(q,n):
    ranks=audit(q)['M16']
    for j,m in profile(n).items():
        assert ranks[j]<=m,(j,ranks[j],m)
        z=q[:,5*j:5*j+5]^q[:,5*j-5:5*j]
        assert not (z&np.array([7,7,7,7,3] if m==16 else [3]*5)).any()
        assert not parity(z).any()
        for mask in (9,11,13):
            sub=[i for i in range(16) if i&mask==i]
            ix=np.arange(0,len(z)-mask,16)[:,None]+sub
            assert not np.bitwise_xor.reduce(z[ix],axis=1).any()
    return dict(M16=ranks,targets=profile(n),zero_ANF=[9,11,13],addresses=len(q))


