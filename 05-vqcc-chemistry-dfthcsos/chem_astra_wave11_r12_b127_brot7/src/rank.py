# SPDX-License-Identifier: Apache-2.0
"""Tree sign gauge plus parity projection for low-order angle bits."""
from angles import *
def canonical(z,b):
    # Every child sign can be fixed bottom-up. The resulting root sign
    # changes a whole vector by +/- 1, which leaves uu^T invariant.
    m=1<<b
    signs=np.zeros(z.shape[:-1]+(n,),dtype=np.int64)
    out=z.copy()
    for k,(p,q) in reversed(list(enumerate(edges))):
        x=z[...,k]
        l,r=signs[...,p],signs[...,q]
        s=np.where(x%(m//2)==0, l^(x>=m//2),r^(x>=m//2))
        out[...,k]=((1-2*(l^r))*x+(s^l)*(m//2))%m
        signs[...,p]=s
    assert out.max()<m//2
    return out
def project(z,b,start=6,p=1):
    """Project low bits onto common XOR checks, paying at minimum incoming mass."""
    z=z.copy().reshape(-1,15,5)
    vec=np.zeros((len(z),n))
    vec[:,0]=1.
    P=1<<b
    for k in range(15):
        # Re-evaluate the exact radius of each node with earlier batches committed.
        # All rows within a batch can be treated independently.
        w=z[:,k]
        if k>=start:
            amp=np.abs(vec[:,edges[k*5:k*5+5,0]])
            for stage in range(p):
                # Full parity across all five, then two smaller checks.
                bits,idx=[(0,[0,1,2,3,4]),(0,[0,1]),(1,[0,1,2,3,4]),(1,[0,1])][stage]
                if stage%2:idx=[0,1,2]
                # For a second check, adjust both subsets preserving the first.
                par=(np.bitwise_xor.reduce(w[:,idx],axis=-1)>>bits)&1
                ids=np.where(par)[0]
                for pool in ([idx] if stage%2==0 else [idx,[3,4]]):
                    take=np.asarray(pool)[np.argmin(amp[ids][:,pool],axis=1)]
                    w[ids,take]^=1<<bits
        for h,(x,y) in enumerate(edges[k*5:k*5+5]):
            theta=w[:,h]*(2*np.pi/P)
            vec[:,y]=vec[:,x]*np.sin(theta)
            vec[:,x]*=np.cos(theta)
    return z.reshape(-1,75)
def deltas(z):
    assert z.shape[1]==75
    a=np.pad(z,((0,0),(0,3))).reshape(-1,13,6).transpose(1,0,2).copy()
    a[1:]^=a[:-1]
    return a
def cols(d,b):
    data=((d[:,:,None]>>np.arange(b))&1).reshape(len(d),-1)
    return [int.from_bytes(v,'little') for v in np.packbits(data.T,axis=1,bitorder='little')]
def reduce_basis(vals):
    # Return linearly independent columns, each with its complete target fan-out.
    piv={}
    fans=[]
    basis=[]
    for i,val in enumerate(vals):
        x=val
        expr=0
        while x:
            k=x.bit_length()-1
            if k not in piv:
                piv[k]=(x,expr^(1<<len(basis)))
                expr=1<<len(basis)
                basis.append(i)
                fans.append([])
                break
            v,mask=piv[k]
            x^=v
            expr^=mask
        while expr:
            k=(expr&-expr).bit_length()-1
            fans[k].append(i)
            expr^=1<<k
    return basis,fans
def ranks(z,b):
    return [len(reduce_basis(cols(d,b))[0]) for d in deltas(z)]

