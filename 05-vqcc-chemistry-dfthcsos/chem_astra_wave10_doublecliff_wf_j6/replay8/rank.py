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
