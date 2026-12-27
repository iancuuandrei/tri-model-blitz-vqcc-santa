# SPDX-License-Identifier: Apache-2.0
# Wave 11. Generalize #42 to variable word count, bit width, and high domain.
"""Pack columns and recover independent XOR fans."""
import numpy as np
def deltas(z,J=6):
    assert z.shape[1]==75
    a=np.pad(z,((0,0),(0,(-75)%J))).reshape(len(z),-1,J).transpose(1,0,2).copy()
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
    return [len(reduce_basis(cols(d,b))[0]) for d in deltas(z,J=6)]

