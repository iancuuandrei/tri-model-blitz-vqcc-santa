# SPDX-License-Identifier: Apache-2.0
"""Legal rank-preserving completion for the final 2-cell bank at A=1,346."""
import numpy as np
from v7_tools80 import modes,check_syndromes,low_features
def extend(x,y):
    if len(x)%16!=2:return x,y
    d=(x^y)&63
    if not np.all((x>>6)^((x>>5)&1)==(y>>6)^((y>>5)&1)):return x,y
    if modes(x,y)[1]==7:
        # Extend only a genuine six-feature code. Coefficients missing on the tail are zero.
        v=d[:-2].reshape(-1,16,5)
        z=v^v[:,:1]
        z=z[:,[1,2,4,8,3,12]].copy()
        z[:,4]^=z[:,0]^z[:,1];z[:,5]^=z[:,2]^z[:,3]
        if not np.array_equal(v^v[:,:1],np.bitwise_xor.reduce(z[:,None,:,:]*low_features()[None,:,:,None],axis=2)):return x,y
        extra=np.stack([d[-2+(i%2)] for i in range(2,16)])
    elif not check_syndromes(x,y).any():
        # Additive completion of D except correcting l=9 to enforce the partial first quad.
        extra=d[2:16]^d[0]^d[-2]
        extra[7]=d[-2]^d[-1]^extra[6]
    else:return x,y
    xx=np.vstack((x,np.tile(x[-2],(14,1))))
    yy=np.vstack((y,xx[-14:]^extra^((extra>>5)<<6)))
    return xx,yy
