# SPDX-License-Identifier: Apache-2.0
"""Portable NumPy interface for the next trainer. No working-directory or device changes on import.
Modified in V7-APEX to retain only portable numerical helpers.
"""
from pathlib import Path
import numpy as np

def parameter_ids(rows,mask):
    """Two-body shared variables, indexed by absolute address cleared of selected low bits."""
    return np.unique(np.arange(76,76+rows)&~mask,return_inverse=True)[1]

def low_features():
    """Six independent columns for the L=6 circuit. Every 4-bit low value is distinct."""
    return np.asarray([[(l&k)==k for k in (1,2,4,8,3,12)] for l in range(16)],dtype=np.uint8)

def quad_indices(A):
    """Three disjoint XOR checks per full bank. Tail cells are handled by the compiler."""
    base=np.array([[0,1,8,9],[2,3,10,11],[4,5,12,13]])
    return base[None]+16*np.arange(A//16)[:,None,None]

def gf_rank(bits):
    a=np.packbits(np.asarray(bits,np.uint8),axis=1,bitorder='little')
    b={}
    for v in a:
        x=int.from_bytes(v.tobytes(),'little')
        while x:
            k=x.bit_length()-1
            if k not in b:b[k]=x;break
            x^=b[k]
    return len(b)

def modes(prev,post,M=16,physical=False):
    """Rank on all legal cells with additive completion. Physical rank includes the gauge."""
    d=np.bitwise_xor(prev,post)
    n,j=d.shape
    x=((d[:,:,None]>>np.arange(7 if physical else 6))&1).reshape(n,-1)
    l=np.arange(n)%M;h=np.arange(n)//M
    g=np.zeros((h[-1]+1,M,x.shape[-1]),np.uint8)
    g[h,l]=x^x[0]^x[l]^x[M*h]
    return gf_rank(g.reshape(-1,x.shape[-1]).T),gf_rank(g.transpose(1,0,2).reshape(M,-1))

def check_syndromes(prev,post):
    """Count failed low checks before and after a gauge rewrite by calling on each table."""
    a=(prev^post)&63
    return np.bitwise_xor.reduce(a[quad_indices(len(a))],axis=2)

def signed_bin_limits(center,bt):
    """Inclusive endpoints in pi/64 units. Center must already be a canonical 7-bit word."""
    a=np.asarray(center,dtype=np.int64)
    if not (3<=bt<=6):raise ValueError('Expected 3..6 tied payload bits')
    width=1<<(6-bt);start=(((a+32)%64)-32)//width*width
    return start,start+width-1


