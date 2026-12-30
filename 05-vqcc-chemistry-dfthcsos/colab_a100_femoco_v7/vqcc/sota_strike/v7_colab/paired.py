# SPDX-License-Identifier: Apache-2.0
"""Bounded paired-plane decomposition for a 16-row additive subspace on M=8.

Two retained columns X and Y use seven planes. X covers low indices
0..5, Y covers 0..4 and 6, and X+Y covers 5 and 6. The last two
cross terms cancel after modifying one high vector in each original
column. Each discarded direction has the single known high factor a3.
"""
import numpy as np
from scoreboard import mixed,pivots

def bounded(d):
    assert 1024<len(d)<=1473 and d.shape[1]==30
    H=(len(d)+6)//8
    keep,fan=pivots(mixed(d,16))
    width=len(keep)
    assert 0<=width<=30
    # Pad the last M16 bank with zero mixed difference, not arbitrary words.
    # This preserves both the M16 decomposition and every physical M8 row.
    pad=(-len(d))%16
    if pad:
        a=np.arange(len(d),len(d)+pad)
        tail=d[a%16]^d[:1]^d[(a//16)*16]
        d=np.vstack([d,tail])
    vals=mixed(d,8)[:H*8].reshape(H,8,30)[:,1:,:]
    rest=vals.copy()
    masks=[]
    for i,k in enumerate(keep):
        s=0
        for j,c in enumerate(fan):
            if (c>>i)&1:
                rest[:,:,j]^=vals[:,:,k];s|=1<<j
        masks.append(s)
    assert not rest[::2].any() and np.all(rest[1::2]==rest[1])
    def packed(bits):
        return int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
    pairs=[]
    for ix in range(0,width-1,2):
        sx,sy=masks[ix:ix+2]
        x=[packed(v) for v in vals[:,:,keep[ix]].T]
        y=[packed(v) for v in vals[:,:,keep[ix+1]].T]
        pairs.append((sx^sy,32,64,y[5],x[6]))
        x[5]^=y[5]
        y[6]^=x[6]
        for j in (0,2,4):pairs.append((sx,1<<j,2<<j,x[j],x[j+1]))
        for j in (0,2):pairs.append((sy,1<<j,2<<j,y[j],y[j+1]))
        pairs.append((sy,16,64,y[4],y[6]))
    if width%2:
        x=[packed(v) for v in vals[:,:,keep[-1]].T]
        for j in (0,2,4):pairs.append((masks[-1],1<<j,2<<j,x[j],x[j+1]))
        pairs.append((masks[-1],64,1,x[6],0))
    indices,extra=pivots(rest[1])
    for i,k in enumerate(indices):
        s=sum(1<<j for j,c in enumerate(extra) if (c>>i)&1)
        low=packed(rest[1,:,k])
        pairs.append((s,low,2 if low==1 else 1,packed(np.arange(H)%2),0))
    replay=np.zeros_like(vals)
    for s,y,z,F,G in pairs:
        assert F&1==0 and G&1==0 and y and z and y!=z
        for low,v in ((y,F),(z,G)):
            bits=np.unpackbits(np.frombuffer(v.to_bytes(23,'little'),dtype='u1'),bitorder='little')[:H]
            replay^=bits[:,None,None]*(((low>>np.arange(7))&1)[:,None]*((s>>np.arange(30))&1)).astype('u1')
    assert np.array_equal(replay,vals)
    return pairs,210-2*len(pairs)
