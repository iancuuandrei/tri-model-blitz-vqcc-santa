# SPDX-License-Identifier: Apache-2.0
# #123 mixed rank audit
import numpy as np
def gf2(a):
    rows=np.ascontiguousarray(a,dtype='u1')
    basis={}
    for col in rows.T:
        x=int.from_bytes(np.packbits(col,bitorder='little').tobytes(),'little')
        while x:
            y=x.bit_length()-1
            if y not in basis:
                basis[y]=x
                break
            x^=basis[y]
    return len(basis)
def audit(q):
    assert q.dtype==np.uint8 and q.shape[1]==75 and q.max()<128
    ix=np.arange(len(q))
    carrier=((q>>5)^(q>>6))&1
    cols=int(np.all(carrier==carrier[ix//16*16],axis=0).sum())
    lanes=np.all(carrier==np.tile(carrier[:,:5],(1,15)))
    data=q.reshape(-1,15,5)
    delta=data^np.concatenate((np.zeros_like(data[:,:1]),data[:,:14]),axis=1)
    bits=(((delta[:,:,:,None]>>np.arange(7))&1).astype('u1')).reshape(len(q),15,35)
    stripped=bits.copy()
    stripped[:,:,6::7]^=stripped[:,:,5::7]
    active=[int(np.any(v,axis=0).sum()) for v in stripped.transpose(1,0,2)]
    def ranks(x):return [gf2(v) for v in x.transpose(1,0,2)]
    def mix(m):return bits^bits[ix%m]^bits[ix//m*m]^bits[0]
    return dict(pure_columns=cols,same_lane_carriers=bool(lanes),raw=ranks(bits),
        M16=ranks(mix(16)),M8=ranks(mix(8)),
        active_after_carrier_cx=active,nonzero_wire_positions=[int(sum(np.any(v,axis=0))) for v in bits.transpose(1,0,2)])
