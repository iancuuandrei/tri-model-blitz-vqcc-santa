# SPDX-License-Identifier: Apache-2.0
"""Submission convention and mixed GF(2) ranks on legal addresses."""
from common import *
from orientation import frame
def gauge(data,edges,offset=0):
    q=np.asarray(data,dtype='u1')
    y,_,sign=frame(q,edges,offset)
    u=dm.reconstruct_u_vectors(q.astype(float)/64,edges)
    z=dm.reconstruct_u_vectors(y.astype(float)/64,edges)
    assert np.max(abs(z-sign[:,None]*u))<2e-13
    return y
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
def strict(r,m,compressed=False):
    E,L=((19.95,46.96) if r==15 else (19.98,46.98))
    if compressed:E,L=19.98,46.98
    return bool(max(m['e1_mHa'],m['e2_mHa'])<=E and m['lambda_eff']<=L and m['E_gap']>3.914898 and m['Lambda']>49)
def export(name,q,e,w,o,folder='checks'):
    f,s,beta=fixed()
    u=dm.reconstruct_u_vectors(q[76:].astype(float)/64,e).reshape(*w.shape[:2],N)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    file=ROOT/folder/(name+'.npz')
    tmp=file.with_suffix('.tmp.npz')
    np.savez(tmp,brot=np.int64(7),angle_words=q,tree_edges=e.astype('<i8'),
        U=u,W=w,H2_I=o+w.sum(1),H1_I=f['H1_I'],Hsym_lower=f['Hsym_lower'])
    tmp.replace(file)
    return file

