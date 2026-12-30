# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
# V7 adaptation of the reversible #78 chart. Only the #77 M16 masks are legal.
import numpy as np
from pathlib import Path
import hashlib
from table_prep77 import plant_sign_gauge_16, reconstruct_u_vectors
SEED=77092
# Exact scalar constants from #77 build_release77.py, lines 40-46.
G16=[0x091408FEE18E91B818E3F3E8,0x15D5246F1AA370047292DDF8,
     0x00C3D5E1DD5F1DA363F79E7E,0x1D657DDFF1A1977E5D02EB16,
     0x129EE798A204DB88FC6DBB84]
def controls(n,seed=SEED):
    assert seed==SEED and (n+15)//16<=96
    return [sum(((g>>(h//2))&1)<<h for h in range((n+7)//8)) for g in G16]
def colors(n,seed=SEED):
    return np.array([sum(((g>>h)&1)<<i for i,g in enumerate(controls(n,seed))) for h in range((n+7)//8)])
def shift(c):
    return (((np.array(c).reshape(-1,1)>>(np.arange(75)%5))&1)*64).astype('u1')
def planted_shift(n,seed=SEED):
    assert seed==SEED
    high=np.array([sum(((g>>h)&1)<<i for i,g in enumerate(G16)) for h in range((n+15)//16)])
    out=shift(high[np.arange(n)>>4])
    assert np.array_equal(out,shift(colors(n)[np.arange(n)//8]))
    return out
def pure(q):
    v=(q>>6)^((q>>5)&1)
    assert np.array_equal(v,planted_shift(len(q))>>6)
    v=v[:,:5]
    mixed=np.count_nonzero(v[::16][:len(v[8::16])]!=v[8::16],axis=0).tolist()
    assert mixed==[0]*5
    return mixed
def plant(q,tree):
    post,u=plant_sign_gauge_16(q,tree,G16)
    post=post.astype('u1')
    pure(post)
    assert np.array_equal(frame(q,tree,planted_shift(len(q)))[0],post)
    return post,u
def sign_certificate(edges):
    # #79 linear sign recurrence on the five formal gauge variables.
    seen={0}
    assert edges.shape==(75,2) and edges.dtype.kind in 'iu'
    for p,c in edges:
        assert p in seen and c not in seen and 0<=c<76
        seen.add(c)
    s=[0]*76;safe=np.zeros(75,bool)
    for k in range(74,-1,-1):
        p,c=edges[k]
        safe[k]=(s[p]>=0 and s[p]==s[c])
        s[p]=(s[p]^(1<<(k%5))) if safe[k] else -1
    return safe
def protected_tree():
    path=Path(__file__).with_name('tree_max_followers.npy')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='976494b67a51573968fd15c8198433ec6dbe9ea0d166e17aa5e38b4e739206c6'
    z=np.load(path,allow_pickle=False).astype('i8')
    assert sign_certificate(z).all()
    return z
def frame(q,tree,offset):
    """The inverse is the same recurrence with the desired input frame.
    Direction signs are the local chart Jacobian for a fixed discrete word.
    """
    s=np.zeros((len(q),76),np.uint8)
    d=np.empty(q.shape,np.int8)
    out=np.empty(q.shape,np.uint8)
    f=np.broadcast_to(offset,q.shape)
    for k in range(74,-1,-1):
        p,c=tree[k]
        d[:,k]=1-2*(s[:,p]^s[:,c]).astype('i1')
        t=(q[:,k].astype('i2')*d[:,k])&127
        toggle=((t>>6)^((t>>5)&1)^(f[:,k]>>6)).astype('u1')
        out[:,k]=t^(toggle<<6)
        s[:,p]^=toggle
    return out,d,1-2*s[:,0].astype('i1')

def canonical(x,tree,offset):
    """Return canonical 7-bit input whose rewrite is exactly x XOR offset."""
    q=frame(x^offset,tree,0)[0]
    assert np.array_equal(q>>6,(q>>5)&1)
    assert np.array_equal(frame(q,tree,offset)[0],x^offset)
    return q


