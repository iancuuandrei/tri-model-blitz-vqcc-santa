# SPDX-License-Identifier: Apache-2.0
"""Coordinates in the actual #61 frame. Keep dead and quarter-turn words."""
import numpy as np
SEED=6174

def colors(n,seed=SEED):
    return np.r_[0,np.random.default_rng(seed).integers(1,32,(n+7)//8-1)]

def controls(n,seed=SEED):
    return [sum(int((v>>j)&1)<<i for i,v in enumerate(colors(n,seed))) for j in range(5)]

def shift(c):
    return (((np.array(c).reshape(-1,1)>>(np.arange(75)%5))&1)*64).astype('u1')

def planted_shift(n,seed=SEED):
    return shift(colors(n,seed)[np.arange(n)//8])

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

def selftest():
    from schedule import plant_sign_gauge
    rng=np.random.default_rng(854)
    for n in (1219,1346,1408,1473):
        q=(rng.integers(-32,32,(n,75))%128).astype('u1')
        q[:128]=rng.choice([0,96],(128,75))
        tree=np.array([(rng.integers(j),j) for j in range(1,76)])
        off=planted_shift(n);g=controls(n)
        w=plant_sign_gauge(q,tree,5,g)[0]
        assert np.array_equal(w,frame(q,tree,off)[0])
        assert np.array_equal(q,canonical(w.astype('u1')^off,tree,off))
        assert np.array_equal(plant_sign_gauge(canonical(q,tree,off),tree,5,g)[0],q^off)
    print("Both directions and #61 equality PASS")
if __name__=='__main__':selftest()
