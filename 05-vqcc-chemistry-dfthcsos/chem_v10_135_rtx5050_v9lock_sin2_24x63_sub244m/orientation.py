# SPDX-License-Identifier: Apache-2.0
# Modified by #106. Sign recurrence from #101 orientation.py, adapted from #78.
# Only the zero frame is used in the exported tables. See NOTICE101.
import numpy as np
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



