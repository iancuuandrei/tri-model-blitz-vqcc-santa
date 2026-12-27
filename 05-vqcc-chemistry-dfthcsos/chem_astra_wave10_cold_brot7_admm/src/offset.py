# SPDX-License-Identifier: Apache-2.0
from raw import *
def signed_offsets(A,Y,den,W,price,steps=130):
    # Minimize gap + price * (Lambda - gap/2) for *fixed* Y,W.
    # The excess for a column is .25*((a+abs(s+o))^2-o^2).
    # Its o-dependent part is only .5*(s*o+a*abs(s+o)).
    s=W.sum(1).ravel()
    a=abs(W).sum(1).ravel()
    def off(d):
        h=(1.-.5*price)*s-Y@d
        return np.sign(h)*np.maximum(0.,abs(h)-price*.5*a)-s
    x=den.copy();prev=x.copy()
    for k in range(steps):
        H=A-unpack(off(x)@Y)
        d,Q=np.linalg.eigh(unpack(x)-H/7.5)
        nx=pack((Q*np.clip(d,-price,2.))@Q.T)
        x=nx+k/(k+3)*(nx-prev)
        prev=nx
    return off(prev)

