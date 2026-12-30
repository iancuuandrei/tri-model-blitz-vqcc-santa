# SPDX-License-Identifier: Apache-2.0
"""Store a lost 24-bit head in a genuine padded end seed and recover it before its inverse."""
import kickmix as km
from monic_forney import add_scaled
from contextlib import contextmanager

@contextmanager
def zero(b,tail,word):
    if len(word)==12:
        a=b.alloc_qubits(1)[0];tail.zero_xor(b,word,a)
        yield a
        tail.erase_zero_flag(b,word,a);b.free(km.array([a]))
    else:
        with zero(b,tail,word[:12]) as lo,zero(b,tail,word[12:]) as hi:
            a=b.alloc_qubits(1)[0];b.init_and(lo,hi,a)
            yield a
            b.del_and(lo,hi,a);b.free(km.array([a]))

@contextmanager
def selected(b,tail,heads,N,D,slot):
    with zero(b,tail,heads[slot+1]) as z,zero(b,tail,heads[slot+3]) as next_zero:
        b.x(next_zero);a=b.alloc_qubits(1)[0];b.init_and(z,next_zero,a)
        with zero(b,tail,km.array([*N[0],*N[1]])) as pad,zero(b,tail,D[1]) as no_scale:
            b.x(no_scale);p=b.alloc_qubits(1)[0];b.init_and(pad,no_scale,p)
            ct=b.alloc_qubits(1)[0];b.init_and(a,p,ct);yield ct
            b.del_and(a,p,ct);b.free(km.array([ct]))
            b.del_and(pad,no_scale,p);b.free(km.array([p]));b.x(no_scale)
        b.del_and(z,next_zero,a);b.free(km.array([a]));b.x(next_zero)

def apply(b,tail,heads,N,D,slot,reverse=False,negative=False):
    lo,hi=heads[slot][:12],heads[slot][12:]
    with selected(b,tail,heads,N,D,slot) as c:
        if reverse:
            b.cx(D[1],D[0]);add_scaled(b,D[1],D[2],2048)
            # Build 63. Active x is the zero recovered at the collapsed
            # first head. For (x,y,k)=(0,y,k), send it to (y+k,k,0).
            # Conjugate the second swap by the free y-to-x addition.
            x,y=heads[slot],heads[slot+2]
            k=km.array([*D[0],*D[2]])
            b.cswap(c,x,y)
            b.cx(y,x); b.cswap(c,y,k); b.cx(y,x)
            add_scaled(b,D[1],D[2],2048);b.cx(D[1],D[0])
            if negative:b.z(c)
        else:
            b.ccx(c,lo,D[0]);b.ccx(c,hi,D[2])

def drop_payment(b,tail,heads,slot,h,mask):
    """Deliberately leave the genuine old-head HMR mask unpaid on isolated rows."""
    with zero(b,tail,heads[slot+1]) as z,zero(b,tail,heads[slot+3]) as regular:
        b.x(regular);c=b.alloc_qubits(1)[0];b.init_and(z,regular,c)
        for m,q in zip(mask,h):b.ccz(m,c,q)
        b.del_and(z,regular,c);b.free(km.array([c]));b.x(regular)

def isolated_only(bits):
    @contextmanager
    def choose(b,tail,heads,N,D,slot):
        with zero(b,tail,heads[slot+1]) as z:
            src=heads[slot+3][:bits]
            if bits<=12:
                w=b.alloc_qubits(1)[0];tail.zero_xor(b,src,w);b.x(w)
                c=b.alloc_qubits(1)[0];b.init_and(z,w,c);yield c
                b.del_and(z,w,c);b.free(km.array([c]));b.x(w)
                tail.erase_zero_flag(b,src,w);b.free(km.array([w]))
            else:
                with zero(b,tail,src) as w:
                    b.x(w);c=b.alloc_qubits(1)[0];b.init_and(z,w,c);yield c
                    b.del_and(z,w,c);b.free(km.array([c]));b.x(w)
    return choose
