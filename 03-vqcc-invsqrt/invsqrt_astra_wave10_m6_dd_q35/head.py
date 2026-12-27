# SPDX-License-Identifier: Apache-2.0
"""Fold the first two constant-direction rows into five products and one replay."""
from core import ONE

def init(c,v,r):
    r={j-(7-len(v)):w for j,w in enumerate(r)}
    # R16 = 2^27 + U - 3d*2^17. Form ~U17 and R18 in place.
    # Work in the complement frame through the high half.
    c.xor(r[18],ONE,v[0],r[17])
    # U19 XOR R19 = v1 XOR majority(v0, R17, R18).
    # Make the old sign extension a temporary product and then erase it.
    def maj(a,b,d,z,erase=False):
        c.cx(a,b);c.cx(a,d)
        if erase:
            c.cx(a,z);c.and_erase(b,d,z,free=False)
        else:
            c.and_compute(b,d,z);c.cx(a,z)
        c.cx(a,d);c.cx(a,b)
    def sign(t,old,erase=False):
        if erase:c.xor(t,v[1],old)
        maj(v[0],r[17],r[18],t,erase)
        if not erase:c.xor(t,v[1],old)
    def extend(i,erase=False):
        j=i-20
        a,b,d=v[j+1],r[i-1],r[21] if j==0 else v[j-1]
        z=r[i]
        # R20 uses the original sign as its third majority input.
        add=[v[0],v[1],v[2],r[19]] if not j else [v[j],v[j+1],v[j+2],b]
        if erase:c.xor(z,*add)
        maj(a,b,d,z,erase)
        if not erase:c.xor(z,*add)
    start=len(c.ops)
    c.swap(r[19],r[21])
    sign(r[19],r[21])
    extend(20)
    sign(r[21],r[19],True)
    for i in range(21,17+len(v)):extend(i)
    def undo():
        for i in reversed(range(21,17+len(v))):extend(i,True)
        sign(r[21],r[19])
        extend(20,True)
        sign(r[19],r[21],True)
        c.swap(r[19],r[21])
    c.install(start,undo)
    c.flip([r[i] for i in range(17,17+len(v))])

