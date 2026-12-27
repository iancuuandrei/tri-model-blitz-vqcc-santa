# SPDX-License-Identifier: Apache-2.0
"""A 25-slot virtual leading one and two reversible scale encodings.
Each encoding places a five-element group on codes 3..7, whose partners
11..15 do not occur. This gives a clean phase control on that subspace."""
from core import *
from functions import fill,mcx

def packed(c,F,W,coef,rest):
    from router import reflect,turn,power
    undo=reflect(c,F,W)
    W=W[-5:]+W[:-5]
    aux=rest+W[12:19]
    for j in range(10,25):turn(c,W[j],j,coef)
    bias=1<<62
    def coeff(j):
        nonlocal bias
        a,negative=power(coef,j)
        if negative:bias+=a
        return abs(a)
    A=[coeff(j) for j in range(10)]
    H=[a+(coeff(j+26) if j<9 else 0) for j,a in enumerate(A)]
    top=coeff(25)
    # When k=0, W[0] is the low digit and slot 25 gets 1.
    # Otherwise W[0] goes to 25. For 1<=j<=9, W[j] either goes to
    # low j (k<=j) or high j-1 (k>j). k=j supplies a constant there.
    constants=[top]+H
    bias+=constants[10]
    def swap_adjacent(a,b):
        i=(a^b).bit_length()-1
        assert (a^b)==1<<i
        cs=[w for j,w in enumerate(F) if j!=i]
        neg=[w for j,w in enumerate(F) if j!=i and not a>>j&1]
        c.flip(neg);mcx(c,cs,F[i],aux);c.flip(neg)
    def exchange(a,b):
        z=a
        path=[]
        while z!=b:
            r=z^((b^z)&-(b^z))
            path.append((z,r));z=r
        for edge in path+list(reversed(path[:-1])):swap_adjacent(*edge)
    for begin,permutation in [(0,[(0,7),(1,5),(2,6)]),(5,[(8,4),(9,5),(10,3)])]:
        # Construct the map, including the formerly occupied positions.
        pos=list(range(11))
        pre=len(c.ops)
        for a,b in permutation:
            exchange(a,b)
            pos=[b if x==a else a if x==b else x for x in pos]
        back=c.mirror(c.ops[pre:])
        assert set(pos[0:5] if begin==0 else pos[6:])==set(range(3,8))
        g=F[3]
        for j in range(begin,begin+5):
            a=A[j]
            b=top if j==0 else H[j-1]
            dc=constants[j]-constants[j+1]
            if begin==0:
                subset=pos[:j+1]
            else:
                subset=pos[j+1:]
                a,b=b,a
                bias+=dc;dc=-dc
            c.zp(W[j],b)
            for refs,value in [([],dc),([W[j]],a-b)]:
                if not value:continue
                xx=F[:3]+refs
                tab=tuple(int(i%8 in subset and (not refs or i>=8)) for i in range(1<<len(xx)))
                c.zp(g,-value)
                p=len(c.ops)
                fill(c,g,xx,tab,aux)
                rev=c.mirror(c.ops[p:])
                c.zp(g,value)
                c.ops.extend(rev)
        c.ops.extend(back)
    c.zp(F[0],bias);c.x(F[0]);c.zp(F[0],bias);c.x(F[0])
    c.cz(F[1],F[3])
    c.ops.extend(undo)


def single_threshold(c,F,w,j,coef,aux):
    from router import power
    val,inv=power(coef,j)
    if inv:
        c.zp(w,val);c.x(w);c.zp(w,val);c.x(w)
    angle=abs(val)
    if j>=5:c.zp(w,angle);angle=-angle
    # Map the five active classes to 3..7 as in the paired construction.
    perm=[(0,7),(1,5),(2,6)] if j<5 else [(8,4),(9,5),(10,3)]
    def step(a,b):
        i=(a^b).bit_length()-1
        cs=[w for h,w in enumerate(F) if h!=i]
        neg=[w for h,w in enumerate(F) if h!=i and not a>>h&1]
        c.flip(neg);mcx(c,cs,F[i],aux);c.flip(neg)
    p=len(c.ops)
    pos=list(range(11))
    for a,b in perm:
        z=a;path=[]
        while z!=b:
            r=z^((b^z)&-(b^z))
            path.append((z,r));z=r
        for edge in path+list(reversed(path[:-1])):step(*edge)
        pos=[b if x==a else a if x==b else x for x in pos]
    back=c.mirror(c.ops[p:])
    g=F[3]
    subset=pos[:j+1] if j<5 else pos[j+1:]
    tab=tuple(int(i>=8 and i%8 in subset) for i in range(16))
    c.zp(g,-angle)
    p=len(c.ops)
    fill(c,g,F[:3]+[w],tab,aux)
    rev=c.mirror(c.ops[p:])
    c.zp(g,angle)
    c.ops.extend(rev);c.ops.extend(back)
