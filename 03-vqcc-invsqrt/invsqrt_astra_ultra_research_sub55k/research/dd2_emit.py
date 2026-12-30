# SPDX-License-Identifier: Apache-2.0
"""Second Q36 direct-divider build. Scale the low accumulator by 3 inverse
modulo 512. The 12-bit accumulator then needs only one pass per square row."""
import dd_emit as dd
from dd_emit import *
from trifold import scale_in,multiply
def sqrows(c,T,A,short=False):
    for i in range(6,0,-1):
        up=min(12,14-i)
        lo=14-i-up
        if lo>=len(A):continue
        X=[T[12-j]for j in range(up,i,-1)][:len(A)-lo]
        for w in X:c.cx(T[12-i],w)
        R=A[lo:]
        if i>=2:c.flip(R)
        if short:NW.game_add(c,X,R,None,{},len(c.free))
        else:add(c,X,R)
        if i>=2:c.flip(R)
        for w in X:c.cx(T[12-i],w)
def ho2(c,P,v,tables):
    T=P[7:];L=P[:7]
    carry=c.alloc(2);acc=L+carry
    c.tag('DD_THIRD')
    scale_in(c,acc)
    # First triangle row is positive after complementing its 11 terms.
    # This leaves +2 in the low grid, with 3 * fixed term + 1 in the rescaling.
    table={k:(z-7)//3+2 for k,z in cubic().items()}
    assert min(table.values())>=-32 and max(table.values())<32
    c.tag('DD_HIGH_CUBE')
    upper=c.alloc(3)
    start=len(c.ops)
    TF.emit(c,T[-6:],upper,{j:(w>>3)&7 for j,w in table.items()},v)
    back=c.mirror(c.ops[start:])
    add(c,upper+[upper[-1]]*6,acc)
    c.ops.extend(back);c.free_(upper)
    c.tag('DD_LOW_CUBE')
    low=c.alloc(3)
    def calc():TF.emit(c,T[-6:],low,{j:w&7 for j,w in table.items()},v)
    calc()
    c.tag('DD_XOR_ROWS')
    sqrows(c,T,low+acc)
    c.tag('DD_RESCALE')
    def refresh():
        calc()
        sqrows(c,T,low,True)
    multiply(c,low+acc,refresh)
    return lift(c,T,L,carry,v,tables)
if __name__=='__main__':
    dd.ho=ho2
    dd.run('quick'in sys.argv,'dd64_q36_v2')
