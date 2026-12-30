# SPDX-License-Identifier: Apache-2.0
from window import *
from algebra import bit,emit_poly,interpolate

@lru_cache(None)
def tables_c():
    t,q,c=specs()
    curve=np.zeros(256,np.int64);curve[(t>>6)&255]=c
    return curve
def low3(c,p,aux):
    c.tag('CUBE')
    T=p[6:];y=p[:6]+c.alloc(2)
    curve=tables_c()
    for i in range(1,7):
        a=T[6:]
        tab=(curve>>i)&1
        step(c,a,tab,y[i-1:],aux,minus=i==6,fn=bit)
    c.tag('CUBIC_BIT')
    q=c.alloc()[0]
    bit(c,T[6:],q,curve&1,aux)
    return square(c,T,aux,[q]+y)

def square(c,T,aux,y):
    # The low column parity is discarded with HMR. Restore it on return
    # directly from the still-intact high part and the missing cubic bit.
    z=[None]+T[::-1]
    c.tag('SQUARE')
    def term(i,j):return (1<<z[i])^(1<<z[j])
    hh=[term(i,16-i)for i in range(2,8)]
    def fold3(a):return a[0]^a[1]^a[2]
    definitions=[hh[:3],hh[3:],[fold3(hh[:3]),fold3(hh[3:])]]
    c.flip(y)
    for i in range(1,8):
        if i in (5,6,7):carry=prepare(c,*definitions[i-5]);cin=carry[0]
        else:cin=ONE if i==1 else None
        src=[]
        for e in range(9):
            j=15-i-e
            if j>i:
                c.cx(z[i],z[j])
                if i==1:c.x(z[j])
                src.append(z[j])
            else:src.append(None)
        if i in (5,6,7):
            s=next((k for k,x in enumerate(src)if x is None),len(src))
            core.plus(c,src[:s]+aux[:len(y)-s],y,cin)
            c.flip(y[s:]);core.plus(c,aux[:len(y)-s],y[s:]);c.flip(y[s:])
        else:core.plus(c,src,y,cin)
        for q in reversed(src):
            if q is not None:
                if i==1:c.x(q)
                c.cx(z[i],q)
        if i in (5,6,7):drop(c,carry)
    c.flip(y)
    c.tag('LOW_PARITY')
    def recover():
        for i in range(1,8):c.xor(y[0],z[i],z[15-i])
        for args in definitions:
            carry=prepare(c,*args)
            c.cx(carry[0],y[0])
            drop(c,carry)
        bit(c,T[6:],y[0],tables_c()&1,aux)
    c.erase_later(y[0],recover)
    return y[1:7],y[7:]
def cheap(c,x,t,tab,aux,priority=()):
    if len(x)>10:
        bitfun(c,x,t,tab,aux,priority)
    else:bit(c,x,t,tab,aux)
def high3(c,T,L,carry,aux):
    return high2(c,T,L,carry,aux,cheap)
if __name__=='__main__':
    mid=make(low3,high3)
    print(price(mid[0]),flush=True)
    validate(mid)
    assemble('slice',mid)

