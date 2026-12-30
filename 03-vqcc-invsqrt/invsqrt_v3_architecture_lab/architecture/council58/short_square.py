# SPDX-License-Identifier: Apache-2.0
"""Price an actual half-unit folded-square accumulator on the clean P cut.
The two low bits of its result are still present for the cubic. This is
only the low square, not the high lift, cubic or final uncomputation.
"""
from short_audit import *
from centre_odd import core,price
def square(width=10):
    c=core.Tape(35);c.reclaim(range(22,29))
    c.tag('LOW_SQUARE')
    y=c.alloc(2)+list(range(6))+c.alloc(width-8)
    z=[None]+list(range(6,20))[::-1]
    c.flip(y)
    for i in range(1,8):
        src=[]
        for e in range(width):
            j=16-i-e
            if i<j<=14:
                c.cx(z[i],z[j])
                if i==1:c.x(z[j])
                src.append(z[j])
            else:src.append(core.ONE if i==1 and e==0 else None)
        # With two free wires a long string of constant zeroes cannot
        # serve as a carry bank. Add a borrowed high word and subtract
        # it once, using independent live scale and divisor data.
        n=max(j for j,a in enumerate(src) if a is not None)+1
        if width==10 and n<8:
            dirty=list(range(20,20+width-n))
            core.plus(c,src[:n]+dirty,y)
            c.flip(y[n:]);core.plus(c,dirty,y[n:]);c.flip(y[n:])
        else:
            core.plus(c,src,y)
        for q in reversed(src):
            if isinstance(q,int):
                if i==1:c.x(q)
                c.cx(z[i],q)
    c.flip(y)
    return c,y
def test(width=10):
    c,y=square(width)
    rev=c.rev(c.ops)
    t,q,_=formula(0)
    info=price(c);print(info,flush=True)
    total=0
    for start in range(-(1<<19),1<<19,65536):
        p=np.arange(start,start+65536,dtype=np.int64)
        s=core.K.Sim(len(p),35,seed=start+(1<<20))
        s.set_word(range(20),p)
        s.set_word(range(20,29),(p*617+37)&511)
        initial=s.q.copy();s.run(c.ops)
        observed=s.get_word(y)>>1
        expect=(2*(p&63)+q[(p>>6)+8192]+1)&((1<<(width-1))-1)
        assert np.array_equal(observed,expect)
        assert np.array_equal(initial[6:29],s.q[6:29]) and not s.q[c.free].any()
        s.run(rev)
        assert np.array_equal(s.q,initial) and not s.sign.any();total+=len(p)
    info.update(width=width,checked=total,rows=[(z[-2],z[-1])for z in c.rows],
        scope='2L + square + 1 modulo 2^(width-1), exact half-unit rounding. No cubic or lift. A diagnostic implementation, not a lower bound.')
    print(info,flush=True)
    save('m6_0/low_square_%d.json'%width,info)
if __name__=='__main__':
    for w in (10,9,8):test(w)
