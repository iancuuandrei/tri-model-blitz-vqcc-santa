# SPDX-License-Identifier: Apache-2.0
"""Fold the first five decisions into a 24-bit field. Keep the four binary scale digits."""
from signals import *
from model import main
from curve import combine

def cleanless(c,src,tgt,carry=None):
    """Ripple in the divisor, accumulating the last carry directly onto the top."""
    src=src+[None]*(len(tgt)-len(src))
    off=int(carry is None)
    if off:
        assert src[0]==ONE
        carry=tgt[0]
    stack=[]
    for a,b in zip(src[off:-2],tgt[off:-2]):
        assert type(a)==int
        c.cx(a,carry);c.cx(a,b);c.ccx(carry,b,a)
        stack.append((a,b,carry))
        carry=a
    a,b,w=src[-2],tgt[-2],tgt[-1]
    c.xor(w,src[-1])
    if a==ONE or a is None:
        c.ccx(carry,b,w)
        if a==ONE:c.xor(w,b,carry);c.x(b)
    else:
        c.cx(carry,b);c.cx(carry,a);c.ccx(a,b,w);c.cx(carry,a)
        c.cx(carry,b);c.cx(carry,w);c.cx(a,b)
    c.cx(carry,b)
    for a,b,u in reversed(stack):
        c.ccx(u,b,a);c.cx(a,u);c.cx(u,b)
    if off:c.x(tgt[0])

def bind(c,v,r,name,target):
    names,p=program()[name]
    def lookup(z):
        i=int(z[1:])
        if z[0]=='v':return v[i]
        if z[0]=='h':return r[23]
        return r[10+i]
    inputs=[lookup(n) for n in names]
    emit(c,inputs,target,p,r[:10])

def first(c,U,v):
    c.tag('bm_head')
    r=U+c.alloc(4)
    d=[ONE]+v+[ONE]
    # Subtract d shifted by 18. The extending clean bits are the borrows
    # until converted to sum digits.
    s,a=r[19],r[18]
    c.x(s);c.x(a)
    for i in range(4):
        x=v[i];y=r[20+i];b=r[19+i] if i else a
        c.cx(s,x);c.cx(s,b);c.and_compute(x,b,y);c.cx(s,b);c.cx(s,x);c.cx(s,y)
    c.x(s)
    for i in range(2,6):c.xor(r[18+i],s,v[i-1])
    c.xor(s,a,v[0])
    c.flip(r[17:]);cleanless(c,d[:7],r[17:]);c.flip(r[17:])
    # Fold all lower target frames together. Complementing the top line is immaterial.
    for j,key in enumerate(('a','b','c','d')):
        if j==0:c.flip(r[14:23])
        if c.free:
            w=c.alloc()[0]
            start=len(c.ops)
            bind(c,v,r,key,w)
            for dst in r[14:23]:c.cx(w,dst)
            c.erase_later(w,lambda:bind(c,v,r,key,w))
        else:
            for dst in r[15:23]:c.cx(r[14],dst)
            bind(c,v,r,key,r[14])
            for dst in r[15:23]:c.cx(r[14],dst)
        if j<3:
            win=r[16-j:]
            if len(c.free)>=2:plus(c,d[:len(win)],win)
            else:cleanless(c,d[:len(win)],win)
    c.flip(r[14:23])
    return r

def full(c,v,r):
    c.tag('bm_slide')
    d=[ONE]+v+[ONE]
    for j in range(13,-1,-1):
        win=r[j:j+10];s=r[j+10]
        if len(c.free)>=2:row(c,s,d,win)
        else:
            for w in win:c.xor(w,s,ONE)
            cleanless(c,d,win)
            for w in win:c.xor(w,s,ONE)
        if j==13 and len(c.free)==2:
            z=r[23];mb=c.bit()
            def restore():
                bind(c,v,r,'y6',z)
                c.z(z,mb)
            c.install(len(c.ops),restore)
            c.extra=[z]
            c.release_y6=(z,mb)
        if j==13 and len(c.free)<2:
            z=r[23]
            def restore():
                bind(c,v,r,'y6',z)
                c.z(z,c.measure_y6)
            c.measure_y6=c.bit()
            c.erase_later(z,restore)
        if j==12 and c.cap==35:
            # At 35 the top two signs are both needed at the endpoint.
            # Keep the second one live on this conservative path.
            pass
    c.tag('bm_tail')
    for j in range(1,8):
        s=r[10-j]; ref=r[8]
        lo=int(j==7);win=r[lo:10-j];src=d[j+lo:]
        for w in win:c.xor(w,ONE,s)
        def plus_or_dirty(a,b,u):
            if len(c.free)>=2:plus(c,a,b,u)
            else:cleanless(c,a,b,u)
        if j in (3,4):
            a,b=d[j-2:j]
            c.xor(s,a,ref)
            plus_or_dirty([a]+src,[b]+win,s)
            c.xor(s,a,ref);c.xor(b,s,ref)
        elif j==5:
            a,b=d[j-2:j]
            c.xor(a,s,ref)
            plus_or_dirty([ONE]+src,[b]+win,a)
            c.xor(b,ONE,a);c.xor(a,s,ref)
        else:
            if j==2:c.x(s)
            plus_or_dirty(src,win,s if j<=2 else d[j+lo-1])
            if j==2:c.x(s)
        for w in win:c.xor(w,ONE,s)
    c.extra=[]
    if hasattr(c,'measure_y6'):
        c.reclaim([r[23]])
        bid=c.begin_block()
        bind(c,v,r,'y6',r[23])
        c.end_block(bid)
        c.blocks[bid]=[('HMR',r[23],c.measure_y6)]
    return r

def bm(c,U,v):
    return full(c,v,first(c,U,v))

if __name__=='__main__':
    c=Tape(36);c.alloc(9)
    v=list(range(20,27));r=bm(c,list(range(20)),v)
    print(c.summary(),flush=True)
    def val(x):
        k,q,p,u,y,rem=combine(x.astype(np.int32))
        return q,u,((~y)<<2)|(rem&3)
    def init(s,x):
        q,u,_=val(x);s.set_word(v,q);s.set_word(list(range(20)),u)
    test(c,[r],lambda x:[val(x)[2]],initial=init,n=16384)


