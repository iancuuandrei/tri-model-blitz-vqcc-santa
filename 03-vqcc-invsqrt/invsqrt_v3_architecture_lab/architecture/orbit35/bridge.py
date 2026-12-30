# SPDX-License-Identifier: Apache-2.0
"""Exact 35-wire bridge with a signed, bounded high increment.
The compiled reference prioritizes functional correctness. Its parts
can be replaced independently. No external input or numerical bypass.
"""
from synth import *
from logic import evaluate
def cost(c):return c.toffolis_exp()+c.toffolis_exp(c.rev(c.ops))
def prepare(c,a,b,d=None):
    """XOR carry of three linear forms, or the AND of two."""
    def vars(z):return [i for i in range(35)if z>>i&1]
    d=d or 0
    q=c.alloc()[0];start=len(c.ops)
    evaluate(c,range(35),vars(a^d),vars(b^d),lambda x,y:c.and_compute(x,y,q))
    for w in vars(d):c.cx(w,q)
    return q,c.mirror(c.ops[start:])
def drop(c,item):
    w,undo=item;c.ops.extend(undo);c.free_([w])
def advance(c,controls,tab,y,aux,minus=False):
    if not np.any(tab>0):return
    if len(y)==1:return bitfun(c,controls,y[0],tab,aux)
    q=c.alloc()[0]
    start=len(c.ops);bitfun(c,controls,q,tab,aux)
    undo=c.mirror(c.ops[start:])
    if minus:c.flip(y)
    inc(c,y,q,aux)
    if minus:c.flip(y)
    c.ops.extend(undo);c.free_([q])
def low(c,P,aux):
    T=P[6:];z=[None]+T[::-1]
    c.tag('CUBE')
    y=c.alloc(1)+P[:6]+c.alloc(2)
    tt,sq,c3=specs()
    idx=(tt>>6)&255
    curve=np.zeros(256,np.int64);curve[idx]=c3
    assert np.array_equal(curve[idx],c3)
    for i in range(7):
        advance(c,T[6:],(curve>>i)&1,y[i:],aux,minus=i==6)
    return complete_square(c,T,aux,y)

def complete_square(c,T,aux,y):
    z=[None]+T[::-1]
    c.tag('SQUARE')
    def term(i,j):return (1<<z[i])^(1<<z[j])
    hh=[term(i,16-i)for i in range(2,8)]
    def fold3(a):return a[0]^a[1]^a[2]
    definitions=[hh[:3],hh[3:],[fold3(hh[:3]),fold3(hh[3:])]]
    c.flip(y)
    for i in range(1,8):
        if i in (2,3,4):carry=prepare(c,*definitions[i-2]);cin=carry[0]
        else:cin=ONE if i==1 else None
        src=[]
        for e in range(9):
            j=15-i-e
            if j>i:
                c.cx(z[i],z[j])
                if i==1:c.x(z[j])
                src.append(z[j])
            else:src.append(None)
        if i in (2,3,4):
            # MAJ chain in the source bits for a restricted carry bank.
            s=next((k for k,x in enumerate(src) if x is None),len(src))
            if s<len(y)-1:
                core.plus(c,src[:s]+aux[:len(y)-s],y,cin)
                c.flip(y[s:]);core.plus(c,aux[:len(y)-s],y[s:]);c.flip(y[s:])
            else:core.plus(c,src,y,cin)
        else:core.plus(c,src,y,cin)
        for q in reversed(src):
            if q is not None:
                if i==1:c.x(q)
                c.cx(z[i],q)
        if i in (2,3,4):drop(c,carry)
    c.flip(y)
    c.tag('LOW_PARITY')
    # 1 xor sum(B_i) has no constant after expanding B_1.
    for i in range(1,8):c.xor(y[0],z[i],z[15-i])
    for args in definitions:
        carry=prepare(c,*args)
        c.cx(carry[0],y[0])
        drop(c,carry)
    tt,sq,c3=specs()
    curve=np.zeros(256,np.int64);curve[(tt>>6)&255]=c3
    bitfun(c,T[6:],y[0],curve&1,aux)
    c.free_([y[0]])
    return y[1:7],y[7:]
def make_table(n,key,val):
    key=key&((1<<n)-1)
    table=np.full(1<<n,-1,np.int32);table[key]=val
    assert np.array_equal(table[key],val)
    return table
@lru_cache(None)
def tables():
    p=values();t=p>>6;u=transform(p);H=u>>7
    h=H-t
    assert h.min()>=0 and h.max()<=64 and np.array_equal(t<0,H<0)
    q=t>>7;j=H>>7;f=j-q
    assert f.min()==0 and f.max()==1
    d=make_table(9,((q&127)<<2)+(h&3),h>>2)
    flag=make_table(15,((h&1)<<14)+(H&16383),f)
    nextbit=make_table(16,((h&1)<<15)+((u>>6)&32767),(h>>1)&1)
    return d,flag,nextbit
def high(c,T,L,carry,aux):
    c.tag('SHIFT')
    c0,c1=carry;d,flag,nextbit=tables()
    extra=c.alloc()[0]
    buf=T[:7]+[extra]
    core.plus(c,carry,buf)
    for j in range(5):
        tab=np.where(d<0,-1,(d>>j)&1)
        advance(c,carry+T[7:],tab,buf[j+2:],aux)
    # No signed wrap on reachable data. The sign of T never changes.
    inc(c,T[7:13],extra,aux)
    c.tag('OVERFLOW')
    bitfun(c,T+[c0],extra,flag,aux+[c1]+L,priority=list(range(13,6,-1))+[14])
    c.free_([extra])
    c.tag('RECOVER')
    bitfun(c,[L[5]]+T+[c0],c1,nextbit,aux+L[:5],priority=list(range(14,7,-1))+[15])
    c.free_([c1])
    c.cx(T[0],c0)
    return [c0]+L+T
def build():
    c=core.Tape(35);c.reclaim(range(22,29))
    p=list(range(20));aux=list(range(20,29))
    L,carry=low(c,p,aux)
    cut=len(c.ops)
    U=high(c,p[6:],L,carry,aux)
    assert len(c.free)==5 and len(U)==21 and c.peak==35
    return c,U,cut,L,carry
def run(full=False):
    c,U,cut,L,carry=build()
    print(price(c),len(c.ops),flush=True)
    rev=c.rev(c.ops);p=values()
    if not full:p=np.r_[p[:120],p[-120:],p[::173]]
    for start in range(0,len(p),32768):
        v=p[start:start+32768]
        s=K.Sim(len(v),35,seed=start+591)
        s.set_word(range(20),v);s.set_word(range(20,29),(v*31+1)&511)
        prev=s.q.copy();s.run(c.ops,stop=cut)
        u=transform(v)
        seen=s.get_word(L+carry)
        ix=np.flatnonzero(seen!=(((v&63)+delta(v>>6))&255))[:5]
        if len(ix):raise ValueError(('low',v[ix],seen[ix],((v&63)+delta(v>>6))[ix]&255))
        s.run(c.ops,start=cut)
        ix=np.flatnonzero(s.get_word(U,True)!=u)[:6]
        if len(ix):raise ValueError(('high',v[ix],s.get_word(U,True)[ix],u[ix]))
        assert not s.q[c.free].any() and np.array_equal(prev[20:29],s.q[20:29])
        s.run(rev)
        assert np.array_equal(prev,s.q) and not s.ang.any() and not s.sign.any()
    print('verified',len(p),'inputs',flush=True)
    if full:save('bridge.json',dict(checked=len(p),outputs=U,**price(c)))
if __name__=='__main__':run('--full'in sys.argv)
