"""In-place 9+10 transfer. Never allocate a register for S, T or K."""
from emit import *

def transfer(cap=36,limit=2,reuse=False,vector_fn=vector,square_fn=square):
    _,m,r=head9()
    c=blank(cap,[q for q in reversed(range(cap)) if q not in V+F+r+m],'ADDRESS')
    # a is odd. y=(a-1)/2. Work in a complemented frame for z<0.
    c.x(r[0]);c.free_([r[0]])
    y=r[1:]
    low=c.alloc(3)
    carry=c.alloc(2)
    s=m[8]
    c.tag('LOW_AND_CARRY')
    at=cut(c)
    controls=addr(c,m,y[4:])
    undo=back(c,at)
    # Direct multi-output Boolean functions. In the folded frame the
    # low digit is (4-t) mod 8 and high adjustment has bias 1.
    vector_fn(c,controls,low+carry,lambda t,_:12-t)
    c.ops.extend(undo)
    c.tag('TRANSLATE')
    flipby(c,s,y)
    y+=c.alloc(1)
    c.cx(y[-2],y[-1])
    add0(c,carry,y)
    add_constant(c,y,-1)
    c.tag('CARRY_CLEAN')
    if reuse:
        # a = 8*g - (2*m+1)*d makes the old pair affine.
        # One product recovers c+1 modulo 4.
        g=Graph(cap)
        p,q=map(var,m[:2])
        u,vv=map(var,V[:2])
        # y = -1 - (m + qlow + 2*m*qlow) modulo 4.
        # bit 1 of the product cancels the carry from bit 0.
        y0=p^u^1^var(s)
        y1=q^vv^1^var(s)
        l,h=map(var,y[:2])
        # Y + ~old_y + 2 = Y - old_y + 1.
        g.emit(c,[(carry[0],l^y0^1),(carry[1],h^y1^g.mul(l,y0^1))])
    else:
        at=cut(c)
        flipby(c,s,y[4:])
        controls=addr(c,m,y[4:])
        undo=back(c,at)
        vector_fn(c,controls,carry,lambda t,l:1-((l+t)>>3),low)
        c.ops.extend(undo)
    c.free_(carry)
    v=low+y
    c.tag('HIGH_COLUMNS')
    flipby(c,s,v)
    add_ctrl(c,s,v)
    # 4*d + 4*a - sign(z)*t - S, modulo 8192.
    add0(c,V,v[3:])
    add_constant(c,v,1028)
    c.flip(v)
    square_fn(c,m,v,128,limit)
    c.flip(v)
    permute(c,m+v,M+list(range(1,14)))
    assert set(c.free)==set([0]+list(range(34,cap)))
    return c

def check_shift(c,x):
    k,n,q,d,g=inputx(x)
    D0,Z,A,H,R,T,r,_,_=first9(g,d,True,rule())
    _,m,w=head9()
    s=K.Sim(len(x),c.cap,seed=5)
    s.set_word(m,Z>>1);s.set_word(w,A)
    s.set_word(V,q);s.set_word(F,k)
    init=s.q.copy()
    s.run(c.ops)
    got=s.get_word(range(14),True)
    bad=np.flatnonzero(got!=R)
    assert not len(bad),[(int(x[i]),int(Z[i]),int(A[i]),int(got[i]),int(R[i])) for i in bad[:4]]
    assert np.array_equal(s.get_word(M,True),Z>>1) and not s.q[c.free].any()
    s.run(c.rev(c.ops))
    assert np.array_equal(s.q,init) and not s.sign.any()

if __name__=='__main__':
    c=transfer()
    print(c.summary(),price(c),len(c.ops),flush=True)
    for x in test_batches('--all' in sys.argv):check_shift(c,x)
    print('SHIFT OK')

