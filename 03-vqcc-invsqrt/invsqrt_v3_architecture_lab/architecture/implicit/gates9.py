"""Reversible linear pieces for the one-digit overlap model at Q=36."""
from packed import *
from blocks import Tape,K,ONE,NW,plus,product,dirty,row,V,F,frame
from primitives import add0

def head9():
    c=Tape(36)
    c.variant='root'
    c.tag('HEAD9')
    c.alloc(4)
    top=c.alloc()[0]
    c.cx(14,top)
    r=dict(enumerate(range(15)))
    r[15]=top
    src=[ONE]+V+[ONE]
    for j in range(5,-4,-1):
        if j<0:r[j]=c.alloc()[0]
        row(c,r[j+10],src,[r[t] for t in range(j,j+10)])
    tags=[r[t] for t in range(7,16)]
    c.flip(tags[:-1])
    return c,tags,[r[t] for t in range(-3,7)]

def tail10(trim=False):
    c=Tape(36)
    c.variant='root'
    c.tag('TAIL10')
    c.alloc(12)
    # R even. Bit zero, still zero, is on wire 0, and is lent to adders.
    # Prefix m=z>>1 is on 14,26..33. At j=6, the output becomes odd.
    c.free_([0])
    div=[ONE]+V+[ONE]
    for j in range(9,-1,-1):
        s=j+4
        if j>=7:
            row(c,s,div,list(range(j-6,s)))
        elif j==6:
            # r' = 2*u - sigma*(2*q+1). The high word u changes by
            # -(q+1) if s=0 and by q if s=1. Use 1-s as carry-in.
            tgt=list(range(1,s))
            frame(c,s,tgt)
            c.x(s)
            plus(c,div[1:],tgt,s)
            c.x(s)
            frame(c,s,tgt)
            c.reclaim([0]);c.x(0)
        elif trim and j in (3,4):
            # At the k-th fractional row, current parity is d[k-1].
            # New parity is d[k]. Lend wire zero back to the adder.
            k=6-j
            c.cx(div[k-1],0)
            c.free_([0])
            c.cswap(s,div[k-1],div[k])
            row(c,s,div[k+1:],list(range(1,s)),div[k])
            c.cswap(s,div[k-1],div[k])
            c.reclaim([0])
            c.cx(div[k],0)
        else:
            start=6-j
            row(c,s,div[start:],list(range(s)),div[start-1])
    return c

def join(trim=False):
    # m is signed on 9 bits. E>>10=m-s is still signed on 9 bits.
    # In the tail layout, s is wire 13, bits 0..9 of D are the
    # final remainder sign plus the nine lower decisions.
    c=Tape(36)
    c.tag('JOIN')
    c.alloc(12)
    m=[14]+list(range(26,34))
    # K is even. The XOR of all ten addend parities telescopes to d[6].
    c.cx(V[5],0);c.free_([0])
    c.flip(m)
    # On the valid input set there is no borrow past the low eight
    # bits. The domain check compares all nine output bits.
    plus(c,[13],m[:8] if trim else m)
    # Complementing the usual subtraction leaves ~E = D.
    return c,[3]+list(range(4,13))+m

def test(c,init,want,seed):
    s=K.Sim(len(init[0][1]),c.cap,seed=seed)
    for wires,values in init:s.set_word(wires,values)
    initial=s.q.copy()
    s.run(c.ops)
    for wires,values,signed in want:
        got=s.get_word(wires,signed)
        assert np.array_equal(got,values),(c.tags[-1][1],np.flatnonzero(got!=values)[:6])
    assert not s.q[c.free].any()
    s.run(c.rev(c.ops))
    assert np.array_equal(s.q,initial) and not s.sign.any()

def audit(full=False,trim=False):
    a,z,r=head9()
    b=tail10(trim)
    c,w=join(trim)
    def price(t):return dict(forward=t.toffolis_exp(),reverse=t.toffolis_exp(t.rev(t.ops)),peak=t.peak)
    rows=dict(head=price(a),tail=price(b),join=price(c))
    print(rows,flush=True)
    total=sum(p['forward']+p['reverse'] for p in rows.values())
    cert=json.loads((ROOT/'domain9.json').read_text())
    rows.update(products=total,remaining=cert['strict_first_budget_at_36']-total,
                optimistic_floor=36*(987+cert['phase_charge']+total),
                tail_rows=[v[-2:] for v in b.rows])
    limit=N if full else 65536
    m=[14]+list(range(26,34))
    for i in range(0,limit,65536):
        x=np.arange(i+1,min(i+65536,limit)+1,dtype=np.int64)
        if not full:x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
        k,n,q,d,g=inputx(x)
        D,P,A,C,R,T,last,_,_=first9(g,d,True)
        common=[(V,q),(F,k)]
        tags=(1023-T)>>1
        test(a,[(range(15),g)]+common,[(z,P>>1,True),(r,A,True)],i+32)
        test(b,[(range(14),R),(m,P>>1)]+common,
             [(range(4,14),tags,False),(range(4),last,True),(m,P>>1,True)],i+33)
        test(c,[(range(4),last),(range(4,14),tags),(m,P>>1)]+common,[(w,D,True)],i+34)
    rows.update(inputs=limit,mismatches=0,dirty=0,sign_errors=0,shots_per_input=1)
    print(rows,flush=True)
    if full:(ROOT/('trim9.json' if trim else 'gates9.json')).write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':audit('--all' in sys.argv,'--trim' in sys.argv)

