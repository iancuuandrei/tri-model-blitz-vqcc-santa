"""Two real reversible blocks. No gates for translating or joining the blocks here."""
from inverse import *
from primitives import Tape,K,ONE,NW,plus,product,dirty
from core import row
from recurrence import V,F,frame
from math import ceil

def head():
    c=Tape(36)
    c.variant='root'
    c.tag('LINEAR_HEAD')
    c.alloc(4)
    top=c.alloc()[0]
    c.cx(14,top)
    r=dict(enumerate(range(15)))
    r[15]=top
    src=[ONE]+V+[ONE]
    for j in range(5,-7,-1):
        if j<0:r[j]=c.alloc()[0]
        row(c,r[j+10],src,[r[t] for t in range(j,j+10)])
    tags=[r[t] for t in range(4,16)]
    c.flip(tags[:-1])
    return c,tags,[r[t] for t in range(-6,4)]

def add_q_plus_one(c,a,x):
    # x += q+1. Subtract the bitwise complement of q using a zero-carry
    # adder. Under complementation the two high source constants are 0,1.
    # c_m = a[m-1] XOR (propagate AND (a[m-1] XOR c[m-1])).
    m=len(a)
    c.flip(x);c.flip(a)
    u,v=x[m:]
    c.x(v)
    c.ccx(u,a[-1],v)
    for i in range(m):c.cx(a[i],x[i])
    for i in range(m-1,0,-1):c.cx(a[i-1],a[i])
    for i in range(m-1):c.ccx(a[i],x[i],a[i+1])
    args=[u,x[m-1],a[m-1]]
    product(c,args,v,dirty(c,args+[v],1))
    c.ccx(x[m-1],a[m-1],u)
    for i in range(m-1,0,-1):
        c.cx(a[i],x[i]);c.ccx(a[i-1],x[i-1],a[i])
    for i in range(1,m):c.cx(a[i-1],a[i]);c.cx(a[i],x[i])
    c.cx(a[-1],u)
    c.flip(a);c.flip(x)

def scratchless(c,j,tgt):
    # Upper source digits are 01. The first three rows have a leading
    # low digit 1, hence the first carry is the old target bit itself.
    if j==5:
        add_q_plus_one(c,V,tgt)
        return
    if j>=6:
        cin=tgt[0]
        src=V
        lo=tgt[1:-2]
    else:
        cin=V[4-j]
        src=V[5-j:]
        lo=tgt[:-2]
    assert len(lo)==len(src)
    chain=[]
    for q,x in zip(src,lo):
        c.cx(q,x);c.cx(q,cin);c.ccx(cin,x,q)
        chain.append((q,x,cin))
        cin=q
    u,v=tgt[-2:]
    c.xor(v,u,cin);c.ccx(u,cin,v)
    c.xor(u,ONE,cin)
    for q,x,cin in reversed(chain):
        c.ccx(cin,x,q);c.cx(q,cin);c.cx(cin,x)
    if j>=6:c.x(tgt[0])

def tail(cap=36):
    c=Tape(cap)
    c.tag('LINEAR_TAIL')
    c.alloc(14)
    # Live R* is on 0..12, q on 15..21, k on 22..25 and the 12
    # prefix bits are on 13,14,26..35. No scratch at Q=36.
    div=[ONE]+V+[ONE]
    for j in range(8,-1,-1):
        s=j+4
        word=list(range(max(0,j-6),s))
        start=max(0,6-j)
        cin=div[start-1] if start else None
        src=div[start:]
        if len(c.free)>=2 and NW.plan(len(word)-2,len(c.free))[0] is not None:
            row(c,s,src,word,cin)
        else:
            frame(c,s,word)
            scratchless(c,j,word)
            frame(c,s,word)
    return c

def check_head(c,z,r,x,g,q,k,A,P):
    s=K.Sim(len(x),c.cap,seed=int(x[0])+31)
    s.set_word(range(15),g);s.set_word(V,q);s.set_word(F,k)
    init=s.q.copy()
    s.run(c.ops)
    assert np.array_equal(s.get_word(z,True),P>>1)
    assert np.array_equal(s.get_word(r,True),A)
    assert not s.q[c.free].any()
    s.run(c.rev(c.ops))
    assert np.array_equal(s.q,init) and not s.sign.any()

def check_tail(c,x,q,k,R,P,T,r):
    s=K.Sim(len(x),c.cap,seed=int(x[0])+13)
    s.set_word(range(13),R);s.set_word(V,q);s.set_word(F,k)
    s.set_word([13,14]+list(range(26,36)),P>>1)
    init=s.q.copy()
    s.run(c.ops)
    sig=s.get_word(list(range(4,13)),False)
    assert np.array_equal(511-2*sig,T)
    assert np.array_equal(s.get_word(range(4),True),r)
    assert not s.q[c.free].any()
    s.run(c.rev(c.ops))
    assert np.array_equal(s.q,init) and not s.sign.any()

def audit(full=False):
    a,z,r=head()
    b=tail()
    price=lambda t:dict(forward=t.toffolis_exp(),reverse=t.toffolis_exp(t.rev(t.ops)),peak=t.peak)
    rows=dict(head=price(a),tail=price(b))
    print(rows,flush=True)
    total=sum(p['forward']+p['reverse'] for p in rows.values())
    w=json.loads((ROOT/'certificate.json').read_text())
    rows.update(products=total,remaining=w['strict_first_budget_at_36']-total,
                optimistic_floor=36*(987+w['phase_charge']+total))
    limit=N if full else 65536
    for i in range(0,limit,65536):
        x=np.arange(i+1,min(i+65536,limit)+1,dtype=np.int64)
        if not full:x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
        k,n,q,d,g=inputx(x)
        D,P,A,C,R,T,last,_,_=first(g,d,True)
        check_head(a,z,r,x,g,q,k,A,P)
        check_tail(b,x,q,k,R,P,T,last)
    rows.update(inputs=limit,mismatches=0,dirty=0,sign_errors=0,shots_per_input=1)
    print(rows,flush=True)
    if full:(ROOT/'blocks.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':audit('--all' in sys.argv)

