"""Concrete fallback for (H+B+c) at Q35. Exhaust the independent interface
of 8+7+1 bits, with arbitrary low and scale spectators. The fine numerator
and the regeneration of its carry before the inverse are not included here.
"""
from fuse import *
from primitives import lookup,add_mod

def project(B,parts):
    # Old H at 12:20, v at 22:29, scale at 29:32, carry at 32.
    # New sign on 21. There are three work lines plus 20 before extension.
    c=blank(35,list(range(20))+list(range(22,33)))
    c.reclaim([20])
    c.tag('EXTEND')
    c.cx(19,20)
    top=list(range(12,21));v=list(range(22,29))
    high=9
    for n in parts:
        low=high-n
        c.tag('B'+str(low))
        s=c.alloc(n);at=len(c.ops)
        lookup(c,v,s,(B>>low)&((1<<n)-1))
        delete=c.mirror(c.ops[at:])
        add_mod(c,s,top[low:],cin=32 if low==0 else None)
        c.ops.extend(delete);c.free_(s)
        high=low
    assert high==0
    # Retire C until the return. Its numerical recovery from the projection
    # is the threshold test after subtracting B(v) in fuse.py.
    m=c.hmr(32);c.free_([32])
    c.tag('SIGN')
    c.reclaim([21])
    a,b=c.alloc(2)
    at=len(c.ops);lookup(c,v,[a,b],(B>>7)&3);undo=c.mirror(c.ops[at:])
    c.cx(b,a);c.cx(b,20)
    c.and_compute(a,20,21)
    c.cx(b,a);c.cx(b,20);c.cx(20,21)
    c.ops.extend(undo);c.free_([a,b])
    mid=next(i for i,o in enumerate(c.ops) if o==('HMR',32,m))
    rev=c.rev(c.ops[mid+1:])+[('Z',32,m)]+c.rev(c.ops[:mid])
    return c,rev,mid

def run():
    B=np.array(read(HERE/'fuse.json')['B'],np.int64)
    tests=[]
    for parts in ((3,3,3),(3,2,2,2),(2,2,2,2,1),(1,2,2,2,2),(1,)*9):
        c,b,i=project(B,parts)
        tests.append(dict(widths=list(parts),price=c.toffolis_exp()+c.toffolis_exp(b)))
    print(tests,flush=True)
    parts=min(tests,key=lambda x:x['price'])['widths']
    c,b,i=project(B,parts)
    ln=65536
    h=np.arange(ln);v=(h>>8)&127;carry=h>>15
    H=((h&255)^128)-128
    s=K.Sim(ln,35,seed=88)
    s.set_word(range(12,20),H);s.set_word(range(22,29),v)
    s.set_word([32],carry)
    for wires in [range(12),range(29,32)]:
        s.set_word(wires,np.random.default_rng(len(wires)+834).integers(0,1<<len(wires),ln))
    init=s.q.copy();s.run(c.ops)
    assert np.array_equal(s.get_word(range(12,22),True),H+B[v]+carry)
    assert not s.q[32:].any()
    assert np.array_equal(s.q[:12],init[:12]) and np.array_equal(s.q[22:32],init[22:32])
    assert not s.ang.any()  # The measurement sign is settled in the inverse.
    # Undo the sign subcircuit before putting back the retired bit.
    n=len(c.rev(c.ops[i+1:]))
    s.run(b[:n])
    assert not s.q[32:].any()
    s.set_word([32],carry);s.run(b[n:])
    assert np.array_equal(s.q,init) and not s.sign.any() and not s.ang.any()
    summary=dict(trials=tests,selected=parts,peak=c.peak,forward=c.toffolis_exp(),reverse=c.toffolis_exp(b),
         total=c.toffolis_exp()+c.toffolis_exp(b),checked=ln,errors=0,
         adder=c.toffolis_exp(c.ops[:i])+c.toffolis_exp(c.rev(c.ops[:i])),
         reconstitute_sign=c.toffolis_exp(c.ops[i+1:])+c.toffolis_exp(c.rev(c.ops[i+1:])),
         unpriced=['fine numerator','supply of carry for inverse','endpoint at Q35'])
    print(summary,flush=True)
    save('stream.json',summary)

if __name__=='__main__':run()
