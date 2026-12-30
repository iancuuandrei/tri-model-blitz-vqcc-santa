"""Modular change of units, implemented on the live 36-wire boundary."""
from outside import *
from core import Tape,K,plus,ONE
from primitives import blank
def split(t,dep=12):
    # Signed quotient signs. A square in units of U/3.
    z=[None]+[(((t>>(13-i))&1)^(i!=1)) for i in range(1,14)]
    return [sum((z[i]^z[j])<<(12-i-j) for j in range(i+1,min(14,dep+1-i)))
            for i in range(1,(dep+1)//2)]
def validate_formula():
    t=np.arange(-4096,4096,dtype=np.int64)
    sq=1024-sum(split(t))
    pf=(t<<6)+32
    # Compare against a separately evaluated bin-midpoint square.
    er=sq-(pf*pf)/(1<<26)
    return dict(range=[float(er.min()),float(er.max())],W_minus_main=[int((W-sq).min()),int((W-sq).max())])

def inverse_three(c,word):
    # y=3x. From y[i] and the preceding x-bit and carry, recover x[i].
    # Each carry is a majority, computed once. The reconstructed x bits
    # allow every temporary to be released in reverse order.
    debts=[]
    last=None
    for i in range(1,len(word)):
        a,b=word[i-1:i+1]
        c.xor(b,a,last)
        if i+1==len(word):break
        start=len(c.ops)
        c.xor(a,last);c.xor(b,last)
        h=c.and_compute(a,b)
        c.xor(h,last)
        c.xor(b,last);c.xor(a,last)
        debts.append((c.mirror(c.ops[start:]),h))
        last=h
    for rev,h in reversed(debts):c.ops.extend(rev);c.free_([h])
def times_three(c,word):
    i=len(c.ops);inverse_three(c,word)
    c.ops[i:]=c.mirror(c.ops[i:])

def low_kernel(dep=12,m=7):
    # Input P on 0..18, low six bits L. The 7+3 remaining data bits
    # are the divisor and scale. Do not treat them as clean scratch.
    c=blank(36,list(range(29)))
    P=list(range(19));T=P[6:];L=P[:m-1]
    c.tag('INVERSE_THREE')
    inverse_three(c,L)
    slot=c.alloc()[0];U=[slot]+P
    z=[None]+T[::-1]
    bank=U[:m]
    c.flip(bank)
    for i in range(1,(dep+1)//2):
        c.tag('ROW'+str(i))
        left=max(0,12-dep);right=min(m-1,12-i-(i+1))
        src=[z[12-i-j] for j in range(left,right+1)]
        for a in src:c.xor(a,z[i],ONE if i==1 else None)
        plus(c,src,bank[left:])
        for a in src:c.xor(a,z[i],ONE if i==1 else None)
    c.flip(bank)
    cut=len(c.ops)
    c.tag('THREE')
    times_three(c,bank)
    return c,P,U,cut

def measured(m=7):
    c,p,u,cut=low_kernel(m=m)
    init=c.ops[:cut];post=c.ops[cut:]
    pre_back=c.rev(init);post_back=c.rev(post)
    worst=0;attempts=0
    for i in range(-262144,262144,32768):
        v=np.arange(i,i+32768,dtype=np.int64)
        M=1<<m
        t=v>>6;l=v% (M//2)
        w0=W[t+4096]
        rows=split(t)
        x0=(pow(3,-1,M)*2*l)%M
        lower=(x0-sum(rows))%M
        b=(x0+w0)%M
        low=(2*l+3*w0)%M
        assert np.array_equal(3*b%M,low)
        sim=K.Sim(len(v),36,seed=9021+i+262144)
        sim.set_word(p,v)
        sim.set_word(range(19,29),np.random.default_rng(i+262145).integers(0,1024,len(v)))
        old=sim.q.copy()
        sim.run(init)
        assert np.array_equal(sim.get_word(u[:m]),lower)
        assert np.array_equal(sim.get_word(u[m:],True),v>>(m-1))
        # Exact missing step is +E(t), the small, nonlinear discrepancy.
        # This line is arithmetic in the simulator, not part of 'price'.
        sim.set_word(u[:m],(lower+w0+sum(rows))%M)
        sim.run(post)
        assert np.array_equal(sim.get_word(u[:m]),low)
        sim.run(post_back)
        sim.set_word(u[:m],(sim.get_word(u[:m])-w0-sum(rows))%M)
        sim.run(pre_back)
        assert np.array_equal(sim.q,old) and not sim.sign.any() and not sim.ang.any()
        attempts+=len(v)
    return dict(checked=attempts,peak=c.peak,failures=0,stages=c.summary(),
              forward=c.toffolis_exp(),reverse=c.toffolis_exp(c.rev(c.ops)),
              price=c.toffolis_exp()+c.toffolis_exp(c.rev(c.ops)),
              missing=['E correction','lift into T'])
def width(x):return int(np.maximum(x,-1-x).max()).bit_length()+1
def bounds():
    x=np.arange(1,32769,dtype=np.int64)
    x[255:]=np.random.default_rng(42).integers(256,N+1,len(x)-255)
    k,q,p,u,*_=nu(x);t=p>>6;l=p&63
    base=[(q,7),(np.minimum(k,7),3),(np.ones_like(k),1)]
    seq=split(t);w0=W[t+4096]
    bias=1024-sum(seq)-w0
    X=2*((43*l)%64)
    after_rows=base+[(t,13),((X-sum(seq))&127,7)]
    pre3=base+[(t,13),((X+w0)&127,7)]
    after3=base+[(t,13),(u,7)]
    end=base+[(u,20)]
    def test(start,end,mid=[]):
        a=rank(start);b=rank(end);r=rank(start+end+mid)
        return dict(start=a,end=b,span=r,forward=r-a,reverse=r-b,total=2*r-a-b)
    return dict(witnesses=len(x),low=test(after_rows,pre3),
            low_explicit=test(after_rows,pre3,[(bias,width(bias))]),
            upper=test(after3,end),upper_explicit=test(after3,end,[((u>>7)-t,5)]))
if __name__=='__main__':
    data=dict(formula=validate_formula(),gates=measured(),cuts=bounds())
    data['floor']=data['gates']['price']+data['cuts']['low']['total']+data['cuts']['upper']['total']
    print(data);save('kernel.json',data)
