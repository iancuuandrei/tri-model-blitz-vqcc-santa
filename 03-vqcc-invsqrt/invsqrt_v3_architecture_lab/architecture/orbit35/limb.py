# SPDX-License-Identifier: Apache-2.0
"""A complete lift and carry cleanup without any wide decision trees.
The first two carry extensions are signed sums of parity functions.
The top three reduce to small XOR-AND formulae on the reachable domain.
"""
from slice35 import *
from sumlogic import extract_bit
from recovery_fit import matrix
from pathlib import Path
import algebra
DOCS={2:read(ROOT/'fit_forward_8_2_4.json'),3:read(ROOT/'fit_forward_6_3_3.json'),1:read(ROOT/'fit_inverse_9_2_5.json')}
def plus0(c,a,b):
    # Ancilla-free modular addition via shifted majority controls.
    n=len(a)
    assert n==len(b) and n>=3 and len(set(a+b))==2*n
    for i in range(1,n):c.cx(a[i],b[i])
    for i in range(n-3,0,-1):c.cx(a[i],a[i+1])
    for i in range(n-2):c.ccx(a[i],b[i],a[i+1])
    c.ccx(a[-2],b[-2],b[-1])
    for i in range(n-2,0,-1):
        c.cx(a[i],b[i]);c.ccx(a[i-1],b[i-1],a[i])
    for i in range(1,n-2):c.cx(a[i],a[i+1])
    c.cx(a[-2],b[-1])
    for i in range(n-1):c.cx(a[i],b[i])

def check_add():
    for n in range(3,14):
        c=core.Tape(35);c.tag('A');a=list(range(n));b=list(range(n,2*n))
        plus0(c,a,b);x=np.random.default_rng(42).integers(0,1<<(2*n),16000)
        s=K.Sim(len(x),35);s.set_word(a+b,x);s.run(c.ops)
        assert np.array_equal(s.get_word(b),((x>>n)+x)% (1<<n)),n
        assert np.array_equal(s.get_word(a),x%(1<<n))
@lru_cache(None)
def fit_high():
    p=values();t=p>>6;h=((p&63)+delta(t))>>6
    items=np.unique((t<<7)+h);t=items>>7;h=items&127
    ans={}
    for j,n in [(4,5),(5,4),(6,3)]:
        q=np.r_[t,t+h]
        if j==6:q=np.r_[q,t+(h&63)]
        ix=((q>>(14-n))<<j)+np.tile(h%(1<<j),len(q)//len(t))
        tab=make_table(j+n,ix,np.tile((h>>j)&1,len(q)//len(t)))
        pp=interpolate(tab,n+j)
        ans[j]=(n,pp)
    return ans
def lift(c,T,L,carry,aux):
    hs=list(carry);c0,c1=carry
    def calculate(j,wire):
        if j in (2,3):
            doc=DOCS[j];n=doc['n']
            extract_bit(c,hs[:j]+T[-n:],wire,doc)
        else:
            n,poly=fit_high()[j]
            emit_poly(c,hs[:j]+T[-n:],wire,poly,aux)
    for j in (2,3,4,5):
        c.tag('DECODE'+str(j))
        w=c.alloc()[0];calculate(j,w);hs.append(w)
    c.tag('WORD')
    plus0(c,hs+aux[:7],T[:13])
    c.flip(T[6:13]);plus0(c,aux[:7],T[6:13]);c.flip(T[6:13])
    # At h=64 the sole attainable old T is 8127 and becomes 8191.
    # This exceptional increment toggles a single bit.
    calculate(6,T[6])
    c.tag('RELEASE')
    for j in (5,4,3,2):
        c.erase_later(hs[j],lambda j=j:calculate(j,hs[j]))
    c.tag('RECOVER')
    def repay():
        doc=DOCS[1]
        extract_bit(c,[c0]+L[-2:]+T[-9:],c1,doc)
    c.erase_later(c1,repay)
    c.cx(T[0],c0)
    return [c0]+L+T
def test_lift(fn=lift,full=False,seed=30):
    c=core.Tape(35);c.reclaim(range(22,31))
    L=list(range(6));T=list(range(6,20));v=list(range(20,29));carry=[29,30]
    U=fn(c,T,L,carry,v)
    print(price(c),flush=True)
    p=values();p=p if full else p[::57]
    rev=c.rev(c.ops)
    for i in range(0,len(p),65536):
        vv=p[i:i+65536]
        s=K.Sim(len(vv),35,seed=i+seed)
        s.set_word(T,vv>>6)
        s.set_word(L+carry,(vv&63)+delta(vv>>6))
        s.set_word(v,vv*11119+177)
        init=s.q.copy();s.run(c.ops)
        expected=transform(vv)
        obs=s.get_word(U,True)
        ix=np.flatnonzero(expected!=obs)[:7]
        if len(ix):raise ValueError((vv[ix],expected[ix],obs[ix]))
        assert not s.q[c.free].any() and np.array_equal(s.q[v],init[v])
        s.run(rev)
        assert np.array_equal(init,s.q) and not s.ang.any() and not s.sign.any()
    print('lift verified',len(p),flush=True)
if __name__=='__main__':
    check_add();test_lift(full=True)
    mid=make(low3,lift)
    validate(mid)
    assemble('limb',mid)
