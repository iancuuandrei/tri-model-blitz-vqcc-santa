# SPDX-License-Identifier: Apache-2.0
"""Combine the local astra_nine pivot schedule, streaming grouped terms from
bank7, and the partial dependency order of causal.py. Adapted from
astra_nine/check.py. The optional fixed cut never reads an old moment."""
from local7 import *
from rows35 import wire_layout,make,clear,pa,pack,equal,row,row2
from pivot import add,xorprod,payprod
from astra_nine import check as member
from bank7 import square_pair,settle
from ordered import start,grouped
import fixed,causal
high=member.high
middle=member.middle
erase=member.erase
C=852

def send(s,H,L,M,r,k,m,cut):
    if cut:causal.give(s,r,L,M,H,k,m,9)
    else:square_pair(s,r,L,M,H[2*k:2*k+2],k in grouped(m))

def inject(s,d,q,H,t,A,L,M,k,held,cut):
    """One clean word R for e_k. A is either a1 or a retained e1.
    The extra t²a_k term is read only after the indicated high word exists.
    At m=2 the earlier injection of e2 has changed H4,H5. Its coefficient
    in e6 is now q0+Md1+Ld2 = a2, so the former q0 is unnecessary.
    """
    m=len(q)
    tick=s.t_count()
    if k==1 and held:
        send(s,H,L,M,A,k,m,cut)
        return
    R=s.alloc(12)
    ops=ag.square_ops()
    # With m=1, q0=1 is implicit. e1² or e2² needs only linear squaring
    # after forming e1 or e2. With m=2,4 borrow sqrt(Hk) for a coupling.
    unit=m==1 and k in (4,6)
    loan=(m,k)==(2,6) or (m,k)==(4,4) and not held
    def small(dst,signs=False):
        ag.times_square(s,t,A if k==4 else q[0],dst,signs)
        if k==6:
            (payprod if signs else xorprod)(s,d[0],H[2],dst)
    def pure(dst,signs=False):
        if k<=m+1:
            ag.times_square(s,t,A if k==1 else q[k-2],dst,signs)
        for i in range(int(loan),min(m,k-2)+1):
            (payprod if signs else xorprod)(s,d[i],H[k-i],dst)
        if held and k in (4,5):
            ag.times_square(s,A,q[k-4],dst,signs)
    def diagonal(dst,signs=False):
        add(s,q[0],d[0])
        (payprod if signs else xorprod)(s,d[0],H[k],dst)
        add(s,q[0],d[0])
    if unit:
        small(R)
        s.apply_linear(R,ops)
    if loan:
        diagonal(R)
        s.apply_linear(H[k],ops[::-1])
        small(H[k])
        ag.times_square(s,H[k],q[0],R)
    pure(R)
    send(s,H,L,M,R,k,m,cut)
    debt=s.hmr(R)
    pure(debt,True)
    if loan:
        # (d0+q0)Hk + q0(sqrt(Hk)+e_j)^2; pay in both bases.
        ag.times_square(s,H[k],q[0],debt,True)
        small(H[k])
        s.apply_linear(H[k],ops)
        diagonal(debt,True)
    if unit:
        factors=[t,A] if k==4 else [t,q[0],d[0],H[2]]
        for x in factors:s.apply_linear(x,ops)
        small(debt,True)
        for x in factors:s.apply_linear(x,ops[::-1])
    s.settle(debt)

def step(s,d,q,H,packet,back,cut):
    """Only five pivot words, two occupied upon entry. No reference inputs."""
    m=len(q)
    assert 1<=m<=6
    held=m in (2,3) or back and m==4
    x,y=H[:2]
    if not back:
        u=packet
        pa.on_bypass(s,x,u)
        t=s.alloc(12)
        xorprod(s,d[0],x,t)
        erase(s,x,u,t)
        s.swap(x,t)
        s.release(t)
        a=pa.rcpt(s,x,False)
        s.swap(x,a)
        t=a
        w=s.alloc(12)
        ag.times_square(s,x,y,w)
        pa.on_bypass(s,y,t)
        erase(s,y,t,w,True)
        s.swap(y,w)
        s.release(w)
    else:
        t=packet
        u=make(s,d[0])
        if held:pa.on_bypass(s,x,y)
        pa.on_bypass(s,x,t)
    L=s.alloc(12)
    xorprod(s,u,x,L)
    erase(s,x,d[0],L)
    if back:
        xorprod(s,L,d[1],y)
        xorprod(s,u,y,x)
        xorprod(s,L,d[1],y)
        s.swap(x,y)
        ag.erase_product(s,L,t,u)
        if held:
            # E is e1 on the active lanes, the x payload on bypass.
            E=s.alloc(12)
            pa.on_bypass(s,x,E)
            ag.times_square(s,t,x,E)
            debt=s.hmr(x,release=False)
            payprod(s,d[0],y,debt)
            payprod(s,L,d[1],debt)
            s.settle(debt)
            s.swap(x,E)
            s.release(E)
    elif held:
        pa.on_bypass(s,x,u)
        erase(s,u,t,L)
        xorprod(s,d[0],y,u)
        xorprod(s,L,d[1],u)
        ag.times_square(s,t,u,x)
        debt=s.hmr(u)
        payprod(s,d[0],y,debt)
        payprod(s,L,d[1],debt)
        s.settle(debt)
    elif m in (1,4):
        # u=tL can absorb a1, since L*(d1+t) already contains u.
        xorprod(s,d[0],y,u)
        add(s,t,d[1])
        xorprod(s,L,d[1],u)
        add(s,t,d[1])
        s.swap(x,u)
        s.release(u)
    else:
        xorprod(s,d[0],y,x)
        high(s,d,q,L,y,x)
        pa.on_bypass(s,x,u)
        ag.erase_product(s,L,t,u)

    def act(k):
        if k=='low':middle(s,d,q,L,y)
        elif k=='top3':xorprod(s,y,d[3],q[2])
        elif k=='top4':high(s,d[2:],q[2:],L,y)
        elif k=='high':high(s,d,q,L,y)
        elif not cut or 2*k in causal.targets(m,9) or 2*k+1 in causal.targets(m,9):inject(s,d,q,H,t,x,L,y,k,held,cut)
    # m=3: a4 before q0,q1 change. m=4: form a4,a5 first.
    # m=2: consume old q0,q1, update H4,H5 before H12,H13.
    plan={1:[7,6,5,4,3,2,1],2:[5,4,'high',2,6,3,1],
          3:['top3',5,4,'low',3,2,1],4:['top4',4,'low',3,2,1],
          5:[3,2,1],6:[2,1]}[m]
    if m==1 and not back:act('high')
    taps=causal.grouped(m,9) if cut else grouped(m)
    if back:settle(s,L,y,H,taps)
    for k in (reversed(plan) if back else plan):act(k)
    if not back:settle(s,L,y,H,taps)

    u=s.alloc(12)
    deferred=None
    if held:
        pa.on_bypass(s,x,u)
        deferred=s.hmr(x,release=False)
    xorprod(s,L,t,u)
    if not back:
        if held:
            xorprod(s,d[0],y,x)
            erase(s,y,u,x)
            s.swap(x,y)
            xorprod(s,d[0],L,x)
            xorprod(s,d[1],L,y)
            ag.times_square(s,t,y,deferred,True)
            s.settle(deferred)
            ag.erase_product(s,u,x,L)
            pa.on_bypass(s,x,u)
        else:
            ms=s.hmr(y,release=False)
            payprod(s,u,x,ms)
            xorprod(s,u,L,y)
            payprod(s,d[1],y,ms)
            s.settle(ms)
            erase(s,y,u,L)
            pa.cswap(s,C,x,y)
            xorprod(s,d[0],L,x)
            ag.erase_product(s,u,x,L)
        pa.on_bypass(s,y,t)
        clear(s,d[0],u)
        return t
    if held:
        xorprod(s,d[0],L,x)
    elif m>=5:
        high(s,d,q,L,y,x)
        add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L)
    else:
        assert m==1
        ag.spread(s,y,d[1],[x,q[0]],[1,1])
        add(s,d[1],d[0])
        add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L)
        add(s,d[1],d[0])
    ag.erase_product(s,u,x,L)
    if not held:pa.on_bypass(s,t,u)
    w=s.alloc(12)
    ag.times_square(s,t,y,w)
    erase(s,y,x,w,True)
    s.swap(y,w)
    s.release(w)
    if held:
        payprod(s,d[0],y,deferred)
        pa.on_bypass(s,y,t)
    else:
        pa.on_bypass(s,y,x)
    s.swap(x,t)
    pa.unrcpt(s,x,t,False)
    w=s.alloc(12)
    xorprod(s,x,u,w)
    erase(s,x,d[0],w)
    s.swap(x,w)
    s.release(w)
    if held:
        payprod(s,d[1],x,deferred)
        s.settle(deferred)
    pa.on_bypass(s,x,u)
    return u


class Combined:
    def __init__(self,cut):self.cut=cut
    def advance(self,s,steps,m,t,back,limit):
        if limit==7:return causal.advance(s,steps,m,t,back,limit)
        assert limit==9
        d,q,H=steps[m]
        if m==0:return start(s,H,t,back,8)
        if m==8:return row(s,d,q,H[0],H[1],t,back)
        if m==7:return row2(s,d,q,H[0],H[1],t,back,H[2:4])
        return step(s,d,q,H,t,back,self.cut)
    taps=staticmethod(causal.taps)

def main():
    check6()
    src=data6();fast='--fast' in sys.argv
    if fast:src=src[-1090:]
    z=fixed.refs(src)
    a=fixed.test(z,'prefix',Combined(False))
    del z
    z,h=causal.frames(src)
    b=fixed.test(z,'fixed',Combined(True))
    if fast:return
    agent=read(HERE7/'astra_nine'/'receipt.json')['VERIFIED']['measured']
    for k,row in [('prefix',a),('fixed',b)]:
        old=rec7('fixed')['VERIFIED'][k]
        for key in ('control_sha','input_sha','output_sha','active','peak_Q'):
            assert row[key]==old[key]
            if k=='prefix':assert row[key]==agent[key]
    done7('combined',dict(prefix=a,fixed=b,scope='Actual controlled gates including the live payload, 24 scratch bits past the packet, and the same nine-cut check points. The sliced path uses the 7-cut input.'),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
