# SPDX-License-Identifier: Apache-2.0
"""Backward slice of the old H computation. Every occupied word not
required to project the right window stays at its later denomination."""
from local7 import *
from ordered import (square_pair,settle,erase,high,C,pa,make,clear,
                     row,row2,couple,add,xorprod,payprod,wire_layout)
import fixed
import sys
# Values are the output lanes that have to change at m. The omitted
# destinations are already at the required later slice.
LIVE={1:[4,5,7,8,9],2:[6,7,8,9,10],3:[8,9,10,11],4:[10,11,12],5:[12,13],6:[]}
def targets(m,b):
    js=LIVE[m].copy()
    if b==9:js+=[14,15,16,17]
    return {i-2*m for i in js}
def grouped(m,b):
    ids=targets(m,b)
    pairs=[j for j in range(1,9-m) if 2*j in ids and 2*j+1 in ids and not (m==2 and j==2)]
    return pairs if len(pairs)>2 else []
def give(s,w,L,M,H,k,m,b):
    ids=targets(m,b)
    if 2*k in ids and 2*k+1 in ids:
        square_pair(s,w,L,M,H[2*k:2*k+2],k in grouped(m,b))
    else:
        for i,v in enumerate((L,M)):
            if 2*k+i in ids:ag.times_square(s,w,v,H[2*k+i])
def inject(s,d,q,H,t,A,L,M,k,b):
    m=len(q);w=s.alloc(12)
    def value(dst,pay):
        if k<=m+1:
            ag.times_square(s,t,A if k==1 else q[k-2],dst,pay)
        for i in range(min(m,k-2)+1):
            (payprod if pay else xorprod)(s,d[i],H[k-i],dst)
    value(w,False);give(s,w,L,M,H,k,m,b)
    ms=s.hmr(w);value(ms,True);s.settle(ms)
def upper(s,d,q,H,t,A,L,M,k,b):
    """Update an already occupied high pair. H[j] remains unmodified on exit.
    For m>=2, k=4,5 use old q0 and q1, k=6 uses a2. q2 and beyond
    hold the new a4,... . For m=1, q0 changed to a2, old q0=1.
    """
    m=len(q)
    if m==1 and k!=6:
        return inject(s,d,q,H,t,A,L,M,k,b)
    w=s.alloc(12);ops=ag.square_ops()
    def send():
        give(s,w,L,M,H,k,m,b)
    if m==1:
        assert k==6
        # e6=d0 H6+d1 H5+e2^2, e2=d0 H2+t^2 a2.
        xorprod(s,d[0],H[2],w);ag.times_square(s,t,q[0],w)
        s.apply_linear(w,ops)
        xorprod(s,d[0],H[6],w);xorprod(s,d[1],H[5],w);send()
        ms=s.hmr(w)
        payprod(s,d[0],H[6],ms);payprod(s,d[1],H[5],ms)
        for r in (d[0],H[2],t,q[0]):s.apply_linear(r,ops)
        payprod(s,d[0],H[2],ms);ag.times_square(s,t,q[0],ms,True)
        for r in (d[0],H[2],t,q[0]):s.apply_linear(r,ops[::-1])
        s.settle(ms);return
    assert (m,k) in ((2,4),(2,5),(2,6),(3,4),(3,5),(4,4))
    # Single feedback term q_i * e_j². Borrow H[k] through
    # (d0+q_i) H[k] + q_i (sqrt(H[k])+e_j)^2.
    Z=H[k];v=q[0 if k==6 else k-4]
    def first(dest,pay):
        add(s,v,d[0])
        (payprod if pay else xorprod)(s,d[0],Z,dest)
        add(s,v,d[0])
    def fold():
        if k<6:ag.times_square(s,t,A,Z)
        else:
            # At m=2, k=6 reads the new a2 after the k=2 pair
            # has been updated. The two linear H contributions cancel
            # (L*d2+M*d1)*e2^2 in exactly the same coefficient.
            ag.times_square(s,t,q[0],Z);xorprod(s,d[0],H[2],Z)
    def rest(dest,pay):
        if k<=m+1:ag.times_square(s,t,q[k-2],dest,pay)
        for i in range(1,min(m,k-2)+1):
            (payprod if pay else xorprod)(s,d[i],H[k-i],dest)
    first(w,False)
    s.apply_linear(Z,ops[::-1]);fold()
    ag.times_square(s,Z,v,w);rest(w,False);send()
    ms=s.hmr(w);rest(ms,True);ag.times_square(s,Z,v,ms,True)
    fold();s.apply_linear(Z,ops)
    first(ms,True);s.settle(ms)
def step(s,d,q,H,packet,back,b):
    """Five words for the pivot, including the two occupied inputs."""
    m = len(q)
    assert 1<=m<=6
    x,y = H[:2]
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
        # Preserve the second bypass payload inside the unmasked a1.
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
    elif m>=5 or (b==7 and m>1):
        xorprod(s,d[0],y,x)
        high(s,d,q,L,y,x)
        pa.on_bypass(s,x,u)
        ag.erase_product(s,L,t,u)
    else:
        xorprod(s,d[0],y,u)
        add(s,t,d[1]);xorprod(s,L,d[1],u);add(s,t,d[1])
        s.swap(x,u);s.release(u)
    def low():
        if m in (2,3):couple(s,d[1:4],None,[L,y],q[:2])
        if m==4:couple(s,d[1:3],None,[L,y],q[:1])
    def top():
        if m==1:xorprod(s,y,d[1],q[0])
        if b==9 and m==3:xorprod(s,y,d[3],q[2])
        if b==9 and m==4:couple(s,d[2:],None,[L,y],q[1:])
    if back:settle(s,L,y,H,grouped(m,b))
    if not back:top()
    seq={1:[7,6,3,2,1],2:[5,0,2,6,3,1],3:[5,4,0,2,1],4:[4,0,3,2,1],5:[3,2,1],6:[2,1]}[m]
    ids=targets(m,b)
    for k in (seq[::-1] if back else seq):
        if not k:
            if b==9:low()
            continue
        if not (2*k in ids or 2*k+1 in ids):continue
        if k<=3:inject(s,d,q,H,t,x,L,y,k,b)
        else:upper(s,d,q,H,t,x,L,y,k,b)
    if back and m in (2,3,4):top()
    if not back:settle(s,L,y,H,grouped(m,b))
    u=s.alloc(12)
    xorprod(s,L,t,u)
    if not back:
        # M=u*a1 + d1*u*L. Its former wires hold the product u*L.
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
    if m==1:
        ag.spread(s,y,d[1],[x,q[0]],[1,1])
        add(s,d[1],d[0]);add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L);add(s,d[1],d[0])
    else:
        if m>=5 or b==7:high(s,d,q,L,y,x)
        else:xorprod(s,d[1],L,x)
        add(s,y,L);xorprod(s,d[0],L,x);add(s,y,L)
    ag.erase_product(s,u,x,L)
    pa.on_bypass(s,t,u)
    w=s.alloc(12)
    ag.times_square(s,t,y,w)
    erase(s,y,x,w,True)
    s.swap(y,w)
    s.release(w)
    pa.on_bypass(s,y,x)
    s.swap(x,t)
    pa.unrcpt(s,x,t,False)
    w=s.alloc(12)
    xorprod(s,x,u,w)
    erase(s,x,d[0],w)
    s.swap(x,w)
    s.release(w)
    pa.on_bypass(s,x,u)
    return u



def advance(s,steps,m,t,back,limit):
    d,q,H=steps[m]
    assert 1<=m<limit
    if m==limit-1:return row(s,d,q,H[0],H[1],t,back)
    if m==limit-2:return row2(s,d,q,H[0],H[1],t,back,H[2:4])
    return step(s,d,q,H,t,back,limit)

def taps(s,steps,t):
    # q0 is the public unit on both branches. Its only borrowed use
    # is the masked leaf S7 (then S4), always HMR-cleaned and restored.
    d,q,H=steps[1];L,M=d;tmp=q[0];s.x(tmp[0])
    def load(w,j,v):
        for h,p in zip(H[j-2],w):s.ccx(C,h,p)
        ag.times_square(s,v,d[j%2],w)
    def erase_w(w,j,v,release=True):
        ids=s.hmr(w,release=release)
        for h,sign in zip(H[j-2],ids):s.pay_cz(sign,C,h)
        ag.times_square(s,v,d[j%2],ids,True);s.settle(ids)
    def one():
        a=s.alloc(12);ag.times_square(s,t,M,a);return a
    def send(a,j):
        for i,v in enumerate(d):ag.times_square(s,a,v,H[2*j-2+i])
    a=one();w=s.alloc(12)
    load(w,3,a);load(tmp,7,w);send(tmp,7)
    erase_w(tmp,7,w,False);erase_w(w,3,a)
    w=s.alloc(12);load(w,2,a);pa.erase_y(s,t,M,a)
    load(tmp,4,w)
    b=s.alloc(12);load(b,8,tmp);send(b,8)
    erase_w(b,8,tmp);erase_w(tmp,4,w,False)
    a=one();erase_w(w,2,a);pa.erase_y(s,t,M,a)
    s.x(tmp[0])
def frames(src):
    z,hit,ref=fixed.refs(src)
    frozen={}
    for pos in range(4,14):
        first=min(k for k in LIVE if pos in LIVE[k])
        frozen[pos]=first
        for b in (7,9):
            for i in range(1,first):ref[b,i][:,pos+1]=ref[b,first][:,pos+1]
    return (z,hit,ref),frozen
def main():
    check6()
    src=data6();fast='--fast' in sys.argv
    if fast:src=src[-1090:]
    z,f=frames(src)
    t=fixed.test(z,'fixed',sys.modules['causal'] if 'causal' in sys.modules else sys.modules['__main__'])
    if fast:return
    q=rec7('fixed')['VERIFIED']['fixed']
    for k in ('control_sha','input_sha','output_sha','active','peak_Q'):
        assert t[k]==q[k]
    done7('causal',dict(measured=t,live=LIVE,frozen=f,
        local_reduction=q['counted_both_T']-t['counted_both_T'],
        scope='Supplied regular control, exact fixed-cut subcircuit. Distinct storage times for each H word. No external history inputs.'),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
