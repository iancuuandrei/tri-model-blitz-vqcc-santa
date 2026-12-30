# SPDX-License-Identifier: Apache-2.0
"""Operate directly on R5's canonical 851-bit record at h=1.
The classical loops generate one static gate stream. No measurement controls a branch.
"""
from gates import Circuit, unary

# h=0,1 represent m=35 with data bit y, h=2,3 m=0 likewise.
# Otherwise h=m+3. Bit 12 of the record is h bit 0 or the first data bit.
WIRE = list(range(12,6,-1))
CASES = [(h,35 if h<2 else 0 if h<4 else h-3) for h in range(38)]

def blocks(m):
    """Public compilation of (offset, degree, monic?, omitted bit) by header."""
    n = 35-m
    u0 = 12+int(bool(m and n))
    return [(u0,m,False,0),(u0+12*m,m,True,0),
            (12+24*m,n,False,0),(432+12*m,n,True,n%2)]

def read(side,t,back=False):
    """XOR coefficient t of the selected pair, including monic or empty, to target."""
    assert side in (0,1) and 0<=t<=35
    c = Circuit(875)
    def visit(m,g):
        pair = blocks(m)[2*side:2*side+2]
        for j,(start,d,monic,omitted) in enumerate(pair):
            dest = 851+12*j
            if monic and t==d: c.cx(g,dest)
            if t<d:
                for i in range(12):
                    if monic and t==d-1 and i==11:
                        if omitted: c.cx(g,dest+i)
                    else:
                        c.ccx(g,start+12*t+i,dest+i)
    unary(c,CASES,WIRE,range(5),visit,back)
    c.stage('coefficient_xor')
    return c

def schedule():
    # q_i = p_i XOR A_i(m) q_{i+12} XOR B_i(m), from i=850 down to 12.
    # A missing top bit stays implicit. Its contribution to the previous
    # coefficient's top bit is B. X+1 toggles only bit 0 of each monic leader.
    A,B = [0]*851,[0]*851
    for h,m in CASES:
        bit = 1<<h
        for start,d,monic,omitted in blocks(m):
            if d==0: continue
            end = start+12*d-int(monic)
            assert start>=12 and end<=851
            for i in range(start,end-12): A[i] |= bit
            if monic:
                B[start+12*(d-1)] |= bit
                if omitted and d>=2: B[end-12] |= bit
    return A,B

def anf(mask):
    """Binary Mobius transform on x=0..18, plus y times j=2..18."""
    base = [(mask>>(2*x))&1 for x in range(19)]
    diff = [base[x]^((mask>>(2*x+1))&1) for x in range(19)]
    assert not any(diff[:2])
    for seq in (base,diff):
        for k in (1,2,4,8,16):
            for x in range(19):
                if x&k: seq[x] ^= seq[x^k]
    return [j for j,v in enumerate(base+diff) if v]

def make_basis(c):
    scratch = iter(list(range(7))+list(range(851,874)))
    ids = {0:None}
    ands = []
    def product(k,u,v):
        z = next(scratch)
        ids[k] = z
        c.ccx(u,v,z)
        ands.append((z,u,v))
    for j in range(1,19):
        b = j & -j
        if j==b:
            ids[j] = WIRE[b.bit_length()]
        else:
            product(j,ids[b],ids[j^b])
    for j in range(2,19): product(19+j,12,ids[j])
    assert len(ands)==30 and next(scratch,None) is None
    return ids,ands

def divide(back=False):
    """Simultaneous synthetic division at X=1. Same packet and implicit leading bits."""
    c = Circuit(851)
    ids,ands = make_basis(c)
    c.stage('degree_basis')
    A,B = schedule()
    for i in (range(12,851) if back else range(850,11,-1)):
        f = [ids[j] for j in anf(A[i])]
        t = [ids[j] for j in anf(B[i])]
        if f == [None]:
            c.cx(i+12,i)
        elif f:
            c.combine(f,lambda z:c.ccx(z,i+12,i))
        c.linear(t,i)
    c.stage('four_polynomials')
    for z,a,b in reversed(ands): c.pay_and(z,a,b)
    c.stage('erase_degree_basis')
    return c

def truth():
    # Check every control and reconstruction in the complete 38-state header.
    A,B = schedule()
    full = (1<<38)-1
    for mask in set(A+B):
        terms = anf(mask)
        for h,_ in CASES:
            x,y = h>>1,h&1
            r = sum(int((x&k)==k) if k<19 else y*int((x&(k-19))==k-19)
                    for k in terms)%2
            assert r==((mask>>h)&1)
    nonconstant = [k for k,m in enumerate(A) if m not in (0,full)]
    assert nonconstant==list(range(12,839))
    assert B[839]&3==0 and ((B[839]>>4)&3)==2
    assert A[839]==0 and B[840]==full
    return dict(header_classes=len(CASES), nonconstant_links=len(nonconstant),
                tested_masks=len(set(A+B)), lower_bound_generalized_domain=828,
                nonlinear_last_correction=[m for h,m in CASES if (B[839]>>h)&1])
