# SPDX-License-Identifier: Apache-2.0
"""Portable core. All multiplication by masks is binary parity.
No dependency beyond Python 3.10. Little endian, x^6+x+1. inv0(0)=0.
The 14-product network below is Boolean. PLAN15 is a different circuit,
with 12 physical wires and a deferred quadratic sign on the input."""
from itertools import combinations
GATES14=[[32,28],[23,44],[55,48],[383,286],[229,93],[410,131],[3716,909],[3874,1352],[3686,2245],[25377,5018],[21624,9599],[14489,18661],[24274,253717],[16314,245318]]
OUT14=[1005308,190196,184375,295835,912213,100067]
PLAN15=[
    (32, 24, [106,4,46,1,13,23,3], [], [], True),
    (32, 80, [129,2,4,8,16,27,112,72], [], [], True),
    (68, 208, [1,2,4,8,16,289,100,202,136], [], [], True),
    (22, 96, [1,2,517,8,16,32,14,192,384,264], [], [], True),
    (64, 160, [1025,3,4,10,16,33,8,386,64,512,784], [], [], True),
    (80, 162, [2049,2,5,8,16,32,262,512,1280,1216,111,2332], [228973313261568,4554727056474112], [0,0], True),
    (65, 198, [1,2,4,8,16,1057,104,264,128,546,648], [], [], True),
    (65, 197, [2049,3,4,8,16,32,72,384,512,1024,138,3850], [1167214226521546752], [1], True),
    (66, 192, [2049,2,4,8,16,33,256,432,656,1168,1744,163], [3571320969967255552], [0], True),
    (96, 161, [1,2,2053,8,16,32,80,450,784,1348,1280,272], [], [], True),
    (67, 128, [4097,3,4,8,16,32,80,448,834,1536,2064,2312], [], [], False),
    (98, 160, [4097,2,5,8,16,32,390,896,1088,2048,3976,5415], [1151726535680,1014032340588642304], [0,0], False),
    (321, 400, [1,2,1029,8,20,48,64,144,512,24,1345], [0,5770271457936384], [8,0], True),
    (65, 162, [1,2,4,523,26,32,320,384,8,1004], [0,6150139160064], [5,534530], True),
    (65, 160, [1,2,260,264,28,61,25,158,476], [102912,35210624,201661440], [661679,423568,1186425], True),
]
MASK_NONZERO=253349519328502738
def inverse14(x):
    assert 0<=x<64
    v=x
    for bit,(l,r) in enumerate(GATES14,6):
        v|=((v&l).bit_count() & (v&r).bit_count() & 1)<<bit
    return sum(((v&w).bit_count()&1)<<j for j,w in enumerate(OUT14))

def coordinates(rows):
    out={}
    for i,x in enumerate(rows):
        v=1<<i
        while x:
            t=x.bit_length()-1
            if t not in out:
                out[t]=(x,v)
                break
            u,w=out[t]
            x^=u
            v^=w
    return out
def solve(d,x):
    tag=0
    while x:
        a,b=d[x.bit_length()-1]
        tag^=b
        x^=a
    return tag
def extend(rows,other):
    v=list(rows)
    for r in other:
        if len(coordinates(v+[r]))>len(v):v.append(r)
    return v
def apply(s,ids,rows):
    # Convert arbitrary invertible row lists into elementary CX gates.
    m=list(rows)
    assert len(ids)==len(m)
    ops=[]
    for j in range(len(m)):
        p=next(i for i in range(j,len(m)) if m[i]>>j&1)
        if p!=j:
            m[p],m[j]=m[j],m[p]
            ops.extend([(p,j),(j,p),(p,j)])
        for i in range(len(m)):
            if i!=j and m[i]>>j&1:
                m[i]^=m[j]
                ops.append((j,i))
    assert m==[1<<i for i in range(len(m))]
    for i,j in reversed(ops):s.cx(ids[i],ids[j])
def sign(s,ids,key,mask):
    assert mask.bit_length()<=len(ids)*(len(ids)+1)//2
    for j,u in enumerate(ids):
        if mask>>j&1:s.pay_z(key,u)
    for j,(u,v) in enumerate(combinations(ids,2),len(ids)):
        if mask>>j&1:s.pay_cz(key,u,v)
def pay(s,ids,tickets):
    assert len(ids)==6
    for key,mask in tickets:
        sign(s,ids,key,mask)
        s.settle([key])
def inplace15(s,source,on_tenth=None):
    """s implements alloc(1), cx, ccx, hmr, pay_z, pay_cz and settle.
    Callback sees live indices before erasure, with no new allocations.
    A later call pay(s,original_value_ids,tickets) is MANDATORY."""
    assert len(source)==6
    q=list(source);tickets=[]
    for index,(a,b,update,erase,late,append) in enumerate(PLAN15):
        n=len(q)
        if append:
            layout=extend([a,b],[1<<i for i in range(n)])
            apply(s,q,layout)
            q.append(s.alloc(1))
            s.ccx(q[0],q[1],q[-1])
            layout.append(1<<n)
        else:
            assert n==12
            layout=extend([a,b],update)
            apply(s,q,[x&((1<<n)-1) for x in layout])
            hits=[q[i] for i,x in enumerate(layout) if x>>n&1]
            assert hits and not set(hits).intersection(q[:2])
            for t in hits[1:]:s.cx(hits[0],t)
            s.ccx(q[0],q[1],hits[0])
            for t in reversed(hits[1:]):s.cx(hits[0],t)
        d=coordinates(layout)
        apply(s,q,[solve(d,x) for x in update])
        assert len(q)<=12
        if index==9 and on_tenth is not None:on_tenth(s,tuple(q))
        for now,due in reversed(list(zip(erase,late,strict=True))):
            mid=s.hmr(q.pop())[0]
            sign(s,q,mid,now)
            if due:tickets.append((mid,due))
            else:s.settle([mid])
    assert q==list(source) and len(tickets)==7
    return tickets
def _selftest():
    def mul(a,b):
        z=0
        for _ in range(6):
            if b&1:z^=a
            a=(a<<1)^(67 if a&32 else 0)
            b>>=1
        return z
    assert inverse14(0)==0
    assert all(mul(a,inverse14(a))==1 for a in range(1,64))
    print("VERIFIED inv14 on all 64 inputs")
if __name__=='__main__':_selftest()
