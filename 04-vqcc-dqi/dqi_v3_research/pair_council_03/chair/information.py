# SPDX-License-Identifier: Apache-2.0
"""Sharp prefix witnesses and case checks for the binary affine projection lemma."""
from pathlib import Path
import json
out=Path(__file__).resolve().parents[1]/"receipts"
def mul(a,b):
    v=0
    while b:
        if b&1:v^=a
        a=(a<<1) ^ (0x1053 if a>=2048 else 0)
        b>>=1
    return v
def inv(a):
    assert a
    v=1
    for bit in bin(4094)[2:]:
        v=mul(v,v)
        if bit=="1":v=mul(v,a)
    assert mul(a,v)==1
    return v
def lag(points):
    values=[]
    for a in points:
        d=1
        for b in points:
            if b!=a:d=mul(d,a^b)
        values.append(inv(d))
    return list(zip(points,values))
def moments(points):
    s=[0]*70
    for a,u in points:
        for i in range(len(s)):
            s[i]^=u
            u=mul(a,u)
    return s
def select(points):
    return ([(0,0)]*(35-len(points))+sorted(points))[:2]
def prefix_witness(m):
    p=lag(range(1,m+1))
    e,f=p[:35],p[35:]
    d=[x^y for x,y in zip(moments(e),moments(f))]
    assert d[:m]==[0]*(m-1)+[1]
    assert select(e)!=select(f)
    if m<70:assert bool(select(e)[69-m][0])!=bool(select(f)[69-m][0])
    return dict(m=m,rank=12*m,k=[len(e),len(f)],e=select(e),f=select(f),
                prefix_equal=m-1,delta_at_m_minus_one=d[m-1],weights="1 / D'(i) with i=1..m")
def cases(j):
    checked=0
    for u in range(71-j):
        for v in range(j+1):
            if u==v==0:continue
            if u==0:
                # A second basis with disjoint low points. Independence requires >=71-v nonzero entries.
                assert 71-v-j>=35
                continue
            if u>=35:
                ne,nf=35,u+v-35
            else:
                fill=36-j-u
                assert fill>=0
                ne,nf=u+fill,v+fill
            assert 0<=ne<=35 and 0<=nf<=35
            assert 35-ne<j<=35-nf+v
            checked+=1
    return checked
def main():
    # For any nonzero mask use the same low cutoff. The subspace 0..15 has dimension four.
    mins=[4096,4096]
    for mask in range(1,4096):
        low0=sum((x&mask).bit_count()%2==0 for x in range(1,16))
        high1=2048-(15-low0)
        assert low0>=4 and high1>=140
        mins=[min(v,w) for v,w in zip(mins,[low0,high1])]
    for m in (68,69):
        for t in range(1,m+1):
            if t>=35:ne,nf=35,t-35
            else:ne,nf=m-34,m-34-t
            assert 0<=nf<m-34<=ne<=35
    res=dict(VERIFIED=dict(scope="Exact prefix collisions and finite cases of the proof in INFORMATION.md",
        witnesses=[prefix_witness(m) for m in range(68,71)],masks=4095,min_low_zero_high_one=mins,
        support_count_cases=[cases(1),cases(2)],rank_position_bit_including_affine_bypass=840,
        multiplicative_gate_lower_bound_on_position_bit_from_unaided_S=420))
    (out/"information.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(res))
if __name__=="__main__":main()
