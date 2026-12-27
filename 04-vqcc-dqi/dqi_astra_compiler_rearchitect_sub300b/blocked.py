# SPDX-License-Identifier: Apache-2.0
"""Six-row one-pass compiler, and independently checked schedule thresholds."""
import csv,struct,bisect,json,random
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path('source').resolve()))
import trace_plan as src
mul=src.mul;N=4026;U=24156;beta=[0,273,91,364,182,728]
witness=struct.Struct('<ii3024s')
def read():
    with open('spans.bin','rb') as f:
        while t:=f.read(witness.size):
            a,b,h=witness.unpack(t);h=int.from_bytes(h,'little')
            assert a==(h&-h).bit_length()-1 and b==h.bit_length()-1
            yield a,b,h
rows=list(read())
assert len(rows)==11740 and len(set(a for a,b,h in rows))==len(set(b for a,b,h in rows))==len(rows)
assert all(b<y for (a,b,_),(x,y,_) in zip(rows,rows[1:]))
S=[(a//6,b//6)for a,b,h in rows]
def schedule(k,closed=True,block=N):
    # k-machine earliest finish, latest compatible lane.
    t=[(-1,j)for j in range(k)]
    ans=[]
    for i,(l,r) in enumerate(S):
        if l//block!=r//block:continue
        j=bisect.bisect_left(t,(l+(not closed),-1))
        if j:
            slot=t.pop(j-1)[1]
            t.append((r,slot));ans.append((i,slot))
    return ans
def threshold(g,closed=True):
    l=0;h=12416
    while h-l>1:
        m=(h+l)//2
        if len(schedule(m,closed))>=g:h=m
        else:l=m
    pair=[len(schedule(h-1,closed)),len(schedule(h,closed))]
    assert pair[0]<g<=pair[1]
    return [h,*pair]
def bits(x):
    while x:
        t=x&-x;yield t.bit_length()-1;x^=t
def field():
    F=[1]
    for _ in range(4094):F.append(mul(2,F[-1]))
    assert len(set(F))==4095 and mul(F[-1],2)==1
    return F,{x:i for i,x in enumerate(F)}
F,L=field()
points=src.SCAN
def fmul(x,y):return F[(L[x]+L[y])%4095] if x and y else 0
def check_moments(ids):
    # Independent coefficient expansion into one 18,936-bit integer per column.
    cols=[]
    for x in points:
        for b in beta:
            from array import array
            log=L[x]
            nums=array('H',(F[(b*d+log*i)%4095] for d in (3,9,33) for i in range(35*d+1)))
            cols.append(int.from_bytes(nums.tobytes(),'little'))
    for i in ids:
        a,b,h=rows[i];s=0
        for j in bits(h):s^=cols[j]
        assert s==0
def qbits(v):
    mask=0
    for j,b in enumerate(beta):
        t=fmul(F[b],v);u=0
        for k in range(6):
            u^=t;t=fmul(t,t);t=fmul(t,t)
        n=fmul(fmul(u,u),u);assert n in (0,1)
        mask|=(1^n)<<j
    return mask
q=[qbits(y)for y in range(4096)]
assert [i for i,v in enumerate(q) if v==63]==[0]
def realize(chosen,k):
    # Pivots at the same point would require triangular solution before the AND tree.
    opening=[[]for _ in range(N)];ending=[[]for _ in range(N)]
    desc=[]
    for i,slot in chosen:
        a,b,h=rows[i]
        end=b//6;last=(h>>(end*6))&63
        assert last and last.bit_length()-1==b%6
        ending[end].append((b%6,slot,last,h.bit_count()&1))
        for j in bits(h&((1<<(end*6))-1)):opening[j//6].append((slot,j%6))
        desc.append(dict(slot=slot,begin=a//6,finish=end,pivot=b%6,parity=h.bit_count()&1,history=hex(h)))
    if k==14:Path('chien_schedule.json').write_text(json.dumps(desc,separators=(',',':')))
    rng=random.Random(310671);checks=0
    for c in [[0]*36,[1]+[0]*35,[0]*35+[1],*[[rng.randrange(4096) for i in range(36)]for z in range(12)]]:
        mem=[0]*k
        for j,x in enumerate(points):
            y=0
            for u in reversed(c):y=fmul(x,y)^u
            full=q[y];got=full
            for r,slot,last,parity in ending[j]:got&=~(1<<r)
            for r,slot,last,parity in sorted(ending[j]):
                got|=(mem[slot]^parity^((got&last).bit_count()&1))<<r
                mem[slot]=0;checks+=1
            assert got==full and (got==63)==(y==0)
            for slot,r in opening[j]:mem[slot]^=(got>>r)&1
        assert not any(mem)
    return dict(recovered_bits=checks,indicator_checks=15*N,touched=sum(bool(a or b)for a,b in zip(opening,ending)),max_close=max(map(len,ending)))
def main():
    assert tuple(json.loads(Path('evidence/release/stack/trace_scan.json').read_text())['basis'])==src.BASIS
    chosen=schedule(14)
    assert len(chosen)==255
    check_moments([i for i,_ in chosen])
    tested=realize(chosen,14)
    used={}
    for width in (14,15,16,17):
        destinations=set()
        for code,lane in schedule(width):
            d={}
            for t in bits(rows[code][2]):d[t//6]=d.get(t//6,0)|(1<<(t%6))
            assert set(d.values())=={61};destinations.update(d)
        assert set(range(N))-destinations=={0,1}
        used[width]=len(destinations)
    em,cl,_=src.plan()
    assert [i for i in range(N) if not em[i] and cl[i]<0]==[0,1]
    tested['pure_cubic_touched']=used
    spans=[b-a+1 for a,b in S]
    obj=dict(points=N,rank=U-len(rows),nullity=len(rows),unrestricted_static=U-len(rows)+N*5,
       independent_T=N*11,min_span=min(spans),tested=tested,actual=14,
       thresholds={str(g):dict(inclusive=threshold(g),shared_endpoint=threshold(g,False)) for g in (256,293,2256,2293,3585,7256,7287,9248)},
       capacities=[dict(W=k,Q=865+k+10,checks=len(schedule(k)),static=11*N-len(schedule(k)),optimistic_checks=len(schedule(k,False)))for k in (14,15,16,17,20,24,36,146,156,190,200,256,512,1024,2000,3000,4000)],
       blocked=[dict(size=b,checks_inside=sum(l//b==r//b for l,r in S),W14=len(schedule(14,block=b)),W146=len(schedule(146,block=b)),W190=len(schedule(190,block=b)),first_block_rank=6*b-sum(r<b for _,r in S))for b in (16,24,26,32,33,36,64,96,106,107,117,127,128,156,200,256,512,1024,2048,4026)])
    # Verify a finite-block, arbitrary-order bound with the actual beta basis.
    coeff=[[F[b*d%4095] for b in beta] for d in (3,9,33)]
    from functools import reduce
    from operator import xor
    sums=[[reduce(xor,[v[i] for i in bits(m)]) for v in coeff]for m in range(1,64)]
    cubic=[(i+1,c[0]) for i,c in enumerate(sums) if c[1:]==[0,0]]
    assert len(cubic)==1 and cubic[0][1]
    def bound(n):
        best=0;need=0
        while need+(107+(1<<best))//(1<<best)<=n:
            need+=(107+(1<<best))//(1<<best);best+=1
        return best
    assert (bound(202),bound(188))==(3,2)
    obj.update(single_cubic=cubic,any_order_cap={str(w):19*w+19*bound(202)+bound(188)for w in (14,24,146,156,190,200)})
    Path('chien.json').write_text(json.dumps(obj,indent=2))
    print(tested,obj['thresholds'],cubic)
if __name__=='__main__':main()
