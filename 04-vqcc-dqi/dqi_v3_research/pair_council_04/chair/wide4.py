# SPDX-License-Identifier: Apache-2.0
"""Variable interpolation blocks. Adapt the three-coefficient HMR relation of neon_partition.
For length >=4 retain the highest product in its own temporary until all earlier payments are done.
"""
import json,sys
from functools import lru_cache
from three_factor import OLD,BASE
from paired4 import Paired,plan,count,step,P,Counter
from shared4 import remainder
from split4 import split,frontier,Circuit,pack,unpack,call,maps
from complement import module
from boolean import mul

def base_live(m):
    i=33-m
    return 840 if i<6 else 855-3*i
def words(m):return (876-base_live(m))//12
def lengths(n,free):
    assert free>=1
    cap=max(3,free+1)
    return [cap]*(n//cap)+([n%cap] if n%cap else [])
def products(n,free):return n+len(lengths(n,free))

@lru_cache(maxsize=None)
def interpolation(b):
    roots=[a for a in range(4096) if module["frob"](a,6)==a][:b]
    E=module["p_from_roots"](roots)
    M=[]
    for a in roots:
        q,rem=module['p_divmod'](E,[a,1])
        assert not any(rem)
        d=module["finv"](module["p_eval"](q,a))
        L=[mul(d,u) for u in q]
        cols=[1]
        while len(cols)<b:cols.append(mul(cols[-1],a))
        M.append(([1,a],cols,L))
    M.append(([0,1],[0]*(b-1)+[1],E))
    # Verify both rows of the convolution for every basis vector of the block.
    for j in range(2):
        for k in range(b):
            value=[0]*(b+1)
            for form,z,g in M:
                u=mul(form[j],z[k])
                for i,w in enumerate(g):value[i]^=mul(u,w)
            assert value==[int(i==j+k) for i in range(b+1)]
    return M

def repay(t,w,L):
    for k,i in enumerate(w):
        t.measure(i)
        for u,tw,v in L:
            for a,b in maps(tw)[1][k]:t.pay(u[a],v[b])
        t.finish_measure()

def section(t,s,p,buf,j,b):
    # The first two outputs never overlap the block's sources.
    # B=2,3 deposit the degree-B term directly into the penultimate source, only at the end.
    data=buf[j+2:j+2+b]
    assert len(data)==b
    dst=buf[j:j+2]
    if b==3:dst=dst+[t.alloc(12),data[1]]
    elif b==2:dst=dst+[data[0]]
    elif b>3:dst=dst+[t.alloc(12) for _ in range(b-1)]
    assert len(dst)==b+1
    for (a,e),row,col in interpolation(b):
        top=(a==0)
        if top:
            left=s;right=data[-1]
        else:
            left=p;right=data[0]
            t.add_scaled_const(s,e,p)
            for v,w in zip(data[1:],row[1:]):t.add_scaled_const(v,w,right)
        t.product_multi(left,0,right,0,[(dst[i],v) for i,v in enumerate(col) if v])
        if not top:
            for v,w in zip(data[1:],row[1:]):t.add_scaled_const(v,w,right)
            t.add_scaled_const(s,e,p)
    if b==3:
        t.add(dst[2],data[0])
        repay(t,dst[2],[(s,0,data[1]),(p,0,data[2]),(s,1,data[2])])
    elif b>3:
        for i in range(2,b+1):
            t.add(dst[i],data[i-2])
            L=[(s,0,data[i-1])]
            if i<b:L.append((p,0,data[i]))
            repay(t,dst[i],L)

def expand(t,s,p,buf):
    # buf = [low0,low1,C0,...,C_(n-1)] -> low + (X^2+sX+p)C, leading coefficient implicit.
    n=len(buf)-2
    chunks=lengths(n,len(t.free)//12)
    start=t.o.copy();j=0;free=len(t.free)
    for b in chunks:
        section(t,s,p,buf,j,b)
        assert len(t.free)==free
        j+=b
    assert j==n
    t.add(p,buf[n]);t.add(s,buf[n+1])
    assert count(t.o-start)==42*(n+len(chunks))

def splitwide(data,n,r,back,lo,lib,live):
    if not back:return split(data,n,r,False,lo,lib,live)
    m=r-2
    assert base_live(m)==live
    t=Circuit(data+[[0]*12 for i in range(70-r)],n,max_spare=12*words(m),hash_events=False)
    t.words=t.words[:r]
    A,B=t.words[:2];Z,Y=t.alloc(12),t.alloc(12)
    expand(t,A,B,[Z,Y]+t.words[2:])
    t.swap(A,Z);t.swap(B,Y);t.stage("variable-length product")
    d=unpack([[t.v[j] for j in w] for w in t.words],n)
    q=unpack([[t.v[j] for j in w] for w in (Z,Y)],n)
    call(lib.choice_xor,n,r,d,lo,q)
    assert not q.any()
    for word in (Z,Y):
        for i in word:t.v[i]=0
        t.release_word(word)
    bill=t.summary();v=t.export_planes()
    bill['Q']+=live-840
    for z in bill['stages']:z['peak_Q_so_far']+=live-840
    assert bill["T"]==42*products(m,words(m)-2) and bill["Q"]<=876
    return v,bill

class Wide(Paired):
    def __init__(self,data,n,m):
        super().__init__(data,n,m)
        diff=12*words(m)-36
        self.v.extend([0]*diff);self.max_q+=diff
        self.free=list(reversed(range(840,self.max_q)))
        self.spare=set(self.free)
    def output(self):
        assert self.pending is None and self.spare==set(range(840,self.max_q))
        assert not any(self.v[840:])
        return [[self.v[j] for j in w] for w in self.words if w is not None]

def change(t,s,p,d,restore):
    if restore:expand(t,s,p,d)
    else:remainder(t,s,p,d,False)

def active(t,back):
    m=t.m;b,v,a,u=t.words[m:m+4];d=t.words[37:37+m]
    def qchange():
        p=t.product(a,0,b,0)
        t.add(a,b);change(t,b,p,d,not back);t.add(a,b)
        t.product(a,0,b,0,erase=p)
    if back:t.update(b,v);t.update(a,u)
    if m==1:t.unscale(back)
    else:
        if back:qchange()
        t.product(a,0,d[1],0,target=d[0]);t.scale(d[0],[u],divide=not back)
        t.add(a,b);t.product(b,0,d[1],0,target=d[0]);t.add(a,b)
        t.scale(d[0],[v],divide=not back)
        t.product(b,0,d[1],0,target=d[0])
        if not back:qchange()
    if not back:t.update(a,u);t.update(b,v)
def inactive(t,back):
    m=t.m
    if not back:t.run_tellegen_lagrange(plan(m),reverse=False)
    if m>1:change(t,t.words[m+2],t.words[m+3],t.words[37:37+m],back)
    if back:t.run_tellegen_lagrange(plan(m),reverse=True)

def evalT(m,back):
    return 234+(42*((3*m-5)//2+4+products(m-2,words(m)-int(not back))) if m>1 else 0)

def wide_gates(Q,n,m,back):
    bills=[]
    def machine(data,bulk):
        t=Wide(data,n,m)
        (active if bulk else inactive)(t,back)
        t.stage("shared remainder with variable product")
        bills.append(t.summary())
        return t.output()
    Q=machine(Q,back);block=Q[m:m+4]
    out,b=step(block if back else block[2:]+block[:2],n,back)
    bills.append(b);Q[m:m+4]=out[2:]+out[:2] if back else out
    Q=machine(Q,not back)
    total=sum((Counter(p['ops']) for p in bills),Counter())
    expected=42*(m+1)+evalT(m,back)+2*P[m]['T']+288+int(back)
    peak=max(v["Q"] for v in bills)+base_live(m)-840
    assert count(total)==expected and peak<=876
    return Q,total,peak
def ledger():
    ms=range(33,0,-2)
    a=[sum(evalT(m,rev) for m in ms) for rev in (False,True)]
    b=sum(42*products(m,words(m)-2) for m in ms if m>1)
    return a,b
if __name__=="__main__":
    for b in range(1,11):interpolation(b)
    print("VERIFIED products; PROJECTED",ledger())
