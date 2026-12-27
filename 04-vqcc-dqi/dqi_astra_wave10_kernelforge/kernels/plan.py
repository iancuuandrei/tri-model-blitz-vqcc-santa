# SPDX-License-Identifier: Apache-2.0
# GF8 as 1, t, t^2, t^3=t+1. Interpolate binary points and one quadratic point.
from functools import cache
def mul(x,y):
    z=0
    while y:
        if y&1:z^=x
        x<<=1;y>>=1
        if x&8:x^=11
    return z
def parity(x):return x.bit_count()&1
def rank(rows):
    v={}
    for x in rows:
        while x:
            i=x.bit_length()-1
            if i not in v:v[i]=x;break
            x^=v[i]
    return len(v)
def chart():
    p,q=5,6
    m=[1,7,4,p,q,p^q]
    def solve(x):
        for i in range(64):
            if all(parity(sum(((l>>a)&(l>>b)&1)<<k for k,l in enumerate(m))&i)==((mul(1<<a,1<<b)>>x)&1) for a in range(3) for b in range(3)):return i
        raise AssertionError
    s=[solve(j) for j in range(3)]
    weights=[sum((s[j]>>i&1)<<j for j in range(3)) for i in range(6)]
    assert weights[3]==weights[4]^weights[5]
    u,v=weights[4:];t=u^v
    raw=t^(u<<3)
    a,b,c=p,q,p^q;d,e,f=p<<3,q<<3,(p^q)<<3
    stage=[(a^f,b^d,t<<3),(a^e,b^f,v^(t<<3)),(c^d,a^e,u^(v<<3)),(c^e,a^f,v^(v<<3)),(b^d,c^e,u)]
    terms=[(x^(q<<6),y^(p<<6),z) for x,y,z in stage]
    for i in (0,1,2):
        for j in (0,3):terms.append((m[i]<<j,m[i]<<6,weights[i]<<j))
    return m,weights,terms,raw
def schedule(terms,raw):
    n=len(terms)
    @cache
    def past(s):return rank([raw]+[z for i,(x,y,z) in enumerate(terms) if (s>>i)&1])
    @cache
    def future(s):return rank([t&63 for i,(x,y,z) in enumerate(terms) if not (s>>i)&1 for t in (x,y)])
    @cache
    def opt(s):
        if s==(1<<n)-1:return 0,[]
        return min((max(future(s)+past(s|1<<i),opt(s|1<<i)[0]),[i]+opt(s|1<<i)[1]) for i in range(n) if not (s>>i)&1)
    width,order=opt(0)
    print(width,order)
    s=0
    for i in order:
        t=s|1<<i
        print(i,terms[i],past(s),past(t),future(s),future(t));s=t
if __name__=='__main__':
    m,w,terms,raw=chart()
    print(m,w,raw)
    schedule(terms,raw)