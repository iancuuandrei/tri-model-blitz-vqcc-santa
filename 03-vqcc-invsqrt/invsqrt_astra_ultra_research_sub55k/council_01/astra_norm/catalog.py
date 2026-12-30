# SPDX-License-Identifier: Apache-2.0
from graphs import *
def closure(p,k):
    n=len(p)
    r=p[k:]+[-1]*k
    for i in range(n-k,n):
        j=i
        while j in r:j=r.index(j)
        r[i]=j
    assert sorted(r)==list(range(n))
    return r
def anchors(n,s):
    count=0
    for line in open('perm%d.txt'%n):
        val,*b=line.split()
        if sum(map(int,b[:3]))!=s:continue
        p=[int(c,16) for c in val]
        count+=1
        yield [closure(p,k) for k in range(3)]
def make(n,s):
    tally=collections.Counter()
    anchors0=list(anchors(n,s))
    if n==11 and s==14:
        assert {tuple(tuple(u)for u in m)for m in anchors0}=={tuple(tuple(u) for u in maps(e)) for e in nc(10)}
    assert n==6 or len(anchors0)==(42 if n==11 else 168)
    with open('forest%d.dat'%n,'w',encoding='ascii') as f:
        for t,m,r in anchors0:
            for a,b,c in itertools.product(graphs(t),graphs(m),graphs(r)):
                assert len(a+b+c)==s
                tally[len(a),len(b),len(c)]+=1
                print(*t,len(a),len(a+b),*a,*b,*c,file=f)
    print(n,s,len(anchors0),sum(tally.values()),tally,peak())
if __name__=='__main__':make(int(sys.argv[1]),int(sys.argv[2]))

