# SPDX-License-Identifier: Apache-2.0
from helpers import *
import csv,collections
from functools import reduce
from operator import xor
def terms(n):
    x=iter(map(int,n))
    return list(zip(x,x,x))
def read(key):
    return [(e[0],terms(e[4:]))for e in map(str.split,(com/('newparents.txt' if int(key)>=38600 else 'parents.txt')).read_text().splitlines())]
def windows(name,how=-1):
    ps=read(name.split('_')[-1])
    for x in csv.DictReader((res/(name+'.tsv')).open(),delimiter=' '):
        if int(x['result'])==how:
            t,all=ps[int(x['pid'])]
            yield t,x,[all[int(i)]for i in x['indices'].split(',')]
def el(cols):
    D={};s=0;bad=0;L=[]
    for j,c in enumerate(cols):
        w=1<<j
        while c:
            i=c.bit_length()
            if i not in D:D[i]=(c,w);break
            old,m=D[i]
            w^=m;c^=old
        if not c:bad|=w;L.append(w)
    return len(D),((1<<len(cols))-1)^bad,L
def peel(t):
    while t:
        p,q,r=[el(z)[1]for z in zip(*t)]
        f=(p&q)|(q&r)|(r&p)
        if not f:break
        t=[x for j,x in enumerate(t) if not f>>j&1]
    return t
def span(cols):
    a=[0]
    for v in cols:a+=[x^v for x in a]
    return a
def row(cols):
    rows=[]
    for i in range(max(cols).bit_length()):
        v=sum(((x>>i)&1)<<j for j,x in enumerate(cols))
        if v and el(rows+[v])[0]>len(rows):rows.append(v)
    return rows
def stats(t):
    axes,sz,info=list(zip(*t)),[],[]
    for z in range(3):
        x,y=axes[(z+1)%3],axes[(z+2)%3]
        rows=row(x)
        mat=[]
        for w in span(row(axes[z]))[1:]:
            a=[reduce(xor,(m for j,m in enumerate(y) if w&v&(1<<j)),0) for v in rows]
            mat.append(el(a)[0])
        info.append((len(row(axes[z])),tuple(sorted(collections.Counter(mat).items()))))
    return tuple(sorted(info))
if __name__=='__main__':
    for name in sys.argv[1:]:
        c=collections.Counter();freq=collections.Counter()
        for typ,x,t in windows(name):
            t=peel(t);dims=tuple(sorted(el(q)[0]for q in zip(*t)))
            c[typ,len(t),dims]+=1
            if len(t)==12 and dims[-1]==8 and sum(freq.values())<100:freq[stats(t)]+=1
        print(name,sum(c.values()),c.most_common(12),freq.most_common(3))
