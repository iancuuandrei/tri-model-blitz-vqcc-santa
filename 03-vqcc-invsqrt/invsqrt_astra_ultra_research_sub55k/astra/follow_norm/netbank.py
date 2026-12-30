from parity import *
import struct,itertools
def variants(head,o,v,m):
    L=len(m[0])
    opts=[[0] for i in range(10)]
    for i,g in enumerate(o[:4]):
        opts[2*i+2]=g
    for k in range(1,10,2):
        s=implied(head,v,L,k)
        d=(k+int(L==6))//2
        key=tuple(s.index(i) for i in range(L-d))
        good=[a for a,p in enumerate(m) if p[d:]==key]
        if not good:return
        opts[k]=good
    def tag(k,mask):
        s=implied(head,v,L,k) if k%2 else list(range(L-k//2))+[-1]*(k//2)
        out=0
        for i,(a,b) in enumerate(head):
            if (mask>>i)&1:
                if max(s[a],s[b])>=0:out|=1<<i
                s[a],s[b]=s[b],s[a]
        return out
    def prune(k):return list({tag(k,z):z for z in opts[k]}.values())
    lastset=set(opts[9]);final={}
    for i in opts[1]:
        for j in opts[8]:
            if i^j in lastset:final[tag(1,i),tag(8,j),tag(9,i^j)]=(i,j,i^j)
    if not final:return
    for vals in product(*(prune(k) for k in (2,3,4,5,6,7))):
        for a,b,c in final.values():
            yield unfold(head,[0,a,*vals,b,c])
def code(v):return tuple((a<<14)|(b<<10)|z for a,b,z in v)
def bank():
    odds=collections.defaultdict(list)
    for h,o in words(5):
        m=make_opts(h,5)
        for v in set(m):
            for sample in variants(h,o,v,m):
                net=[(2*a+1,2*b+1,t)for a,b,t in sample]
                odds[v].append(net)
    data={};count=0
    for h,o in words(6):
        m=make_opts(h,6)
        for v in odds:
            head=[(2*i,2*v[i]+1,682)for i in range(5)]
            for sample in variants(h,o,v,m):
                e=[(2*a,2*b,t)for a,b,t in sample]
                for od in odds[v]:
                    net=head+e+od
                    count+=1
                    if count>3000000:raise ValueError(count)
                    # Keep candidate controls, since a choice where both
                    # inputs are zero can change the control span.
                    yield net
def write():
    count=0
    with open('nets.txt','w') as f:
        for net in bank():
            f.write(' '.join(map(str,code(net)))+'\n');count+=1
    print(count,peak())
if __name__=='__main__':write()
