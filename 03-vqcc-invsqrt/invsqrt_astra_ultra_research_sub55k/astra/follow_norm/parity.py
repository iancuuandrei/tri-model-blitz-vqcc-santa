from factor import *
from itertools import permutations
def make_opts(head,n):
    t=[]
    for mask in range(1<<len(head)):
        perm=list(range(n))
        for i,(a,b) in enumerate(head):
            if (mask>>i)&1:perm[a],perm[b]=perm[b],perm[a]
        t.append(tuple(perm))
    return t
def implied(head,v,n,k):
    t=list(range(n))
    if len(head)==7:
        # active tokens originally in odd lane, matched to even locations
        st=[v[i] if v[i]+(k+1)//2<n else -1 for i in range(5)]+[-1]
    else:
        iv=[v.index(i) for i in range(5)]
        st=[iv[i] if iv[i]+k//2<n else -1 for i in range(5)]
    return st
def candidates(head,o,v,m):
    L=len(m[0])
    opts=[[0] for i in range(10)]
    for i,g in enumerate(o[:4]):
        opts[2*i+2]=g
    for k in range(1,10,2):
        s=implied(head,v,L,k)
        d=(k+int(L==6))//2
        # element at output d..L-1 in final path must come from slot s.index(element)
        key=tuple(s.index(i) for i in range(L-d))
        good=[a for a,p in enumerate(m) if p[d:]==key]
        if not good:return
        opts[k]=good
    lim=0
    for mask in product(*opts[:9]):
        if mask[1]^mask[8] in opts[9]:
            yield unfold(head,list(mask)+[mask[1]^mask[8]])
            lim+=1
def both():
    odds=collections.defaultdict(list)
    for h,o in words(5):
        m=make_opts(h,5)
        for v in set(m):
            # if k=1, output i needs slot v[i]
            for sample in candidates(h,o,v,m):
                net=[(2*a+1,2*b+1,t)for a,b,t in sample]
                odds[v].append(net)
    print('odd',len(odds),{k:len(v)for k,v in odds.items()},flush=True)
    for h,o in words(6):
        m=make_opts(h,6)
        for v in odds:
            head=[(2*i,2*v[i]+1,682)for i in range(5)]
            for sample in candidates(h,o,v,m):
                yield v,head,[(2*a,2*b,t)for a,b,t in sample],odds[v]
def main():
    seen=set();c=collections.Counter();best={}
    for v,head,e,ods in both():
        net=head+e+ods[0]
        key=tuple(model(net))
        if key in seen:continue
        seen.add(key)
        care(net)
        h,hits=priority(net)
        cc=(v,h)
        c[cc]+=1
        if cc not in best:best[cc]=net
    print('distinct',len(seen),len(c))
    for (v,b),q in c.items():
        n=best[v,b]
        hits=priority(n)[1]
        print(v,b,hits,q)
        if len(hits)>1:print(n)
    save('parity.json',dict(total=len(seen),entries=[dict(perm=v,mask=b,count=q,net=best[v,b]) for (v,b),q in c.items()]))
if __name__=='__main__':main()
