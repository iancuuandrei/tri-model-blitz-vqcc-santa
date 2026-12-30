from make_pairs import readbanks
from quadspan import *
def forms(net,j):
    b=model(net)
    q=restrict(b[11:],j)
    return b[:11]+[x[1] for x in q],q
def testpair(n1,n2,j):
    a= forms(n1,j)[0];b=forms(n2,j)[0]
    coords=list(product(range(len(a)),range(len(b))))
    basis=[unit(k)for k in range(j-1)]+[cross(a[i],b[l])for i,l in coords]
    _,test=system(basis)
    sol=test(unit(j-1))
    if sol is None:return
    return [coords[t-j+1] if t>=j-1 else 'lead%d'%t for t in sol]
def allnets():
    nets=readbanks()
    for f in ('reverse.txt','novel.txt','novel_mirror.txt'):
        for line in open(f):
            nets.append([(w>>14,(w>>10)&15,w&1023) for w in map(int,line.split())])
    return nets
if __name__=='__main__':
    nets=allnets()
    seen=set()
    for f in ['groups_pair.txt','mirrorpair.txt']:
        for l in open(f):
            i,j,m,*_=l.split();u,v=int(i),int(j)
            if int(m)!=226 or (u,v)in seen:continue
            seen.add((u,v))
            for t in (2,4,5,6):
                z=testpair(nets[u],nets[v],t)
                if z:print(u,v,t,len(z),z[:20],flush=True)
    print(len(seen),peak())

