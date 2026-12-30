from traces import *
from itertools import product,combinations
def normed(x):
    return x^sum(((x&2047)&((1<<(11-k))-1))<<(k*11) for k in range(10))
def dep(v):
    P={};null=[]
    for i,x in enumerate(v):
        z=1<<i
        while x and (h:=x.bit_length()) in P:
            x^=P[h][0];z^=P[h][1]
        if x:P[x.bit_length()]=(x,z)
        else:null.append(z)
    return null
def combo(b,z):
    x=0
    while z:
        j=z&-z;x^=b[j.bit_length()-1];z^=j
    return x
def restrict(v,j):
    # Constraints after Pj and all P > j were cleared.
    def tail(x):
        return sum((((x>>(k*11))^(x>>((k-1)*11)))&((1<<(11-k))-1))<<(k*11)for k in range(j,10))
    return [(z,combo(v,z)) for z in dep(list(map(tail,v)))]
def cross(a,b):
    v=0
    for k in range(10):
        m=(1<<(11-k))-1
        x=(a>>(k*11))&m;y=(b>>(k*11))&m
        while x:
            t=x&-x;v|=y<<(k*121+11*(t.bit_length()-1));x^=t
    return v
def unit(k):return 1<<(121*k+12*(10-k))
def quad(net,j):
    base=model(net)
    vals=[normed(x) for x in base[11:]]
    q=restrict(vals,j)
    v=base[:11]+[x[1] for x in q]
    coords=list(product(range(len(v)),repeat=2))
    basis=[unit(k) for k in range(j-1)]+[cross(v[i],v[l]) for i,l in coords]
    _,test=system(basis)
    sol=test(unit(j-1))
    if sol is None:return len(q),None
    return len(q),[coords[t-j+1] if t>=j-1 else 'lead%d'%t for t in sol]
if __name__=='__main__':
    for j in range(2,10):print(j,quad(nm(),j))

