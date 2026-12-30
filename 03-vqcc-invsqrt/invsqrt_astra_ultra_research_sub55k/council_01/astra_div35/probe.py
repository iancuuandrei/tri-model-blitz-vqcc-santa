from env35 import *
from affine_erase import packed
from prefix import solve
from itertools import combinations
def check(d,t):
    names=['1']+list(d)
    f=[(1<<n)-1]+list(d.values())
    keys=names+['*'.join(p) for p in combinations(d,2)]
    q=f+[x&y for x,y in combinations(d.values(),2)]
    for name,val in t.items():
        out=solve(q,val)
        print(name,None if out is None else ' '.join(x for i,x in enumerate(keys) if out>>i&1))
n=1<<9
one=(1<<n)-1
v={j:packed((np.arange(n)>>(j-1))&1) for j in range(1,10)}
d={str(i):w for i,w in v.items()}
def maj(x,y,z):
    return x^((x^y)&(x^z))
def calc(j,r):
    a=1
    m=v[6]^v[j]
    b=lambda i:one^v[i]
    x=b(13-j);y=b(12-j)
    c1=x^(m&(x^y))
    c2=maj(c1,b(11-j),r[0]^one^v[j])
    c3=maj(c2,b(10-j),r[1]^one^v[j])
    z={f'c{j}{i}':t for i,t in enumerate((c1,c2,c3),1)}
    return z,(r[0]^b(11-j)^c1,r[1]^b(10-j)^c2)
r=(v[6]^v[5],v[6]^v[4])
c7,r7=calc(7,r)
c8,r8=calc(8,r7)
c9,r9=calc(9,r8)
print('possible price')
for base in (d,d|c7,d|c7|{'c82':c8['c82']},d|c7|c8):
    print(list(base))
    check(base,c7|c8|c9)
print('r',peak())
