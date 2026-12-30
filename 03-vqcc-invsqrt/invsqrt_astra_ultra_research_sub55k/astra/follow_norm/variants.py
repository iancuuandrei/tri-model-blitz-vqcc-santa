from sparseproof import *
from quadspan import *
from make_pairs import unpack
from controlspace import bothnets,frequency
import collections
def decode(net,t,a):
    x=combo(model(net),a)
    m=[x>>(11*k)&2047 for k in range(t+1)]
    return ([i for i in range(17) if a>>(11+i)&1],[i for i in range(11) if a>>i&1],m)
def options(net,t):
    v=model(net)
    for u in product(*[([0,1,2] if i>0 else [0,1,2]) for i in range(t)]):
        if u.count(1)>t-1:continue
        mask=sum(2047<<(11*i)for i in range(10)if i>=t or u[i]!=1)
        rhs=sum(1<<(11*i+10-i)for i in range(t+1) if i==t or u[i]==2)
        b=[z&mask for z in v]
        _,solve=system(b)
        s=solve(rhs)
        if s is None:continue
        nv=dep(b)
        if len(nv)>17:continue
        sol=sum(1<<j for j in s)
        yield u,sol,nv
def case(d,t):
    a,b=d['nets']
    left={u:(x,y) for u,x,y in options(a,t)}
    for u,r,w in options(b,t):
        p=tuple(2 if i==2 else 1-i for i in u)
        if p in left:
            l,w2=left[p]
            yield (u,l,w2,r,w)
def main():
    d=json.load(open('pair4x.json'))
    for t in (2,6,7,8):
        z=list(case(d,t))
        print(t,len(z),sum(1<<(len(a)+len(b))for _,_,a,_,b in z))
        print(z[:4],flush=True)
if __name__=='__main__':main()
