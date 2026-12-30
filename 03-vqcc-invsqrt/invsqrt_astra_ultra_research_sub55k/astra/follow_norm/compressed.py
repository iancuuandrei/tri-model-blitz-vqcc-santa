"""Exact over GF(2) on every leading-bit class.
Synthesize measurement repairs with state-dependent linear and quadratic terms."""
from env_local import *
from itertools import combinations
from functools import lru_cache
from netbase import P,span
from traces import system

# Coordinates are square-free bidegrees (degree <=1 in each of two lanes)
# with a constant slot and 11 possible coordinates per lane.
def idx(k,a,b):return 1<<(144*k+12*a+b)
def cf(v):return sum(idx(k,0,0) for k in range(10) if v>>k&1)
def bit(k,j,m):
    r=0
    for a in range(11-k):
        if m>>a&1:
            if k==0 and j==1 and a==10:r ^= idx(k,0,0)^idx(k,11,0)
            else:r ^= idx(k,0 if j else a+1,a+1 if j else 0)
    return r
# In class 0, replace x21 by 1 XOR x20. Products x_i x20 with i even 
# are stored in the now-unused x_i*x21 coefficient slots.
def product(k,m,n):
    r=0
    for a in range(11-k):
        if not (m>>a&1):continue
        for b in range(11-k):
            if n>>b&1:
                if k==0 and b==10:
                    if a!=10:r ^= idx(k,a+1,0)^idx(k,a+1,11)
                elif k<9 and a==b==10-k:r ^= idx(k,0,0)^idx(k,a+1,0)^idx(k,0,b+1)
                else:r ^= idx(k,a+1,b+1)
    return r
class Search:
    def __init__(self,data):
        self.data=data
        self.v={0:{},1:{}}
        for p in (0,1):
            for i in range(11):self.v[p]['x'+str(2*i+p)]=[1<<i]*10
            for t,_,pair in data['spec']:
                m=pair[p][2]
                self.v[p]['ab'[p]+str(t)]=m+[0]*(10-len(m))
        self.w={}
        for p in (0,1):
            for x,m in self.v[p].items():
                self.w[x]=[bit(k,p,m[k])for k in range(10)]
        self.q={}
        for a,m in self.v[0].items():
            for b,n in self.v[1].items():
                self.q[(a,b)]=[product(k,m[k],n[k]) for k in range(10)]
        self.aid=sorted(key for key in self.w if not key.startswith('x'))
    def check(self,F,A,target,cc=True):
        Flag={'c':1023,'P1':P[1],**F}
        V=[k for k in self.w if k in A or k.startswith('x')]
        terms={k:cf(v)for k,v in Flag.items()}
        for (z,v),(y,w) in combinations(Flag.items(),2):
            if z!='c':terms[z+'*'+y]=cf(v&w)
        for z,v in Flag.items():
            for x in V:
                terms[(z+'*'if z!='c' else '')+x]=sum(w for k,w in enumerate(self.w[x])if (v>>k)&1)
        for (a,b),m in self.q.items():
            if a in V and b in V:terms[a+'*'+b]=sum(m)
        u=list(terms)
        row=sum(self.w[target]) if isinstance(target,str)else cf(target)
        _,fn=system(list(terms.values()))
        sol=fn(row)
        if sol is not None:return [u[j] for j in sol]
        if not cc:return None
        best=None
        for i in range(1,9):
            m=self.q['x'+str(20-2*i),'x'+str(21-2*i)]
            extra=[sum(w for k,w in enumerate(m)if v>>k&1)for v in Flag.values()]
            _,fn=system(list(terms.values())+extra)
            sol=fn(row)
            if sol is not None:
                result=[u[j]for j in sol if j<len(u)] + ['cc'+str(i)+'_'+','.join(list(Flag)[j-len(u)] for j in sol if j>=len(u))]
                if best is None or len(result)<len(best):best=result
        return best
def demo():
    data=json.load(open('pair4x.json'))
    test=Search(data)
    for h in [0,1020]:
        A=test.aid.copy()
        for i in range(9,1,-1):
            K=[s for s in range(2,i+1) if (P[s]&h).bit_count()%2]
            if K==[i]:continue
            F={str(j):P[j]^(P[min(K)]if j in K else 0)for j in range(2,i+1)if not K or j!=min(K)}
            target=F.pop(str(i))
            print(h,i,'pay',test.check(F,A,target))
            for z in ('a'+str(i-1),'b'+str(i-1)):
                if z in A:
                    A.remove(z)
                    print('erase',z,test.check(F,A,z,False))
    print(peak())
if __name__=='__main__':demo()

