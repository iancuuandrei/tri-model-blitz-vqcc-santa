"""Independent check of basis support, deletion witnesses and exact cut trees.
No C++ search code is called. The flow proof uses integer capacities only.
"""
from core import *
from collections import deque
from math import gcd
import time
class Test:
 def __init__(self,g):
    v=list(dict.fromkeys(g.v));self.v=v;self.ix=ix={x:i for i,x in enumerate(v)}
    self.n=n=len(v);self.s=s=g.s
    self.H=H=set(range(s,n))-{ix[t] for t in g.p.targets}
    self.pa={};self.nflows=0
    # Forward differentiation, modulo a number larger than all factors.
    # We check the whole support against the separately computed rational result.
    p=(1<<61)-1
    deriv=[{} for _ in range(s)]
    base=set()
    for i in range(s,n):
        j=g.first[v[i]]; op=g.op[j];a,b=(ix[g.v[x]] for x in g.parents[j]);self.pa[i]=(a,b)
        if op=='+': coef=(1,1);z=(v[i],min(v[a],v[b]),max(v[a],v[b]),'+')
        if op=='-': coef=(1,-1);z=(v[a],min(v[i],v[b]),max(v[i],v[b]),'+')
        if op=='*': coef=(v[b],v[a]);z=(v[i],min(v[a],v[b]),max(v[a],v[b]),'*')
        if op=='/':
            inv=pow(v[b],-1,p)
            coef=(inv,-v[i]*inv)
            z=(v[a],min(v[i],v[b]),max(v[i],v[b]),'*') if v[i]!=1 else (1,0,0,'1')
        base.add(z);row={i:1}
        for parent,k in zip((a,b),coef):
            for x,t in deriv[parent].items():row[x]=(row.get(x,0)+k*t)%p
        deriv.append(row)
    relations=set()
    if 1 in ix and ix[1]>=s:relations.add((1,0,0,'1'))
    # Independently enumerate each pair and reverse an equality with subtraction
    # or exact division using the largest value as reference.
    for z in v:
        for x in v:
            if x>z:continue
            if z-x>=x and z-x in ix:relations.add((z,x,z-x,'+'))
            if x>1 and x*x<=z and z%x==0 and z//x in ix:relations.add((z,x,z//x,'*'))
    assert base<=relations
    core=set()
    for z,a,b,o in relations-base:
        t=deriv[ix[z]].copy()
        if o!='1':
            for y,c in ((a,b if o=='*' else 1),(b,a if o=='*' else 1)):
                for x,r in deriv[ix[y]].items():t[x]=(t.get(x,0)-c*r)%p
        core|={x for x,c in t.items() if c}
    supplied=(ROOT/'data'/('cut_'+g.p.id+'.txt')).read_text().splitlines()
    self.P={i for i in range(s,n) if int(supplied[1+i-s].split()[3])}
    self.core=core
    assert self.P==set(range(s,n))-core
    self.imp={i:set(self.pa[i])&H for i in self.P}
    self.wait=defaultdict(set)
    for i,S in self.imp.items():
        for z in S:self.wait[z].add(i)
 def boundary(self,D):return {v for v in self.P-D if self.imp[v]&D}
 def flow(self,p,q,Y,N,return_D=False):
    # Sparse augmenting paths. Only an attained integer flow is needed
    # to certify a leaf. p and q are the reward and price per vertex.
    self.nflows+=1
    s=2*self.n;t=s+1;big=10**7
    adj=[{} for _ in range(t+1)]
    def edge(a,b,k):
        adj[a][b]=adj[a].get(b,0)+k;adj[b].setdefault(a,0)
    for u in self.H:
        edge(s,u,p+big*(u in Y))
        if u in N:edge(u,t,big)
    for v in self.P:
        for i in self.imp[v]:edge(i,v+self.n,big)
        edge(v+self.n,v if v in self.H else t,q)
    total=0
    while True:
        parent={s:s};todo=deque([s]);m={s:big}
        while todo and t not in parent:
            a=todo.popleft()
            for b,w in adj[a].items():
                if w and b not in parent:
                    m[b]=min(w,m[a]);parent[b]=a;todo.append(b)
        if t not in parent:break
        total+=m[t];b=t
        while b!=s:
            a=parent[b];adj[a][b]-=m[t];adj[b][a]+=m[t];b=a
    D=self.H&set(parent)
    assert Y<=D and not N&D
    assert total==(len(self.H)-len(D))*p+q*len(self.boundary(D))
    return (D,total) if return_D else total
 def prove(self,d,g):
    # Independent separation. Search for a positive integer price giving a
    # valid max-flow contradiction. Otherwise branch on a long dependency chain.
    H=self.H
    def rec(Y,N):
        if len(H-N)<d:return ['few']
        left,value=self.flow(0,1,Y,N,True) if Y else (set(),0)
        if value>=g:return ['lb',0,1]
        right=H-N
        while True:
            x,y=len(left),len(right)
            a=len(self.boundary(left));b=len(self.boundary(right))
            assert x<d<=y and a<b,(x,y,a,b,d,g)
            p=b-a;q=y-x;l=gcd(p,q);p//=l;q//=l
            mid,total=self.flow(p,q,Y,N,True)
            if total>p*(len(H)-d)+q*(g-1):return ['lb',p,q]
            if total==p*(len(H)-x)+q*a:break
            if len(mid)>=d:right=mid
            else:left=mid
        node=max(right-left,key=lambda u:((len(self.wait[u])+1)*(len(self.imp.get(u,()))+1),-u))
        return ['branch',node,rec(Y|{node},N),rec(Y,N|{node})]
    return rec(set(),set())
 def replay(self,d,g,proof):
    def go(t,Y,N):
        if t==['few']:assert len(self.H-N)<d;return 1
        if t[0]=='lb':
            p,q=t[1:];assert p>=0 and q>0
            assert self.flow(p,q,Y,N)>p*(len(self.H)-d)+q*(g-1)
            return 1
        _,u,l,r=t
        assert t[0]=='branch' and u in self.H-Y-N
        return go(l,Y|{u},N)+go(r,Y,N|{u})
    return go(proof,set(),set())
if __name__=='__main__':
    P=load();A=programs()
    group='242' if 'priority' in sys.argv else '12'
    rows0=list(csv.DictReader(open(ROOT/('results/boundary'+group+'.csv'))))
    if group=='242':rows0=[r for r in rows0 if r['goal']=='rho145']
    proof=[];t0=time.process_time()
    for r in rows0:
        i=r['id'];c=Test(Graph(P[i],A[i]))
        g=int(r['lower']);d=int(r['min_deletions'])
        D={c.ix[int(v)] for v in r['deletion_values'].split()}
        assert D<=c.H and len(D)>=d and len(c.boundary(D))==g==int(r['upper'])
        t=c.prove(d,g);leaves=c.replay(d,g,t)
        proof.append(dict(id=i,goal=r['goal'],d=d,g=g,leaves=leaves,D=sorted(D),tree=t))
        print(i,d,g,leaves,c.nflows,round(time.process_time()-t0,2),flush=True)
    save('evidence/boundary_trees'+('_priority' if group=='242' else '')+'.json',proof)
