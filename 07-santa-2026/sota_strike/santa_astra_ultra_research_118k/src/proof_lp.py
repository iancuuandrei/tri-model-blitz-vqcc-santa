"""Lower bounds for *arbitrary joint synthesis* over finite value universes.

Everything in the relaxation has a short exact rationale. The LP is only a
source of multipliers. Rounding them, checking signs and correcting column
residuals on [0,1] gives a lower bound using integers, independent of the
solver's termination, status, primal estimates and numerical tolerances.
"""
from universe import *
import time,heapq
from itertools import combinations
SCALE=10**8
def instance(i,mode,P,A,B):
    p=P[i];a=Graph(p,A[i]);b=Graph(p,B[i])
    return Universe(p,variants(i,a,b)[mode])
class Relax:
    def __init__(self,u):
        self.u=u
        self.all=list(sorted(u.useful))
        self.needed=set(u.mandatory)|set(u.roots)
        self.rules=R=[]
        self.byhead=bh=defaultdict(list)
        self.byparent=bp=defaultdict(list)
        self.arcs=arcs=defaultdict(list)
        self.incoming=defaultdict(list)
        self.trip=defaultdict(list)
        for z in self.all:
            for a,b,o in u.ops[z]:
                j=len(R)+u.n
                bh[z].append(j)
                R.append((z,a,b,o))
                self.trip[tuple(sorted([z,a,b]))].append(j)
                for x in sorted({a,b}):
                    bp[x].append(j);arcs[z,x].append(j)
        self.n=u.n+len(R)
        self.cost=[0]*self.n
        for z in self.all:self.cost[z]=1
        self.cl=[];self.entered=set()
        # Encoding (one-indexed signed variable references, rhs).
        self.base()
        self.base_size=len(self.cl)
    def row(self,pos,neg,rhs):
        self.cl.append((tuple([i+1 for i in pos]+[-(i+1) for i in neg]),rhs))
    def base(self):
        for v in range(self.u.s): self.row([v],[],1)
        for z in self.all:
            if z in self.needed:self.row([z],[],1)
            # Select exactly one producer for every active non-input.
            self.row(self.byhead[z],[z],0);self.row([z],self.byhead[z],0)
            if z not in self.u.roots:self.row(self.byparent[z],[z],0)
            for x in sorted(self.u.options):
                if z!=x and not (self.u.reach[z]>>x)&1:self.row([x],[z],0)
        pairs=sorted(set(tuple(sorted((a,b))) for a,b in self.arcs))
        for a,b in pairs:
            # At most one direction along a pair. It requires both values.
            e=self.arcs.get((a,b),[])+self.arcs.get((b,a),[])
            self.row([a],e,0);self.row([b],e,0)
        for S,e in sorted(self.trip.items()):
            if len(e)>1:
                for v in sorted(set(S)):self.row([v],e,0)
    def entry(self,C,z):
        assert z in C and set(C)<=self.u.useful
        return [q for v in sorted(C) for q in self.byhead[v] if not (set(self.rules[q-self.u.n][1:3])&C)]
    def cut(self,C,z):
        C=frozenset(C);key=(C,z)
        if key in self.entered:return
        self.entered.add(key)
        self.row(self.entry(C,z),[z],0)
    def solve(self):
        import numpy as np
        import scipy.optimize,scipy.sparse,warnings
        lengths=[len(x) for x,b in self.cl]
        rows=np.repeat(np.arange(len(lengths),dtype='int32'),lengths)
        col=np.fromiter((i for x,b in self.cl for i in x),'int32')
        rhs=np.array([-b for _,b in self.cl],dtype='float64')
        A=scipy.sparse.coo_matrix((-np.sign(col).astype('float64'),(rows,np.abs(col)-1)),shape=(len(self.cl),self.n)).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected')
            r=scipy.optimize.linprog(self.cost,A_ub=A,b_ub=rhs,bounds=(0,1),method='highs-ds',
            options=dict(threads=1,parallel=False,presolve=True,time_limit=35))
        if not r.success:raise RuntimeError(r.message)
        return r
    def cert(self,lp):
        coef=[(i,max(0,int(round(-v*SCALE)))) for i,v in enumerate(lp.ineqlin.marginals) if -v*SCALE>=0.5]
        return self.evaluate(coef),coef
    def evaluate(self,coefs):
        rem=[k*SCALE for k in self.cost];n=0
        for row,w in coefs:
            assert isinstance(w,int) and w>=0
            ids,rhs=self.cl[row];n+=w*rhs
            for v in ids:rem[abs(v)-1]+=w if v<0 else -w
        return n+sum(min(z,0) for z in rem)
    def separate(self,x,cap=300):
        cand={};u=self.u
        # The price of a cycle arc is the mass of recipes that do not use
        # that predecessor. Every active cycle must break at least once.
        graph=defaultdict(list)
        for (z,v),q in self.arcs.items():
            w=sum(x[i] for i in q)
            if w>1e-7 and v>=u.s:graph[z].append((v,max(0,x[z]-w)))
        def offer(C,z):
            C=frozenset(C)
            if len(C)<3 or (C,z) in self.entered or C in cand:return
            price=sum(x[q] for q in self.entry(C,z))
            if price<x[z]-1e-7:cand[C]=(x[z]-price,z)
        for z in self.all:
            if x[z]<1e-6:continue
            dist={z:0};heap=[(0,z)];prev={}
            while heap:
                cost,a=heapq.heappop(heap)
                if cost>dist[a]:continue
                for b,w in graph[a]:
                    d=cost+w
                    if d>=x[z]-1e-7:continue
                    if b==z:
                        chain={z};v=a
                        while v!=z:chain.add(v);v=prev[v]
                        offer(chain,z)
                    elif d<dist.get(b,2)-1e-9:
                        dist[b]=d;prev[b]=a;heapq.heappush(heap,(d,b))
        # Least fixed points at nested recipe thresholds expose larger
        # cycles with several cheap entry ways. Grow a connected obligation
        # from a required output through its still unresolved antecedents.
        for thresh in [1e-7,.03,.1,.25,.49,.66,.9]:
            ready=set(range(u.s))
            change=True
            while change:
                change=False
                for z in self.all:
                    if z in ready:continue
                    for j in self.byhead[z]:
                        _,a,b,_=self.rules[j-u.n]
                        if x[j]>=thresh and a in ready and b in ready:
                            change=True;ready.add(z);break
            pool=set(self.all)-ready
            for z in sorted(self.needed-ready):
                C={z};stack=[z]
                while stack:
                    a=stack.pop()
                    for j in self.byhead[a]:
                        if x[j]<thresh:continue
                        _,p,q,_=self.rules[j-u.n]
                        back=[v for v in (p,q) if v in pool]
                        if not back or C.intersection(back):continue
                        v=min(back,key=lambda h:(len(self.byhead[h]),h))
                        C.add(v);stack.append(v)
                offer(C,z)
        new=[]
        for C,(amt,z) in sorted(cand.items(),key=lambda item:(-item[1][0],len(item[0]),sorted(item[0])))[:cap]:
            self.cut(C,z);new.append((sorted(C),z))
        return new
def solve(i,mode,u,rounds=10,folder='evidence'):
    start=time.process_time()
    m=Relax(u);cuts=[];values=[]
    for step in range(rounds):
        lp=m.solve();v,q=m.cert(lp);values.append(v/SCALE)
        assert v/SCALE<=lp.fun+1e-4
        if step+1==rounds:break
        new=m.separate(lp.x)
        if not new:break
        cuts+=new
    raw=dict(id=i,mode=mode,universe=u.v,variables=m.n,base=m.base_size,cuts=cuts,scale=SCALE,weights=q,dual_numerator=v,
       rule_hash=hashlib.sha256(repr(m.rules).encode()).hexdigest())
    save(f'{folder}/{i}_{mode}_dual.json',raw)
    return dict(id=i,mode=mode,universe=u.n,raw_rules=u.raw_edges,eligible_rules=len(m.rules),constraints=len(m.cl),
      n_cuts=len(cuts),active_multipliers=len(q),objective_sequence=values,exact_numerator=v,scale=SCALE,lower_bound=(v+SCALE-1)//SCALE,cpu_s=time.process_time()-start)
def verify_certificate(path,p):
    z=json.loads(path.read_text())
    u=Universe(p,set(z['universe']))
    assert u.v==z['universe']
    m=Relax(u)
    assert m.base_size==z['base'] and z['scale']==SCALE
    assert hashlib.sha256(repr(m.rules).encode()).hexdigest()==z['rule_hash']
    for C,q in z['cuts']:m.cut(C,q)
    val=m.evaluate(z['weights'])
    assert val==z['dual_numerator']
    return (val+SCALE-1)//SCALE
if __name__=='__main__':
    mode=sys.argv[1];r=int(sys.argv[2]);pick=sys.argv[3] if len(sys.argv)>3 else 'all'
    P=load();A=programs();B=programs(SCRATCH)
    out=[]
    for i in (IDS if pick=='all' else [pick]):
        u=instance(i,mode,P,A,B)
        z=solve(i,mode,u,r)
        z['reference']=len(A[i]);z['check']=verify_certificate(ROOT/'evidence'/f'{i}_{mode}_dual.json',P[i])
        print(z,flush=True)
        out.append(z);save('results/dual_'+mode+'_'+pick+'.json',out)

