from core import *
def canonical(p,extra):
    V=sorted(set(extra)-set(p.starts))
    return p.starts+V

class Universe:
    """Reachability with all arithmetic rules in a finite universe. Python bitsets
    propagate every singleton omission in parallel. No time, depth or schedule cutoff."""
    def __init__(self,p,extra):
        values=self.v=canonical(p,extra)
        self.p=p;s=self.s=len(p.starts);n=self.n=len(values)
        self.ix=ix={v:i for i,v in enumerate(values)}
        self.roots=roots=sorted(ix[v] for v in p.targets if ix[v]>=s)
        self.ops=ops=[[] for _ in values]
        self.helpers=H=sorted(set(range(s,n))-set(roots))
        def add(i,a,b,o):
            v=ix.get(i,-1)
            if v>=s and v!=a and v!=b:ops[v].append((a,b,o))
        if 1 in ix and ix[1]>=s:add(1,0,0,'/')
        for a,x in enumerate(values):
            for b in range(a+1):
                y=values[b]; add(x+y,a,b,'+')
                if x>y:add(x-y,a,b,'-')
                if x<y:add(y-x,b,a,'-')
                if x>1 and y>1:add(x*y,a,b,'*')
                if x>y and x%y==0:add(x//y,a,b,'/')
                if y>x and y%x==0:add(y//x,b,a,'/')
        self.raw_edges=sum(map(len,ops))
        # Simultaneously find all single deletion consequences
        full=(1<<n)-1
        self.reach=reach=[full]*s+[0]*(n-s)
        while True:
            changed=False
            for z in range(s,n):
                tmp=reach[z]
                for a,b,o in ops[z]:tmp|=reach[a]&reach[b]
                tmp&=~(1<<z)
                if tmp!=reach[z]:changed=True;reach[z]=tmp
            if not changed:break
        assert all(reach[z] & 1 for z in roots)
        locked=full
        for z in roots:locked&=reach[z]
        self.mandatory=[u for u in H if not ((locked>>u)&1)]
        for z in range(s,n):ops[z]=[(a,b,o) for a,b,o in ops[z] if (reach[a]&reach[b])>>z&1]
        # A paid helper must also be on a path to at least one demanded output.
        self.useful=useful=set(roots)
        todo=list(roots)
        while todo:
            z=todo.pop()
            for a,b,o in ops[z]:
                for u in (a,b):
                    if u>=s and u not in useful:
                        useful.add(u);todo.append(u)
        self.effective=sum(len(ops[u]) for u in useful)
        self.options=set(useful)-set(roots)-set(self.mandatory)
        self.dependencies=self.dep=[[] for _ in range(n)]
        for z in self.useful:
            for a,b,o in ops[z]:
                self.dep[a].append((b,z,o))
                if b!=a:self.dep[b].append((a,z,o))

    def close(self,excluded=(),extra=()):
        available=(set(range(self.s))|self.useful)-set(excluded)
        h=set(range(self.s))|set(extra)
        stack=list(h)
        while stack:
            a=stack.pop()
            for b,z,o in self.dep[a]:
                if z in available and z not in h and b in h:h.add(z);stack.append(z)
        return h
    def survey(self,old):
        org=set(old)
        return dict(n=self.n,full_rules=self.raw_edges,viable_rules=self.effective,forced=len(self.mandatory)+len(self.roots),
          options=len(self.options),dead=self.n-self.s-len(self.useful),orig_optional=sum(self.v[u] in org for u in self.options),
          forced_outside=sum(self.v[u] not in org for u in self.mandatory),components=0)

def variants(i,g,h):
    vals=set(g.v)
    near=set()
    for line in (ROOT/f'results/{i}_neutral.txt').read_text().splitlines():
        x,y,u,v=map(int,line.split());near.update((x,y))
    return {'A':vals,'A2':vals|near,'AB':vals|set(h.v),'AB2':vals|near|set(h.v)}
def inspect():
    P=load();A=programs();B=programs(SCRATCH);stats=[]
    for i in IDS:
        g=Graph(P[i],A[i]);h=Graph(P[i],B[i])
        for name,val in variants(i,g,h).items():
            u=Universe(P[i],val)
            stats.append(dict(id=i,mode=name,ref=len(A[i]),**u.survey(g.v)))
            print(i,name,*list(stats[-1].values())[3:],flush=True)
    table('results/universe.csv',stats)
if __name__=='__main__':inspect()
