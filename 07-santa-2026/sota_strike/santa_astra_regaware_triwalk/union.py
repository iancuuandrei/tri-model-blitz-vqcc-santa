"""Exact branch and bound for a restricted arithmetic universe, with a state cap.
Only uses arithmetic identities in the supplied, replayed local rows.
"""
from portfolio import *
from seeds import other, expected

def trace(p,prog):
    S,T,L,R=p
    v=list(S)+[None]*(R-len(S));outs=[]
    for o,i,j,k in prog:
        a,b=v[i],v[j]
        z=a+b if o=='+' else a-b if o=='-' else a*b if o=='*' else a//b
        v[k]=z;outs.append(z)
    return outs

def bits(m):
    while m:
        u=m&-m;m-=u
        yield u.bit_length()-1

class Search:
    def __init__(self,pid,p,programs):
        self.pid=pid; self.p=p
        self.programs=sorted(programs,key=len)
        self.b=len(self.programs[0]);self.nodes=0;self.unknown=False
        S,T,L,R=p
        self.V=V=list(dict.fromkeys(S+sum((trace(p,v) for v in self.programs),[])))
        self.n=n=len(V); self.k=len(S)
        self.cost=self.b+self.k
        self.pos=pos={z:i for i,z in enumerate(V)}
        self.starts=(1<<len(S))-1
        self.req=self.starts|sum(1<<pos[x] for x in set(T))
        self.rec=rec=[{} for _ in V]
        def add(i,a,b,o):
            if i>=self.k and i!=a and i!=b:rec[i][(1<<a)|(1<<b)]=(a,b,o)
        if 1 in pos:add(pos[1],0,0,'/')
        for i,x in enumerate(V):
            for j in range(i+1):
                y=V[j]
                q=pos.get(x+y)
                if q is not None:
                    add(q,i,j,'+')
                    if i!=j:
                        add(i,q,j,'-');add(j,q,i,'-')
                if x>1 and y>1:
                    q=pos.get(x*y)
                    if q is not None:
                        add(q,i,j,'*')
                        if i!=j:
                            add(i,q,j,'/');add(j,q,i,'/')
        # Exclude every rule whose operand requires the very value it produces.
        # All one-value bans are propagated in parallel using integer bit masks.
        allbits=(1<<n)-1
        def reachable(i):
            return allbits^(1<<i)
        reach=[reachable(i) if i<self.k else 0 for i in range(n)]
        while True:
            changed=False
            for i in range(self.k,n):
                z=reach[i]
                for a,b,o in rec[i].values():
                    z|=reach[a]&reach[b]
                z&=reachable(i)
                if z!=reach[i]:changed=True;reach[i]=z
            if not changed:break
        for i in range(self.k,n):
            rec[i]={m:d for m,d in rec[i].items() if reach[d[0]]&reach[d[1]]&(1<<i)}
            assert rec[i],(pid,i,V[i])
        self.rules=[list(d) for d in rec]
        necessary=[allbits^m for m in reach]
        self.req=self.starts
        for t in T:self.req|=necessary[pos[t]]
        self.closed=[[necessary[a]|necessary[b] for a,b,o in d.values()] for d in rec]
        self.needs=necessary
        self.seen=set()
    def proof(self,M):
        avail=self.starts; todo=M&~avail; out=[]
        while todo:
            start=todo
            for i in bits(todo):
                for req in self.rules[i]:
                    if avail&req==req:
                        avail|=1<<i;todo^=1<<i
                        out.append((i,*self.rec[i][req]));break
            if start==todo:break
        return todo,out
    def visit(self,M,budget):
        while True:
            if M.bit_count()>=self.cost or M in self.seen:return
            if self.nodes>=budget:
                self.unknown=True;return
            self.nodes+=1;self.seen.add(M)
            groups=[];force=0
            for i in bits(M&~self.starts):
                options={req&~M for req in self.closed[i]}
                if 0 in options:continue
                common=next(iter(options))
                for a in options:common&=a
                if common:force|=common
                else:groups.append(options)
            if force:
                M|=force;continue
            if not groups:
                unresolved,order=self.proof(M)
                if not unresolved:
                    self.cost=M.bit_count(); self.solution=order
                    return
                # A cycle remains. A first result in this unresolved set
                # must have a recipe using operands outside the entire set.
                incoming={(self.needs[a]|self.needs[b])&~M for i in bits(unresolved) for q,(a,b,o) in self.rec[i].items() if not q&unresolved}
                if not incoming:return
                groups.append(incoming)
            groups.sort(key=len)
            used=0;lo=0
            for opts in groups:
                m=0
                for a in opts:m|=a
                if not m&used:
                    lo+=min(a.bit_count() for a in opts);used|=m
            if M.bit_count()+lo>=self.cost:return
            for a in sorted(groups[0],key=lambda t:(t.bit_count(),t)):
                self.visit(M|a,budget)
            return
    def save(self):
        if not hasattr(self,'solution'):return
        dest=here/f'union_{self.pid}_{len(self.solution)}.dag'
        V=self.V
        dest.write_text(f'D {self.pid} {len(self.solution)}\n'+''.join(f'{o} {V[a]} {V[b]} {V[x]}\n' for x,a,b,o in self.solution),encoding='ascii')

def main():
    P,B=read();assert sha(other)==expected
    sources=[other,other.parent/'merged_best_v1.csv']
    assert sha(sources[1])=="de4b7ae155c281b130f8af8eb0606c72d2ac917d0f28feac32b4bffe071e2325"
    banks=[{r['id']:json.loads(r['program']) for r in rows(f)} for f in sources]
    rows_out=[]
    for k in B:
        pr=[B[k]]
        for bank in banks:
            if bank[k]!=B[k]:
                replay(P[k],bank[k]);pr.append(bank[k])
        if len(pr)==1:continue
        sets={frozenset(trace(P[k],v)) for v in pr}
        if len(sets)<2:continue
        q=Search(k,P[k],pr);q.visit(q.req,int(sys.argv[1]) if len(sys.argv)>1 else 600);q.save()
        row=dict(id=k,base=len(B[k]),best_input=q.b,universe=q.n,states=q.nodes,complete=int(not q.unknown),raw_best=q.cost-q.k)
        rows_out.append(row)
        print(k,q.b,'->',q.cost-q.k,'states',q.nodes,'complete',not q.unknown,flush=True)
    savecsv(here/'union_report.csv',rows_out)
if __name__=='__main__':main()