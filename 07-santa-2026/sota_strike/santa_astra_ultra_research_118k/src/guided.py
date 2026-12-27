from synthesis import *
import math,collections
class Limit(Exception):pass
class LimitedRC(RC2):
    stop=math.inf
    def _call_oracle(self,assumptions=(),expect_interrupt=False):
        while time.process_time()<self.stop:
            self.oracle.conf_budget(3000)
            a=self.oracle.solve_limited(assumptions=assumptions)
            if a is not None:return a
        raise Limit()

def formula(u):
    # Sparse at-most-one on large recipe groups. The acyclic interpretation is
    # checked by a separate bottom-up replay. The hard clauses hold in every
    # reduced solution (distinct results and no unused leaves).
    f=WCNF();top=u.n
    ways=defaultdict(list);children=defaultdict(list);arc=defaultdict(list);rules={}
    fixed=set(u.mandatory)|set(u.roots)
    for i in range(u.s):f.append([i+1])
    for z in sorted(u.useful):
        for a,b,o in u.ops[z]:
            top+=1;q=top
            rules[q]=(z,a,b,o);ways[z].append(q)
            for x in {a,b}:
                children[x].append(q);arc[z,x].append(q)
            for x in {z,a,b}:f.append([-q,x+1])
        f.append([-(z+1)]+ways[z])
        if z in fixed:f.append([z+1])
        for h in sorted(u.options):
            if h!=z and not (u.reach[z]>>h)&1:f.append([-(z+1),h+1])
    for z in sorted(u.useful-set(u.roots)):f.append([-(z+1)]+children[z])
    def atmost(v):
        nonlocal top
        if len(v)<7:
            for a,b in itertools.combinations(v,2):f.append([-a,-b])
        else:
            c=CardEnc.atmost(v,bound=1,top_id=top,encoding=EncType.seqcounter)
            for cl in c.clauses:f.append(cl)
            top=c.nv
    for z in sorted(ways):atmost(ways[z])
    # Rule orientations along any pair cannot disagree. Use one Boolean for
    # a shared edge when there are many alternative recipes with that pair.
    for (z,d),lst in arc.items():
        if z<=d or (d,z) not in arc:continue
        rlst=arc[d,z]
        if len(lst)*len(rlst)<len(lst)+len(rlst):
            for a in lst:
                for b in rlst:f.append([-a,-b])
        else:
            top+=1
            for a in lst:f.append([-a,top])
            for b in rlst:f.append([-b,-top])
    return f,rules
def rank_clauses(f,u,rules,hi):
    # Unary threshold encoding of the longest path rank. A selector at
    # vertex z must be one step after each premise. No ranks for inputs.
    top=f.nv
    def gt(i,k):return top+1+(i-u.s)*hi+k
    for z in sorted(u.useful):
        for k in range(1,hi):f.append([-gt(z,k),gt(z,k-1)])
    for q,(z,a,b,o) in rules.items():
        for v in set([a,b]):
            if v<u.s:continue
            f.append([-q,gt(z,0)])
            for j in range(hi-1):f.append([-q,-gt(v,j),gt(z,j+1)])
            f.append([-q,-gt(v,hi-1)])
def solve_limited(u,admissible,timeout=10,forced_out=(),forced_in=(),hard_rank=0,cheap=0,prune=0,alph=None):
    start=time.process_time(); f,rule=formula(u);nloops=cuts=0;best=None
    for z in forced_out:f.append([-(z+1)])
    for z in forced_in:f.append([z+1])
    if hard_rank:rank_clauses(f,u,rule,hard_rank)
    opts=sorted(u.options)
    if alph is None:alph={}
    for z in opts:f.append([-(z+1)],weight=1+int(alph.get(z,0)))
    forced=len(u.mandatory)+len(u.roots)
    status='unresolved';bound=forced;conf=0
    with LimitedRC(f,solver='cadical195',adapt=True,exhaust=True,trim=1) as opt:
        opt.stop=time.process_time()+timeout
        try:
            while time.process_time()<opt.stop:
                model=opt.compute()
                if model is None:status='infeasible';break
                nloops+=1
                if not alph:bound=forced+opt.cost
                if prune and bound>=admissible:
                    status='excluded';break
                best,extra=decode(u,rule,model);cuts+=len(extra)
                if best is not None:
                    if not alph:assert len(best)==bound
                    status='optimum';break
                for c in extra:opt.add_clause(c)
        except Limit:pass
        conf=opt.oracle.accum_stats()['conflicts']
    return best,dict(size=u.n,status=status,forced=forced,options=len(opts),lower=bound,relaxed=len(best) if best is not None else None,states=nloops,conflicts=conf,cuts=cuts,cpu_s=time.process_time()-start)
def run():
    P=load();A=programs();B=programs(SCRATCH)
    mode=sys.argv[1];t=float(sys.argv[2]);seed=int(sys.argv[3]) if len(sys.argv)>3 else 0
    ids=IDS if len(sys.argv)<5 else ['scored_'+q for q in sys.argv[4:]]
    runname='guided_'+mode+'_'+str(seed);out=[]
    for i in ids:
        g=Graph(P[i],A[i]);h=Graph(P[i],B[i])
        pools=variants(i,g,h)
        val=pools[mode] if mode in pools else pools['A2']|set(map(int,(ROOT/f'results/{i}_{mode}.pool').read_text().split()))
        u=Universe(P[i],val)
        opt,r=solve_limited(u,len(A[i]),timeout=t,prune=1)
        if opt:export_witness(u,opt,'results/'+i+'_'+runname+'.txt')
        r['id']=i;r['ref']=len(A[i]);print(r,flush=True)
        out.append(r);save('results/'+runname+'.json',out)
if __name__=='__main__':run()
