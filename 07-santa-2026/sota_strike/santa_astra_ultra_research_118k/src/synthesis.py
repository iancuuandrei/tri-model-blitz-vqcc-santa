"""Whole-puzzle exact value-subset synthesis in a specified finite universe.
Each solver answer is separated against the least, not greatest, arithmetic
fixed point. Every violated cut is necessary for every productive acyclic DAG.
Only the resulting finite-space optimum can be certified by the SAT solver.
"""
from universe import *
import time, itertools
sys.path.insert(0,str(ROOT/'vendor'))
from pysat.examples.rc2 import RC2
from pysat.formula import WCNF
from pysat.card import CardEnc,EncType
from pysat.solvers import Solver
def encode(u):
    f=WCNF(); nextvar=u.n
    ways=defaultdict(list);children=defaultdict(list);groups=defaultdict(list);rule={}
    forced=set(u.mandatory)|set(u.roots)
    for i in range(u.s): f.append([i+1])
    for z in sorted(u.useful):
        for a,b,o in u.ops[z]:
            nextvar+=1;q=nextvar
            rule[q]=(z,a,b,o);ways[z].append(q)
            children[a].append(q)
            if a!=b:children[b].append(q)
            groups[tuple(sorted([z,a,b]))].append(q)
            for x in {z,a,b}:f.append([-q,x+1])
        f.append([-(z+1)]+ways[z])
        for a,b in itertools.combinations(ways[z],2):f.append([-a,-b])
        if z in forced:f.append([z+1])
        # Every necessarily preceding helper must be paid for too.
        for h in sorted(u.options):
            if h!=z and not (u.reach[z]>>h)&1:f.append([-(z+1),h+1])
    for z in sorted(u.useful-set(u.roots)):f.append([-(z+1)]+children[z])
    for alt in groups.values():
        for a,b in itertools.combinations(alt,2):f.append([-a,-b])
    return f,rule

def components(U,children):
    # Tarjan SCC on production dependencies reachable only through unknowns.
    idx={};low={};stack=[];on=set();comp=[]
    def visit(a):
        if a in idx:return
        idx[a]=len(idx);low[a]=idx[a];stack.append(a);on.add(a)
        for b in children[a]:
            if b not in U:continue
            if b not in idx:
                visit(b);low[a]=min(low[a],low[b])
            elif b in on:low[a]=min(low[a],idx[b])
        if idx[a]==low[a]:
            c=set()
            while True:
                w=stack.pop();on.remove(w);c.add(w)
                if w==a:break
            comp.append(c)
    for a in sorted(U):visit(a)
    for a in comp:
        if len(a)>1:yield a

def decode(u,rule,model):
    positive={x for x in model if x>0}
    chosen={i for i in u.useful if i+1 in positive}
    known=set(range(u.s));order=[];todo=set(chosen)
    supply={z:(a,b,o) for q,(z,a,b,o) in rule.items() if q in positive}
    assert chosen==supply.keys()
    while todo:
        prev=len(todo)
        for z in sorted(todo):
            a,b,o=supply[z]
            if a in known and b in known:known.add(z);order.append(z);todo.remove(z)
        if prev==len(todo):break
    if not todo:
        return [(u.v[z],o,u.v[a],u.v[b]) for z in order for a,b,o in [supply[z]]], []
    # Every active source SCC needs a selected production entering it. Separate
    # every cyclic SCC, including cycles that are not sources in this model.
    cuts=[]
    for group in components(todo,{i:supply[i][:2] for i in todo}):
        alternatives=[q for q,(z,a,b,o) in rule.items() if z in group and a not in group and b not in group]
        if group.intersection(u.roots):cuts.append(alternatives)
        else:
            for z in sorted(group):cuts.append([-(z+1)]+alternatives)
    assert cuts
    return None,cuts

def optimize(u,upper,mode='rc2',budget=400000,secs=30):
    forced=len(u.mandatory)+len(u.roots)
    t0=time.process_time()
    f,rule=encode(u)
    decisions=sorted(u.options)
    best=None;ncuts=nmodels=nconf=0
    stats=dict(variables=f.nv,clauses=len(f.hard),forced=forced,options=len(decisions),upper=upper)
    if mode=='rc2':
        for z in decisions:f.append([-(z+1)],weight=1)
        with RC2(f,solver='cadical195',adapt=True,exhaust=True,trim=1) as opt:
            while time.process_time()-t0<secs:
                model=opt.compute()
                assert model is not None
                nmodels+=1
                best,cuts=decode(u,rule,model);ncuts+=len(cuts)
                for c in cuts:opt.add_clause(c)
                if best is not None:
                    assert len(best)==forced+opt.cost
                    break
            cert=best is not None;lb=forced+opt.cost
    else:
        lb=forced;cert=False
        with Solver(name='cadical195',bootstrap_with=f.hard) as opt:
            b=upper-1
            while time.process_time()-t0<secs:
                if b<forced:lb=b+1;cert=True;break
                enc=CardEnc.atmost([z+1 for z in decisions],bound=b-forced,top_id=opt.nof_vars(),encoding=EncType.cardnetwrk)
                opt.append_formula(enc.clauses)
                while time.process_time()-t0<secs:
                    opt.conf_budget(max(50,min(40000,budget-nconf)))
                    ok=opt.solve_limited()
                    nconf=opt.accum_stats()['conflicts']
                    if ok is None:
                        if nconf<budget:continue
                        break
                    if not ok:cert=True;lb=b+1;break
                    nmodels+=1
                    order,cuts=decode(u,rule,opt.get_model())
                    ncuts+=len(cuts)
                    if order is not None:best=order;b=len(order)-1;break
                    for c in cuts:opt.add_clause(c)
                if cert or nconf>=budget:break
    return best,dict(**stats,lb=lb,certified=cert,best_relaxed=len(best) if best is not None else upper,models=nmodels,ncuts=ncuts,conflicts=nconf,cpu_s=time.process_time()-t0)
def export_witness(u,order,filename):
    v=u.p.starts.copy();ix={x:i for i,x in enumerate(v)}
    with (ROOT/filename).open('w',encoding='ascii',newline='\n') as f:
        print(u.s,len(u.p.targets),len(order),u.p.k,u.p.limit,file=f)
        print(*u.p.starts,file=f);print(*u.p.targets,file=f)
        for z,o,a,b in order:
            assert z not in ix and opval(o,a,b,u.p.limit)==z
            print(o,ix[a],ix[b],z,file=f)
            ix[z]=len(v);v.append(z)
        assert set(u.p.targets)<=set(v)
def run():
    P=load();A=programs();B=programs(SCRATCH)
    mode=sys.argv[1] if len(sys.argv)>1 else 'A2'
    method=sys.argv[2] if len(sys.argv)>2 else 'rc2'
    count=int(sys.argv[3]) if len(sys.argv)>3 else 12
    label=mode+'_'+method
    log=[]
    for i in IDS[:count]:
        p=P[i];g=Graph(p,A[i]);h=Graph(p,B[i])
        val=variants(i,g,h)[mode]
        u=Universe(p,val)
        raw=len(set(g.v))-u.s
        print('solving',i,mode,u.n,flush=True)
        best,r=optimize(u,raw,method)
        if best:
            export_witness(u,best,'results/'+i+'_'+label+'.txt')
            r['novel']=len(set(row[0] for row in best)-set(g.v))
        r['id']=i;r['universe']=u.n;r['reference']=len(g.prog)
        log.append(r);save('results/'+label+'.json',log)
        print(i,r,flush=True)
if __name__=='__main__':run()
