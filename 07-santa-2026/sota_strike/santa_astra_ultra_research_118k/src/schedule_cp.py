"""Independent scheduling and value selection with a cumulative constraint.
Half-open intervals model read-before-write. A dead output still occupies
one time unit. All timed-out instances are recorded as unknown.
"""
from universe import *
from paircuts import force
import time,os
sys.path.insert(0,str(ROOT/'scheduling_lib'))
from ortools.sat.python import cp_model as cp
def emit(p,order,K=None):
    k=K or p.k
    last={x:j for j,(_,_,a,b) in enumerate(order) for x in (a,b)}
    regs={x:i for i,x in enumerate(p.starts) if x in last}
    avail=set(range(k))-set(regs.values());prog=[];peak=len(regs);seen=set(p.starts)
    for j,(z,o,a,b) in enumerate(order):
        if z in seen:raise ValueError('duplicate label')
        assert opval(o,a,b,p.limit)==z
        u,v=regs[a],regs[b]
        for x in {a,b}:
            if last[x]==j:avail.add(regs.pop(x))
        peak=max(peak,1+len(regs));seen.add(z)
        if not avail:raise ValueError('oversubscribed')
        r=min(avail)
        if z in last:regs[z]=r;avail.remove(r)
        prog.append([o,u,v,r])
    assert set(p.targets)<=seen
    if k==p.k:assert Graph(p,prog).peak==peak
    return prog,peak

def run(i='scored_0051',mode='base',limit=30,span=32,K=48,saving=1,seed=12,tag='cp'):
 p=load()[i];a=Graph(p,programs()[i]);b=Graph(p,programs(SCRATCH)[i])
 data=variants(i,a,b)
 values=set(a.v) if mode=='base' else (data[mode] if mode in data else (data['A2']|set(map(int,(ROOT/f'results/{i}_{mode}.pool').read_text().split()))))
 u=Universe(p,values)
 rank={v:j+1 for j,v in enumerate(list(dict.fromkeys(a.v))[a.s:])}
 m=cp.CpModel()
 t=time.process_time();budget=len(a.prog)-saving
 assert budget>0
 known=list(range(u.s))+sorted(u.useful)
 use={};when={};last={};intervals=[];assigned=[]
 hints={}
 for z in known:
    v=u.v[z];pr=int(z<u.s or v in rank)
    locked=(mode=='base' or z in u.roots or z in u.mandatory or z<u.s)
    use[z]=m.new_constant(1) if locked else m.new_bool_var('x'+str(z))
    if not locked:m.add_hint(use[z],pr)
    if z<u.s:
        when[z]=m.new_constant(0)
    else:
        lb=1;ub=budget
        if span>0 and v in rank:
            lb=max(1,rank[v]-span);ub=min(budget,rank[v]+span)
        when[z]=m.new_int_var(lb,ub,'t'+str(z))
        if v in rank:m.add_hint(when[z],min(ub,rank[v]))
        if not locked:m.add(when[z]==lb).only_enforce_if(use[z].Not())
        if K:assigned.append(m.new_optional_fixed_size_interval_var(when[z],1,use[z],'write'+str(z)))
    if K:
        last[z]=m.new_int_var(1,budget+1,'last'+str(z))
        duration=m.new_int_var(1,budget+1,'life'+str(z))
        intervals.append(m.new_optional_interval_var(when[z],duration,last[z],use[z],'occ'+str(z)))
        if not locked:
            m.add(last[z]==1).only_enforce_if(use[z].Not())
            m.add(duration==1).only_enforce_if(use[z].Not())
 chosen=[];reader=defaultdict(list);arcs=defaultdict(list);byhead=defaultdict(list)
 for z in sorted(u.useful):
    v=u.v[z];old=None
    if v in rank:
        j=a.first[v];x,y=a.parents[j];old=(u.ix[a.v[x]],u.ix[a.v[y]],a.op[j])
    def same(a,b,o):return (a,b,o)==old or (o in ('+','*') and (b,a,o)==old) or (v==1 and o=='/' and mode=='base')
    ops=[(x,y,o) for x,y,o in u.ops[z] if mode!='base' or same(x,y,o)]
    if not ops:raise ValueError(('no operator',i,z,u.v[z],old,u.ops[z]))
    for x,y,o in ops:
        if len(ops)==1:q=use[z]
        else:
            q=m.new_bool_var('edge'+str(len(chosen)))
            m.add_hint(q,int(same(x,y,o)))
        chosen.append((z,q,x,y,o));byhead[z].append((q,x,y,o))
        for w in set((x,y)):
            m.add_implication(q,use[w]);reader[w].append(q);arcs[z,w].append(q)
            m.add(when[z]>when[w]).only_enforce_if(q)
            if K:m.add(last[w]>=when[z]).only_enforce_if(q)
    if len(ops)>1:m.add(sum(q for q,*_ in byhead[z])==use[z])
 for v in u.useful:
    if v not in u.roots:m.add_bool_or(reader[v]).only_enforce_if(use[v])
 for (v,w),gs in arcs.items():
    if v>w and (w,v) in arcs:m.add_at_most_one(gs+arcs[w,v])
 m.add(sum(use[z] for z in u.useful)<=budget)
 if K:
    m.add_no_overlap(assigned);m.add_cumulative(intervals,[1]*len(intervals),K)
 if not K and u.n<=450:
    for d in sorted(u.options):
        rr=force(u,d)
        if rr is None:m.add(use[d]==1);continue
        must,alive,ok,_=rr
        for z in sorted(must&u.options):m.add_bool_or([use[d],use[z]])
        for z in sorted(u.options-alive-{d}):m.add_implication(use[z],use[d])
        for z in sorted(alive):
            if len(ok[z])==len(byhead[z]):continue
            bad=[q for q,x,y,o in byhead[z] if (x,y,o) not in ok[z]]
            if bad:m.add(sum(bad)<=use[d])
 solver=cp.CpSolver()
 cfg=solver.parameters
 cfg.num_workers=1
 cfg.max_time_in_seconds=limit;cfg.max_memory_in_mb=175;cfg.random_seed=seed
 cfg.log_search_progress=False;cfg.use_lns=False;cfg.symmetry_level=0
 cfg.cp_model_probing_level=1
 if K:
    cfg.linearization_level=0
    cfg.use_timetable_edge_finding_in_cumulative=False
    cfg.use_overload_checker_in_cumulative=True
 else:
    cfg.linearization_level=2
 err=m.validate()
 if err:raise ValueError(err)
 status=solver.solve(m)
 if status==cp.MODEL_INVALID:raise RuntimeError(solver.response_stats()+' '+solver.solution_info())
 rec=dict(id=i,mode=mode,budget=budget,span=span,K=K,seed=seed,wall_budget=limit,status=solver.status_name(status),conflicts=solver.num_conflicts,branches=solver.num_branches,solver_wall=solver.wall_time,cpu=time.process_time()-t)
 if status in (cp.OPTIMAL,cp.FEASIBLE):
    order=[(u.v[z],o,u.v[x],u.v[y]) for z,q,x,y,o in sorted(chosen,key=lambda r:solver.value(when[r[0]])) if solver.boolean_value(q)]
    rec['relaxed_length']=len(order)
    save('results/'+tag+'_recipe.json',order)
    try:
        prog,peak=emit(p,order)
        save('results/'+tag+'_legal.json',prog);rec['peak']=peak;rec['legal']=True
    except ValueError:
        if K==48:raise
        rec['legal']=False
 print(rec,flush=True);save('results/'+tag+'.json',rec)
if __name__=='__main__':
    i,mode,limit,span,k,sav,seed,tag=sys.argv[1:]
    run('scored_'+i,mode,float(limit),int(span),int(k),int(sav),int(seed),tag)
