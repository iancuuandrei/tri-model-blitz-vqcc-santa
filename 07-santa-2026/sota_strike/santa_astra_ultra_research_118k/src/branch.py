"""Exact integer objective branch and cut for finite arithmetic universes.
The LP search supplies prices. A branch is closed using exact integer
evaluation on its box. A fractional choice of producing equations is enough
when its selected values already have a constructive topological closure.
"""
from strong import *
import highspy as hi
from time import process_time as now
from synthesis import export_witness
from collections import defaultdict
def topo(u,chosen,order_hint=None):
    seen=set(range(u.s));order=[];R=sorted(chosen)
    if order_hint is not None:R.sort(key=lambda i:order_hint.get(u.v[i],u.n))
    while R:
        k=len(R);leave=[]
        for z in R:
            for a,b,o in u.ops[z]:
                if a in seen and b in seen:
                    seen.add(z);order.append((u.v[z],o,u.v[a],u.v[b]));break
            else:leave.append(z)
        R=leave
        if len(R)==k:return order,set(R)
    return order,set()
def pricing(m,coefs,must,mustnt,ray=False):
    rem=[i*SCALE*(not ray) for i in m.cost];n=0
    for j,w in coefs:
        assert type(w)==int and w>=0
        ids,rhs=m.cl[j];n+=w*rhs
        for v in ids:rem[abs(v)-1]+=w if v<0 else -w
    return n+sum(min(z,0) for z in rem)+sum(max(0,rem[z]) for z in must)-sum(min(0,rem[z]) for z in mustnt)
def disjunctive(i,mode,budget=60,condmode=2,nrounds=15,output='branch',details=False):
    start=now();P=load();A=programs();B=programs(SCRATCH)
    a=Graph(P[i],A[i]);b=Graph(P[i],B[i])
    pools=variants(i,a,b)
    universe=pools.get(mode)
    if universe is None:universe=pools['A2']|set(map(int,(ROOT/f'results/{i}_{mode}.pool').read_text().split()))
    u=Universe(P[i],universe);m=Tight(u)
    best=len(set(a.v))-a.s;original=best
    alt=None;cuts=[];nvisit=0;nrays=0;blockers=0;leaves=0
    cond=sorted({u.ix[v] for v in set(a.v)}&u.options) if condmode==1 else (sorted(u.options) if condmode==2 else [])
    m.conditional(cond)
    for it in range(nrounds):
        v,q,x=m.solve_bound();lower=(v+SCALE-1)//SCALE
        if it+1==nrounds or lower>=best:break
        new=m.separate(x)
        if not new:break
        cuts+=new
    m.s.setOptionValue('time_limit',1e7)
    lastbound=lower
    root_cpu=now()-start
    print(i,'size',u.n,'base',best,'root',lower,'time',root_cpu,flush=True)
    wt=Counter()
    for c,rhs in m.cl:
        for j in c:
            if abs(j)<=u.n:wt[abs(j)-1]+=1
    def add_obstruction(B):
        nonlocal blockers
        # Every active assignment must include a value from a blocking set.
        assert not set(u.roots)<=u.close(B)
        B=set(B)
        for z in sorted(B,key=lambda j:(-wt[j],j)):
            B.remove(z)
            if set(u.roots)<=u.close(B):B.add(z)
        m.row(sorted(B),[],1);blockers+=1
        if details:events.append(['obstruction',sorted(B)])
    events=[]
    def visit(must,mustnt,lb,depth):
        nonlocal best,alt,nvisit,nrays,leaves
        if lb>=best:return lb,True
        if now()-start>=budget:return lb,False
        nvisit+=1
        if nvisit%500==0:print('nodes',nvisit,'d',depth,'lb',lb,'best',best,'time',round(now()-start,1),flush=True)
        if nvisit==1:
            val=v;mix=x;qs=q
        else:
            while True:
                if now()-start>=budget:return lb,False
                try:
                    _,qs,mix=m.solve_bound()
                    val=pricing(m,qs,must,mustnt)
                    break
                except RuntimeError as err:
                    if m.s.getModelStatus()!=hi.HighsModelStatus.kInfeasible:raise err
                    # A strictly positive integer lower bound on 0 is an
                    # infeasibility certificate for this restricted box.
                    status,exists,ray=m.s.getDualRay()
                    if not exists:return lb,False
                    qs=[(j,max(0,int(round(f*SCALE)))) for j,f in enumerate(ray) if f>0]
                    if pricing(m,qs,must,mustnt,True)<=0:return lb,False
                    nrays+=1;leaves+=1
                    if details:events.append(['ray',qs])
                    return 10000,True
        while True:
            lb=max(lb,(val+SCALE-1)//SCALE)
            if lb>=best:
                leaves+=1
                if details:events.append(['cut',qs])
                return lb,True
            fractional=[z for z in sorted(u.options) if z not in must and z not in mustnt and 1e-6<mix[z]<1-1e-6]
            if fractional:break
            present={z for z in u.useful if mix[z]>.5}
            order,miss=topo(u,present,a.first)
            if not miss:
                if len(order)<best:
                    best=len(order);alt=order
                    export_witness(u,order,'results/'+i+'_'+output+'.txt')
                if lb>=best:
                    leaves+=1
                    if details:events.append(['cut',qs])
                    return lb,True
                return lb,False
            add_obstruction(u.options-present)
            # Updates to an integral value assignment can make its box
            # impossible. Re-enter so that the ray logic is applied.
            return visit(must,mustnt,lb,depth)
        k=max(fractional,key=lambda z:(min(mix[z],1-mix[z])**.42*(wt[z]+3)**.5,-z))
        first=int(mix[k]>.5)
        if details:events.append(['split',k,first])
        lbv=[];closed=[]
        for ch in [first,1-first]:
            if lb>=best:return lb,True
            m.s.changeColBounds(k,ch,ch)
            L,ok=visit(must|{k} if ch else must,mustnt if ch else mustnt|{k},lb,depth+1)
            lbv.append(L);closed.append(ok)
            m.s.changeColBounds(k,0,1)
        return min(lbv),all(closed)
    L,ok=visit(set(),set(),lower,0)
    if details:save('evidence/'+i+'_'+output+'_branch_proof.json',dict(mode=mode,universe=u.v,cond=cond,cuts=cuts,events=events,value=best))
    info=dict(id=i,mode=mode,ref=len(a.prog),distinct_A=original,universe=u.n,root=lastbound,lb=min(best,L),best=best,certified=L>=best,
       nodes=nvisit,leaves=leaves,rays=nrays,cuts=len(cuts),blockers=blockers,preprocessing_s=root_cpu,cpu_s=now()-start)
    save('results/'+i+'_'+output+'.json',info)
    print(info,flush=True);return info
if __name__=='__main__':
    args=sys.argv[1:]
    disjunctive(args[0],args[1],int(args[2]),int(args[3]),int(args[4]),args[5],len(args)>6)
