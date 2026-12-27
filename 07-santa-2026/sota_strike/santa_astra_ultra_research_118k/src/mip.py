from synthesis import Universe,encode,decode,export_witness
from paircuts import *
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
import warnings,sys
def solve(i,arm,secs=40,cond=True,verbose=False):
 p=load()[i];a=Graph(p,programs()[i]);b=Graph(p,programs(SCRATCH)[i])
 val=variants(i,a,b)[arm]
 u=Universe(p,val)
 t=time.process_time()
 f,rules=encode(u)
 source=sorted(u.options)
 zlist=sorted(u.useful)
 idx={z:[] for z in zlist}
 consumers={z:[] for z in zlist}
 groups=defaultdict(list)
 for q,(z,x,y,o) in rules.items():
    idx[z].append(q)
    if x>=u.s:consumers[x].append(q)
    if y>=u.s and x!=y:consumers[y].append(q)
    groups[tuple(sorted([z,x,y]))].append(q)
 n=f.nv
 r,c,w,L,H=[],[],[],[],[]
 def add(cols,low,high):
    for j,d in cols:r.append(len(L));c.append(j-1);w.append(d)
    L.append(low);H.append(high)
 cost=np.zeros(n)
 integrality=np.ones(n,dtype='uint8')
 lb=np.zeros(n);ub=np.ones(n)
 for z in range(u.s):lb[z]=1
 for z in zlist:
    cost[z]=1
    if z not in u.options:lb[z]=1
    add([(z+1,-1)]+[(q,1) for q in idx[z]],0,0)
    if z not in u.roots:add([(z+1,-1)]+[(q,1) for q in consumers[z]],0,np.inf)
    for h in source:
        if h!=z and not (u.reach[z]>>h)&1:add([(z+1,-1),(h+1,1)],0,np.inf)
    for x in set(v for q in idx[z] for v in rules[q][1:3] if v>=u.s):
        # If any of these mutually exclusive recipes for z is picked, x is paid.
        add([(x+1,-1)]+[(q,1) for q in idx[z] if x in rules[q][1:3]],-np.inf,0)
 for triple,qs in groups.items():
    if len(qs)>1:
        for j in set(triple):
            if j>=u.s:add([(q,1) for q in qs]+[(j+1,-1)],-np.inf,0)
 unc=0;scan=0
 if cond:
    ret,pairs,no,scan=implications(u,a.v)
    for x,m in ret.items():
        if m is None:lb[x]=1;continue
        must,avoid,allowed=m
        for y in must:add([(x+1,1),(y+1,1)],1,np.inf)
        for y in avoid:add([(x+1,1),(y+1,-1)],0,np.inf)
        for z in allowed:
            if len(allowed[z])<len(idx[z]):
                ids=[q for q in idx[z] if tuple(rules[q][1:]) not in allowed[z]]
                if ids:add([(x+1,-1)]+[(q,1) for q in ids],-np.inf,0);unc+=1
    del ret
 upper=len(set(a.v))-u.s
 best=upper; sol=None
 bound=len(u.roots)+len(u.mandatory)
 cuts=rounds=nodes=0
 time0=time.process_time()
 opts=dict(threads=1,parallel=False,mip_rel_gap=0.0,disp=verbose)
 while time.process_time()-time0<secs:
    rounds+=1
    opts['time_limit']=max(0.1,secs-(time.process_time()-time0))
    mat=coo_matrix((w,(r,c)),shape=(len(L),n)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        rr=milp(cost,integrality=integrality,bounds=Bounds(lb,ub),constraints=LinearConstraint(mat,np.array(L),np.array(H)),options=opts)
    nodes+=int(getattr(rr,'mip_node_count',0) or 0)
    if rr.x is None:
        if rr.status==2:raise RuntimeError('infeasible although A is known')
        break
    bound=max(bound,math.ceil(rr.mip_dual_bound-1e-5))
    if verbose:print('case',i,rounds,rr.fun,rr.mip_dual_bound,rr.status,cuts,nodes,flush=True)
    if bound>=best:break
    if rr.fun>=best-1.e-6:break
    order,sub=decode(u,rules,[j+1 for j,tv in enumerate(rr.x) if tv>0.5])
    if order is not None:
        best=len(order);sol=order;break
    cuts+=len(sub)
    for cl in sub:
        add([(abs(j),1 if j>0 else -1) for j in cl],1-sum(j<0 for j in cl),np.inf)
 if sol is not None:export_witness(u,sol,'results/'+i+'_'+arm+'_mip.txt')
 return dict(id=i,mode=arm,width=u.n,extra_constraints=unc,pair_cpu_s=scan,nodes=nodes,rounds=rounds,acyclic_cuts=cuts,A=len(a.prog),distinct_A=upper,bound=bound,relaxed_best=best,bound_matches=bound==best,cpu_s=time.process_time()-t)
if __name__=='__main__':
    arm=sys.argv[1]
    sel=IDS if sys.argv[2]=='all' else [sys.argv[2]]
    log=[]
    for i in sel:
       row=solve(i,arm,int(sys.argv[3]),len(sys.argv)<5 or sys.argv[4]!='base',len(sys.argv)>5)
       print(row,flush=True)
       log.append(row);save('results/mip_'+arm+'_'+sys.argv[2]+('_raw' if len(sys.argv)>4 and sys.argv[4]=='base' else '')+'.json',log)

