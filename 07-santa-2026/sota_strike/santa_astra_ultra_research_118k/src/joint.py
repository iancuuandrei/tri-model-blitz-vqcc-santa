"""Backward shared-multiplier proposals and joint disjoint target covers.
Uses stock FLINT LLL on dimension 2/3 only. All signed residuals must later
be synthesized. No trial below claims a free operand or a division shortcut.
"""
from core import *
import itertools,time
from functools import lru_cache
sys.path.insert(0,str(ROOT/'integer_lib'))
sys.path.insert(0,str(ROOT/'vendor'))
import flint
flint.ctx.threads=1
import numpy as np
import highspy as hi
def lattice(t):
    # First component balances denominator and discrepancy. A row of the
    # unimodular transform supplies every simultaneous multiplier.
    a=t[0];k=len(t)
    h=int(round(math.log2(a)*(k-1)/(2*k-1)))
    M=[[0]*k for _ in t]
    for j in range(1,k):M[j][j]=-a;M[0][j]=t[j]
    seen=set()
    for delta in [0,-5,6]:
        M[0][0]=1<<max(h+delta,0)
        z=flint.fmpz_mat(M)
        _,trans=z.lll(transform=True)
        for r in trans.tolist():
            b=tuple(map(int,r))
            if b[0]<0:b=tuple(-e for e in b)
            if min(b)<=0 or b in seen:continue
            seen.add(b);yield b

def multipliers(t):
    yield from lattice(t)
    # A fallback for heterogeneous mixed targets.
    q=max(2,int(round(min(t)**.5)))
    yield tuple(max(1,(x+q//2)//q) for x in t)
def candidates(t,M,failover=True):
    k=len(t)
    for u in multipliers(t):
        high=M//max(u)
        if high<2:continue
        # The minimax integer lies at the clamped floor or ceil of an
        # intersection of one increasing and one decreasing affine piece.
        pts=set()
        for j in range(k):
            for l in range(j,k):
                d=(t[j]+t[l])//(u[j]+u[l])
                pts.add(max(2,min(high,d)))
                pts.add(max(2,min(high,d+1)))
        for v in pts:
            signed=tuple(x-z*v for x,z in zip(t,u))
            yield u,v,signed
def proxy(p):
    C=set(p.starts);C.add(1)
    for j in range(1,18):
        if 2**j<=p.limit:C.add(2**j)
    reach=set()
    for a in C:
        for b in C:
            reach.update((a+b,a*b,abs(a-b)))
            if a%b==0:reach.add(a//b)
    def rate(x):
        if x in C:return 0
        if x in reach:return 100
        return max(200,round(100*(math.log2(x)/6.7+.26)))
    return rate

def column(t,M,rate):
    best=math.inf;arg=None;raw=0
    for u,v,r in candidates(t,M):
        raw+=1;vals={v,*u,*map(abs,r)}-{0};lhs={a*v for a in u}
        score=sum(rate(x) for x in vals)+100*len(lhs-vals)+100*len(set(t)-lhs-vals)
        tie=sum(x.bit_length() for x in vals)
        if (score,tie)<(best,arg[-1] if arg is not None else 0):
            best=score;arg=(u,v,r,tuple(sorted(vals)),tie)
    if arg is None:return None,raw
    u,v,r,vals,_=arg
    assert all(0<a*v<=M and a*v+b==x for a,b,x in zip(u,r,t))
    return dict(u=u,v=v,r=r,inputs=vals,cost=best,peak_res=max(map(abs,r))),raw
def pack(m,choices,weights,legal=None):
    cols=[j for j in range(len(choices)) if legal is None or legal(choices[j])]
    p=hi.Highs()
    p.setOptionValue('output_flag',False);p.setOptionValue('threads',1);p.setOptionValue('parallel','off')
    p.setOptionValue('random_seed',71219);p.setOptionValue('mip_max_nodes',200)
    p.setOptionValue('mip_rel_gap',0.0);p.setOptionValue('time_limit',20.0)
    p.addRows(m,np.ones(m),np.ones(m),0,[0]*m,[],[])
    ri=[];ptr=[]
    for j in cols:ptr.append(len(ri));ri.extend(choices[j]['group'])
    n=len(cols)
    p.addCols(n,[weights[j] for j in cols],np.zeros(n),np.ones(n),len(ri),ptr,ri,np.ones(len(ri)))
    p.changeColsIntegrality(n,np.arange(n,dtype=np.int32),np.ones(n,dtype=np.uint8))
    # Supply a group-disjoint start for reproducibility.
    want=set(range(m));sel=[]
    for j in sorted(range(n),key=lambda j:(min(choices[cols[j]]['group']),len(choices[cols[j]]['group'])!=2,j)):
        S=set(choices[cols[j]]['group'])
        if S<=want and len(want-S)!=1:sel.append(j);want-=S
    if not want:p.setSolution(n,np.arange(n,dtype=np.int32),[int(j in sel) for j in range(n)])
    p.run();sol=p.getSolution()
    if not sol.value_valid:raise RuntimeError('no cover')
    selected=[cols[j] for j,x in enumerate(sol.col_value) if x>.5]
    assert sorted(k for j in selected for k in choices[j]['group'])==list(range(m))
    return selected,dict(status=p.modelStatusToString(p.getModelStatus()),objective=p.getObjectiveValue(),bound=p.getInfo().mip_dual_bound,nodes=p.getInfo().mip_node_count)
def solve(p):
    t0=time.process_time();T=sorted(p.targets,reverse=True);m=len(T)
    J=[];tested=Counter();rate=proxy(p)
    for k in (2,3):
        for G in itertools.combinations(range(m),k):
            t=tuple(T[j] for j in G);q,n=column(t,p.limit,rate);tested[k]+=n
            if q is None:continue
            J.append(dict(group=G,**q))
    ids={c['group']:j for j,c in enumerate(J)}
    strategies={};metrics={}
    # Neighbouring groups, then allocation using all possible groups.
    adjacent=[];first=0
    while first<m:
        size=3 if m-first==3 else 2
        g=tuple(range(first,first+size));adjacent.append(ids[g]);first+=size
    strategies['adjacent']=adjacent
    weight=[c['cost'] for c in J]
    # Penalize triples heavily in the pairs arm, leaving one for odd sizes.
    strategies['pairs'],metrics['pairs']=pack(m,J,[x+100000*(len(c['group'])==3) for c,x in zip(J,weight)])
    strategies['mixed'],metrics['mixed']=pack(m,J,weight)
    # Count disjoint support for each operand. Its cost is shared only if
    # the proposed group can coexist with another one selecting it.
    eligible=defaultdict(list)
    for c in J:
        mask=sum(1<<j for j in c['group'])
        for a in c['inputs']:
            if rate(a)>0:eligible[a].append(mask)
    voted=[]
    for c in J:
        mask=sum(1<<j for j in c['group'])
        gain=0
        for a in c['inputs']:
            x=sum((mask&q)==0 for q in eligible.get(a,[]))
            if x:gain+=min(0.35,0.07*math.log2(x+1))*rate(a)
        voted.append(round(c['cost']-gain))
    strategies['joint'],metrics['joint']=pack(m,J,voted)
    comps={};summ={}
    for mode,sel in strategies.items():
        cc=[J[q] for q in sel];comps[mode]=cc
        aux=set();results=set();rems=[]
        for c in cc:
            aux.update(c['inputs'])
            results.update(a*c['v'] for a in c['u']);rems.extend(abs(r).bit_length() for r in c['r'])
        summ[mode]=dict(pair=sum(len(c['group'])==2 for c in cc),triple=sum(len(c['group'])==3 for c in cc),
             auxiliaries=len(aux),distinct_column_floor=len((aux|results|set(T))-set(p.starts)),
             average_res_bits=sum(rems)/m,largest_res_bits=max(rems),pricing=metrics.get(mode))
    info=dict(id=p.id,atoms=m,gen=len(J),trial_dict=dict(tested),cpu_s=time.process_time()-t0,summary=summ)
    save('results/'+p.id+'_columns.json',dict(**info,targets=T,programs=comps))
    with (ROOT/'data'/(p.id+'_groups.txt')).open('w',encoding='ascii',newline='\n') as f:
        print(len(comps),file=f)
        for k,cc in comps.items():
            print(k,len(cc),file=f)
            for c in cc:
                print(len(c['u']),c['v'],*list(itertools.chain.from_iterable((a,b,T[j]) for j,a,b in zip(c['group'],c['u'],c['r']))),file=f)
    return info
if __name__=='__main__':
    P=load()
    for i in IDS if len(sys.argv)<2 else ['scored_'+q for q in sys.argv[1:]]:
        r=solve(P[i])
        print(i,round(r['cpu_s'],2),r['trial_dict'],[(k,c['pair'],c['triple'],c['distinct_column_floor'],round(c['average_res_bits'],1))for k,c in r['summary'].items()],flush=True)

