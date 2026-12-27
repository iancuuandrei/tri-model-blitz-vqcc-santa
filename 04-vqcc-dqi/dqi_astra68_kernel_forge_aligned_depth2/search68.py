"""CEGAR driver, PySAT/CaDiCaL 1.9.5, incremental bounded runs.
A timeout or failure to fit another truth pattern is never counted as UNSAT.
"""
import safety
from pathlib import Path
import ctypes as C,time,json,random,sys,gc
from itertools import combinations
from pysat.solvers import Cadical195
from aligned68 import load_terms,rank,pieces,mul2,F,act
import wires
base=Path(__file__).resolve().parent
dll=C.CDLL(str(base/'dag68.dll'))
U=C.c_uint64
dll.clauses.restype=C.POINTER(C.c_int)
def pull(w,x):return (w&x).bit_count()&1
def material(T,n):
    def eval_rows(x):
        r=0
        for a,b,w in T:
            if pull(a,x) & pull(b,x>>n):r^=w
        return r
    return eval_rows
def span(B):
    a=[0]
    for b in B:a.extend([x^b for x in a])
    return a
def algebra(xs):
    piv={}
    def red(x):
        r=0
        while x:
            k=x.bit_length()-1
            if k not in piv:piv[k]=x,1<<len(piv)
            v,y=piv[k];x^=v;r^=y
        return r
    return list(map(red,xs)),len(piv)
def compress(T,n):
    a,b,w=zip(*T)
    w,r=algebra(w);a,f=algebra(a);b,g=algebra(b)
    return (f+g,r,material(list(zip(a,b,w)),f))
def solve(name,n,k,m,fn,budget,seed,limit,nonlinear=True,base_map=None):
    rng=random.Random(seed)
    tt=time.perf_counter()
    dll.build(n,k,m,int(nonlinear))
    s=Cadical195()
    def feed():
        q=dll.clauses()
        v=[];tot=0
        for i in range(dll.length()):
            x=q[i]
            if x:v.append(x)
            else:s.add_clause(v);v=[];tot+=1
        assert not v
        return tot
    nc=feed()
    # Full test bank for GF64 and smaller. For larger targets, include
    # every unit, every two-hot vector, then 100,000 general inputs.
    d=n if base_map is None else base_map[0]
    points=[(1<<i)|(1<<j)for i,j in combinations(range(d),2)]
    rng.shuffle(points)
    singles=[1<<i for i in range(d)]
    xbank=singles+points
    if d<=12:
        remaining=sorted(set(range(1,1<<d))-set(xbank));rng.shuffle(remaining);xbank+=remaining
    else:
        xbank+=[rng.getrandbits(d) for _ in range(100000)]
    ybank=(U*len(xbank))(*(fn(x)for x in xbank))
    xbank=(U*len(xbank))(*((base_map[1](x) if base_map else x)for x in xbank))
    # Start with small, structured restrictions. Add actual counterexamples.
    first=min(limit,max(12,min(48,d+12)))
    idx=sorted(range(len(xbank)),key=lambda i:(int(xbank[i]).bit_length()))[:first//2]
    idx=list(dict.fromkeys([*idx,*rng.sample(range(len(xbank)),first-len(idx))]))
    status='unstarted';tested=0;rounds=0
    while True:
        keep=min(limit-tested,len(idx));idx=idx[:keep]
        if not idx:status='sample_cap';break
        dll.rows((U*keep)(*(xbank[i] for i in idx)),(U*keep)(*(ybank[i] for i in idx)),keep)
        nc+=feed();tested+=keep;rounds+=1
        assert safety.check()<290000000
        s.conf_budget(max(1,budget-s.accum_stats()['conflicts']))
        result=s.solve_limited()
        if result is None:status='conflict_budget';break
        if result is False:status='UNSAT_on_constraints';break
        model=s.get_model()
        M=(C.c_ubyte*(dll.top()+1))()
        for v in model:
            if v>0:M[v]=1
        bad=(C.c_int*12)()
        count=dll.evaluate(M,xbank,ybank,len(xbank),bad,len(bad))
        idx=list(bad[:count])
        if not count:
            masks=[sum(M[dll.emitmask(i,j)]<<j for j in range(n+min(i//2,k)))for i in range(2*k+m)]
            Path(name+'.candidate.json').write_text(json.dumps(masks))
            status='sample_match_requires_verification';break
        if s.accum_stats()['conflicts']>=budget:status='conflict_budget';break
        if nc>750000:status='clause_budget';break
    z=dict(name=name,n=n,k=k,m=m,nonlinear=nonlinear,status=status,seed=seed,rows=tested,clauses=nc,
        vars=dll.top(),rounds=rounds,conflicts=s.accum_stats()['conflicts'],decisions=s.accum_stats()['decisions'],
        seconds=round(time.perf_counter()-tt,3),peak=safety.check())
    print(json.dumps(z),flush=True);s.delete();gc.collect()
    return z
def local(name,n,terms,idx,drop,budget,seed,rows):
    subset=[terms[i]for i in idx];nn,m,fn=compress(subset,n)
    k=len(idx)-drop
    assert nn<64 and k>=m
    z=solve(name,nn,k,m,fn,budget,seed,rows)
    z.update(frozen=len(terms)-len(idx),replacement_indices=idx)
    return z
def main():
    out=[]
    def test(*args):out.append(solve(*args))
    # Positive control needs a real depth-two DAG.
    test('selftest',3,2,1,lambda x:int(x==7),20000,668,7)
    assert out[-1]['status']=='sample_match_requires_verification'
    # Easy negative control: a degree-4 output cannot use two ANDs.
    test('negative',4,2,1,lambda x:int(x==15),20000,669,15)
    assert out[-1]['status']=='UNSAT_on_constraints'
    field=wires.GF2Field(6)
    T=load_terms()
    x12=json.load(open('clean/tower_terms.json'))['terms']
    for i in range(3):
        test(f'gf64_all_{i}',12,14,6,lambda x:field.mul(x&63,x>>6),45000,6180+i,164)
    for i in range(2):
        test(f'mul12_all_{i}',24,41,12,lambda x:F.mul(x&4095,x>>12),6500,6184+i,54)
    test('paired_all',24,60,24,lambda x:F.mul(x&4095,x>>12)|(F.mul(x&4095,F.square(x>>12))<<12),3200,6187,22)
    gs=pieces(T)
    for i,(p,q) in enumerate([(0,2),(2,3),(3,4)]):
        out.append(local(f'pair_remove_{i}',12,T,gs[p]+gs[q],2,12000,6200+i,105))
    for i in range(3):
        out.append(local(f'mul12_remove_{i}',12,x12,list(range(6*i,6*i+12)),1,22000,6230+i,175))
    for i,f in enumerate(['7-2-B','10-3-A','16-15-B']):
        raw=[list(map(int,l.split())) for l in Path('aligned_terms',f+'.txt').read_text().splitlines()]
        assert len(raw)==166
        # Both true diagonal bundles plus three cross evaluations. Their
        # input bases are compressed separately only after taking the union.
        idx=gs[2+i]+[62+j for j in gs[3+i]]+list(range(124+i*6,142+i*6))
        for drop in (8,1):
            out.append(local(f'aligned_{f}_save{drop}',24,raw,idx,drop,6000,6270+10*i+drop,48))
    # A direct full cross-leaf search in the 99 product, with all earlier
    # nonlinear wires allowed. No skipping the obstructed 9->8 single leaf.
    sys.modules['kickmix']=wires
    sys.path.insert(0,str(base/'clean/stack/conf_build/dqi_source/src/controller_work/night_root'))
    import extension24_tensor
    E=extension24_tensor.multiplication_tensor()
    for i in range(2):
        out.append(local(f'ext99_remove_{i}',24,E,list(range(i*18,i*18+18)),3,17000,6310+i,100))
    Path('dag_search.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
