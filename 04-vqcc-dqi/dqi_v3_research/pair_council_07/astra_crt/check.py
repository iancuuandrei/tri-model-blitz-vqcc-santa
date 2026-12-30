# SPDX-License-Identifier: Apache-2.0
r"""Run: python -I -B ..\guard.py check.py"""
from hybrid import *

from functools import lru_cache

def lag(xs,num,weight_poly):
    d=[1]
    for x in xs:d=product(d,[x,1])
    deriv=[0 if i%2 else y for i,y in enumerate(d[1:])]
    out=[(x,div(val(num,x),mul(val(deriv,x),val(weight_poly,x)))) for x in xs]
    assert all(x and y for x,y in out)
    return out
def colliding():
    vals=[]
    for c in (3391,2528):
        xs=[x for x in range(4096) if power(x^208,35)==c]
        assert len(xs)==35 and not set(xs).intersection((0,1))
        xg=lag(xs,[1,1],[1])
        sy=moments(xg)
        t,e=split(sy)
        h,a=packet(t)
        A,r=route(h)
        assert e==[0]*8 and r==a
        assert padet(t)==(h,a,63-a)
        assert route(A,r,True)==(h,0)
        vals.append(dict(c=c,a=a,h=h,S=sy,A=A,E=e))
        yield xg,vals
def eight():
    xs=[x for x in range(4096) if power(x,35)==1]
    assert len(xs)==35
    for degree in range(28,36):
        xg=lag(xs,[0]*(35-degree)+[1],M)
        t,e=split(moments(xg));h,a=packet(t)
        assert h==t and t==[int(i==degree-1) for i in range(62)]
        assert route(h)==([1]+[0]*61,degree) and degree==a
        yield xg
def affine():
    vals=[]
    for a in range(2,6):
        xg=[(1,div(a,weight(1))),(2,inv(weight(2)))]
        s=moments(xg)
        h,d=packet(split(s)[0])
        assert d==2 and h[0] and h[2] and not any(h[4:])
        assert h[2]==div(mul(5,a),a^1)
        vals.append((s,h))
    assert not any(sumxor(row) for row in zip(*[s for s,h in vals]))
    target=sumxor(h[2] for s,h in vals)
    assert target
    return dict(a=[2,3,4,5],support=[1,2],pivot_positions=[0,2],
                h2=[h[2] for s,h in vals],xor_S=0,xor_h2=target)

def pole_case():
    a,b=Q[:2];u=2;v=u^a^b;constant=mul(a,b)^mul(u,v)
    assert constant and u and v and not (trace(u) or trace(v))
    xs=[x for x in range(4096) if mul(x,x)^x in (u,v)]
    assert len(xs)==4
    xg=lag(xs,[1],P)
    e=linear_in(moments(xg))
    assert all(x is not INF and x!=ZERO for x in e)
    assert e[0]==e[1]==(inv(constant),0)
    h,_,_=pivots(e)
    assert h[0]==(constant,0) and h[1] is INF
    return xg,dict(x=xs,y_weights=[g for x,g in xg],u=u,v=v,difference=constant,
        first_two_input_pairs=e[:2],first_two_pivots=[h[0],'infinity'])
def gather():
    for k in range(36):
        xs=list(range(1,k+1))
        yield [(x,1) for x in xs]
        yield lag(xs,[1],M)
    rng=random.Random(7362)
    for k in range(35,25,-1):
        for i in range(2):
            xs=sorted(rng.sample(range(1,4096),k))
            yield [(x,rng.randrange(1,4096)) for x in xs]
    yield from eight()
    for xg,_ in colliding():yield xg
    yield pole_case()[0]
    for j in (0,1,7,30,34):
        yield lag(list(range(1,36)),qs(Q[j]),P)
        yield lag(list(range(1,36)),qs(Q[j]),M)
    for j in range(4):
        # A nonzero finite R at the start can still yield a pole when inverted.
        yield lag(list(range(1,36)),qs(CLOSE[j]),M)

@lru_cache(None)
def rank(n,d):
    if n<=d:return 0
    R=(n-1)//d
    return min(rank(m,d)+rank(n-m,d)+min(R+sum(max(0,min(m,n-d*j)-max(0,m-d*j))
         for j in range(1,R+1)),R*(1+min(d,m,n-m))) for m in range(1+R,n))
def prices():
    main={d:sum(rank(n-1,d) for n in range(2,63,2)) for d in (2,4,16)}
    top=sum(42*((n-1)//d+2) for d in (2,4,16) for n in range(2,63,2) if n>d)
    def f(n):return 0 if n==1 else f(n//2)+f(n-n//2)+n-1
    assert sum(rank(n-1,d) for d in (2,4,16) for n in range(2,71,2))==11947
    return dict(prefix62_rank_counts=main,prefix62_rank_T=sum(main.values())*42,prefix62_top_T=top,
            residuals62_partial_T=4*62*(701+12),all35_affine_reciprocal_partial_T=35*621+595*(701+48),
            all35_reference_products_long_step_max=sum(k+1 for k in range(1,36)),
            remove_31_units_T=(f(30)+f(32)+2*34)*42+31*634)
def run():
    t0=time.monotonic()
    close=json.loads((HERE.parent/'receipts'/'close.json').read_text(encoding='utf-8-sig'))['VERIFIED']
    assert close['quadratic_constants']==CLOSE and close['c']==CG
    z=list(colliding())[-1][1]
    x,y=z
    assert x['E']==y['E'] and x['A']==y['A'] and x['a']==31 and y['a']==32
    assert x['S'][:68]==y['S'][:68] and x['S']!=y['S']
    assert x['h'][:60]==y['h'][:60] and x['h'][-2:]==[1247,0] and y['h'][-2:]==[0,1247]
    hsh=hashlib.sha256()
    poles=Counter();ranks=Counter();residual_degrees=Counter()
    for row in gather():
        ans=test(row)
        assert anchored_test(row)==ans['degree']
        hsh.update(json.dumps(row,separators=(',',':')).encode())
        poles[len(ans['poles'])]+=1
        ranks[len(row)]+=1
        residual_degrees[ans['degree']]+=1
    assert set(ranks)==set(range(36)) and set(residual_degrees)==set(range(36))
    for j in range(70):
        s=[int(i==j) for i in range(70)]
        t,e=split(s)
        assert linear_fusion(t,e)==linear_in(s)
    src=[HERE/f for f in ('check.py','anchors.py','hybrid.py','localfield.py')]
    src+=[HERE.parent/'chair'/f for f in ('close.cpp','close.py','fused.py','unit.py')]
    src+=[HERE.parent/'receipts'/'close.json']
    src+=[HERE.parent/'astra_h'/f for f in ('program.py','field.py','receipt.json','gates.py')]
    rec=dict(SPDX_License_Identifier='Apache-2.0',
        VERIFIED=dict(scope='Small deterministic tests at word level only, no physical gate replay.',
         rows=sum(ranks.values()),row_sha256=hsh.hexdigest(),k=dict(sorted(ranks.items())),
         a62=dict(sorted(residual_degrees.items())),num_poles=dict(sorted(poles.items())),
         h_equals_projective_errors=0,packed_with_degree_inverse_errors=0,hybrid_forward_inverse_errors=0,
         all35_forward_inverse_errors=0,remove_31_units_errors=0,linear_fusion_basis_checks=70,
         quadratic_constants=Q,pole=pole_case()[1],collision_with_same_E=z,
         affine_counterexample=affine(),eight_way_collision_without_E=list(range(28,36))),
        PROJECTED=dict(**prices(),T_forward=None,T_inverse=None,peak_Q=None,score=None,build=False),
        source_sha256={str(f.relative_to(HERE.parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in src},
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset,seconds=round(time.monotonic()-t0,3))
    assert rec['peak_RSS_bytes']<400_000_000
    (HERE/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n',encoding='utf-8')
    print('VERIFIED',rec['VERIFIED']['rows'],rec['VERIFIED']['pole'],affine(),rec['PROJECTED'],flush=True)
if __name__=='__main__':run()
