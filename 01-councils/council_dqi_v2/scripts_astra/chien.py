"""Bit-exact scan component and shortened trace checks. No executable circuit files.
Law for sampled masks is independent of #47's archived qualifying draws.
"""
from common import *
from wiremodel import GF2Field
from collections import Counter
import math,random,statistics
from functools import reduce
from operator import xor
from contract import weights
F=GF2Field(12)
mul=F.mul
with archive(ZIP) as z:
    ns=dict(__name__='trace_source')
    exec(compile(z.read('trace_plan.py'),'trace_plan.py','exec'),ns)
with archive(EVID) as e:
    U=json.loads(e.read('release/stack/placement.json'))['modulus']
    receipt=json.loads(e.read('release/stack/trace_scan.json'))
ns['mul']=mul
SCAN=ns['SCAN'];FULL=ns['FULL'];bits=ns['bits']
def parity(a):return a.bit_count()&1
def tr(x):
    y=0
    for _ in range(12):y^=x;x=mul(x,x)
    assert y in (0,1)
    return y
trtab=list(map(tr,range(4096)))
dual=[sum(trtab[mul(a,1<<j)]<<j for j in range(12)) for a in range(4096)]
assert len(set(dual))==4096
back=[0]*4096
for a,d in enumerate(dual):back[d]=a
def ev(p,x):
    y=0
    for v in reversed(p):y=mul(x,y)^v
    return y
def times(p,a):
    out=[0]*(len(p)+1)
    for i,c in enumerate(p):out[i]^=mul(a,c);out[i+1]^=c
    return out
def interp(xs,ys):
    p=[0]*len(xs);basis=[1]
    for x,y in zip(xs,ys,strict=True):
        t=mul(y^ev(p,x),F.invert(ev(basis,x)))
        for j,c in enumerate(basis):p[j]^=mul(c,t)
        basis=times(basis,x)
    assert [ev(p,x) for x in xs]==ys
    return p
def product(xs):return reduce(times,xs,[1])
a16=[i for i in range(4096) if trtab[i]][:8]
def divisor(x):
    t=1
    for a in a16:t=mul(t,mul(x,x)^x^a)
    return mul(mul(x,ev(U,x)),mul(t,t))
G=product(FULL[:70])
GX=[ev(G,x) for x in SCAN]
DIV=[divisor(x) for x in SCAN]
assert all(GX) and all(DIV) and len(SCAN)==4026
scale=[mul(g,F.invert(d)) for g,d in zip(GX,DIV)]
def xorrows(a):return reduce(xor,a,0)
def low(r):return (r&-r).bit_length()-1
def initial():
    rels=list(ns['minimal_relations'](SCAN))
    ns['minimal_relations']=lambda _:iter(rels)
    emits,cl,checks=ns['plan']()
    keep={h for l,h,j,n in checks}
    rows=[r for r in rels if r.bit_length()-1 in keep]
    assert len(rows)==len(checks)==255
    assert len({low(r) for r in rows})==255
    assert all(not xorrows(ns['column'](SCAN[i]) for i in bits(r)) for r in rows)
    assert sum(bool(e or c>=0) for e,c in zip(emits,cl))==4024
    return rows,emits,cl
H,emits,cl=initial()
Hix={r.bit_length()-1:i for i,r in enumerate(H)}
hix={low(r):i for i,r in enumerate(H)}
def shorten(zeros):
    # Intersect the code with the zero-on-Z subspace. At each zero remove the
    # row with greatest left endpoint, keeping distinct leading positions.
    work=H[:]
    for z in zeros:
        mask=1<<z
        pivot=max((x for x in work if x&mask),key=low,default=0)
        if pivot:work=[(x^pivot if x&mask else x) for x in work if x!=pivot]
    # Keep starts, make all ends distinct. This is a minimum-span basis.
    end={}
    for x in sorted(work,key=low,reverse=True):
        j=low(x)
        while x.bit_length() in end:x^=end[x.bit_length()]
        assert x and low(x)==j and j in hix and x.bit_length()-1 in Hix
        end[x.bit_length()]=x
    rows=list(end.values())
    assert len(rows)>=255-len(zeros) and all(all(not (x>>z)&1 for z in zeros) for x in rows)
    return rows
def allocate(rows):
    e=[0]*4026;c=[-1]*4026
    end=[-1]*14;peak=0
    for r in sorted(rows,key=low):
        start,finish=low(r),r.bit_length()-1
        lane=next(i for i,t in enumerate(end) if t<start)
        end[lane]=finish
        peak=max(peak,lane+1)
        assert c[finish]==-1
        c[finish]=lane
        for i in bits(r^(1<<finish)):e[i]|=1<<lane
    return e,c,peak
forms,lin=ns['chart']()
def chart(x):
    w=sum(parity(x&m)<<j for j,m in enumerate(forms))
    b=w^4095
    p=b&(b>>1)&341
    s=parity(w&lin)^parity(p)
    assert s==trtab[mul(x,mul(x,x))]^1
    assert ((p==341) and b>>10==3)==(x==0)
    return p,parity(w&lin),b>>10
lut=list(map(chart,range(4096)))
def scan(D,K,masks,plans,skip_all):
    emit,close=plans
    acc=out=T=neg=0
    for j,(d,k,m) in enumerate(zip(D,K,masks)):
        p,l,t=lut[d]
        z=close[j]
        touched=z>=0 or emit[j]
        if skip_all and not m:assert not touched;continue
        if not m and not touched:continue
        if z>=0:
            fix=(acc>>z&1)^l^parity(p&85)
            assert fix==p>>8
            neg+=int(fix==1)
            p=(p&85)|(fix<<8);acc&=~(1<<z)
        acc^=emit[j] if parity(p)^l else 0
        T+=5-int(z>=0)
        if m:
            # Five pair products followed by the two remaining controls and a selected parity.
            v=1
            for i in (0,2,4,6,8):v&=p>>i
            out^=(v&1)&(t==3)&parity(m&k)
            T+=6
    assert acc==0
    assert out==xorrows(parity(k&m) for d,k,m in zip(D,K,masks) if d==0)
    return out,T,neg
def fixture(k,rng,mode):
    # Genuine distinct nonzero error positions, exact 70 syndromes, actual degree-35
    # locator with zero padding, and K values interpolated against x*U*P^2.
    roots=rng.sample(list(FULL[1:]),k)
    if k>=3:roots=[FULL[1],FULL[70],FULL[-1]]+rng.sample(list(FULL[2:70]+FULL[71:-1]),k-3)
    vals=[rng.randrange(1,4096) for x in roots]
    S=[xorrows(mul(F.pow(x,i+1),v) for x,v in zip(roots,vals)) for i in range(70)]
    locator=product(roots+[0]*(35-k))
    num=interp(roots,[mul(divisor(x),v) for x,v in zip(roots,vals)])
    D=[ev(locator,x) for x in SCAN];K=[ev(num,x) for x in SCAN]
    assert sum(v==0 for v in D)==sum(x in SCAN for x in roots)
    M=[rng.randrange(4096) if mode=='uniform' else 0 for _ in range(4096)]
    direct=xorrows(parity(M[x]&v) for x,v in zip(roots,vals))
    xs=FULL[1:71]
    h=[0]+interp(xs,[mul(back[M[x]],F.invert(x)) for x in xs])
    resid=[dual[mul(back[M[x]]^ev(h,x),F.invert(g))] for x,g in zip(SCAN,GX)]
    assert resid[0]==0
    orig=choose(resid,True)
    best=choose(resid,False)
    amounts=[]
    for label,short in ((orig,False),(orig,True),(best,True)):
        correction=xorrows(trtab[mul(c^mul(back[label],v),s)] for c,v,s in zip(h[1:],G[1:],S))
        masks=[dual[mul(scale[i],back[v^label])] for i,v in enumerate(resid)]
        zeros=[i for i,m in enumerate(masks) if not m]
        rows=shorten(zeros) if short else H
        e,c,pk=allocate(rows)
        got,T,neg=scan(D,K,masks,(e,c),short)
        assert direct==got^correction
        if short:assert T==11*(4026-len(zeros))-len(rows)
        else:assert T==44031-sum((6 if e[i] or c[i]>=0 else 11) for i in zeros)
        amounts.append([T,len(zeros),len(rows),pk,neg])
    return dict(k=k,mode=mode,phase=direct,zeros_in_scan=D.count(0),bills=amounts)
def choose(values,full):
    cnt=Counter(values)
    if full:return max(cnt,key=lambda i:(cnt[i],-i))
    return max(range(64),key=lambda i:min(7,cnt[i]))
def simulation(n=4096):
    rng=random.Random(582783)
    scores=[];rankloss=Counter()
    for _ in range(n):
        v=[0]+[rng.getrandbits(12) for _ in range(4025)]
        orig=choose(v,True);full=choose(v,False)
        a=[i for i,x in enumerate(v) if x==orig];b0=[i for i,x in enumerate(v) if x==full]
        def loss(z):
            # Rank of evaluation on inactive coordinates, equal to lost checks.
            piv={}
            for i in z:
                m=sum(((x>>i)&1)<<k for k,x in enumerate(H))
                while m:
                    if m.bit_length() not in piv:piv[m.bit_length()]=m;break
                    m^=piv[m.bit_length()]
            return len(piv)
        p,s=loss(a),loss(b0)
        if _<24:assert p==255-len(shorten(a)) and s==255-len(shorten(b0))
        rankloss[len(a)-p]+=1
        old=44031-sum((6 if emits[i] or cl[i]>=0 else 11) for i in a)
        scores.append((old,44031-11*len(a)+p,44031-11*len(b0)+s,len(a),len(b0),p,s))
    return dict(shots=n,means=list(map(statistics.fmean,zip(*scores))),saved_zero_rank=rankloss,
                paired_sd=[statistics.stdev(x[0]-x[j] for x in scores) for j in (1,2)])
def main():
    rng=random.Random(521)
    fixtures=[fixture(k,rng,'uniform') for k in (0,1,2,3,15,17,20,25,27,29,30,31,32,33,34,35)]
    fixtures+=[fixture(35,rng,'zero')]
    # Verify a negative control by omitting the trace-identity linear correction.
    altered=sum(int(l!=0) for p,l,t in lut)
    peak={w:len(ns['plan'](SCAN,w)[2]) for w in (0,2,4,8,9,10,12,13,14,15,24)}
    assert len(H)==255 and 11*len(SCAN)-len(H)==44031
    assert receipt['actual_T_law'] and receipt['fixed']==list(FULL[1:70])
    with archive(ZIP) as z:
        assert b'mode_scan.install(v.Adaptive)' in z.read('gap_kernels.py')
        assert b'adaptive.LABEL_BITS=12' in z.read('mode_scan.py')
    data=dict(variants=['release_full_mode','short_full_mode','short_legacy_capped64'],cells=4026,checks=255,touched=4024,all_chart_values=len(lut),
              bad_if_linear_correction_omitted=altered,fixtures=fixtures,phase_tests=3*4026*len(fixtures),
              closures_by_lanes=peak,simulation=simulation(),initial_support=sum(x.bit_count() for x in H),
              union_bound_log2={n:math.log2(math.comb(4095,n))-12*(n-70) for n in (145,146,163)})
    dump('chien.json',data)
    for a in fixtures:print(a)
    for k in data:
        if k!='fixtures':print(k,data[k])
if __name__=='__main__':main()
