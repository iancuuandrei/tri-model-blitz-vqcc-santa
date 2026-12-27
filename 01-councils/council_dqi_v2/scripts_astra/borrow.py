"""Borrowed Boolean and field identities, exact charges for the specified constructions.
No claim of a native implementation of the cited dual tensor ranks.
"""
from common import *
from wiremodel import GF2Field
from random import Random
from functools import reduce
from operator import xor
from collections import Counter
import types,io
from liveness import getcalls
F=GF2Field(12)
mul=F.mul
def parity(x):return x.bit_count()&1
def inv(x):return F.invert(x) if x else 0
def conj(x):return x^(x>>12)
def mul24(x,y):
    a=x&4095;b=x>>12;c=y&4095;d=y>>12
    return (mul(a,c)^mul(2048,mul(b,d)))|((mul(a,d)^mul(b,c)^mul(b,d))<<12)
def inv24(x):return mul24(conj(x),inv(mul24(conj(x),x)))
def dual(s,a,u,v,fn,n):return fn(s,u)|((fn(s,v)^fn(a,u))<<n)
def and_borrowed(n,x,d,t):
    # A full ladder through arbitrary dirty bits and a second ladder omitting
    # the first toggle. All middle contributions cancel pairwise.
    def sweep(d,t,start):
        for i in range(start,n-2):
            c=((x&1) if i==0 else (d>>(i-1))&1) & ((x>>(i+1))&1)
            d^=c<<i
        t^=(d>>(n-3))&(x>>(n-1))&1
        for i in reversed(range(start,n-2)):
            c=((x&1) if i==0 else (d>>(i-1))&1) & ((x>>(i+1))&1)
            d^=c<<i
        return d,t
    a,b=sweep(d,t,0);d1,t1=sweep(a,b,1)
    assert d==a==d1 and t1==t^int(x==(1<<n)-1)
    return b!=t1
def split(n,r,x,t,m):
    # Clean prefix AND, retire prefix ladder, compute last segment, HMR the
    # retained flag, and repay only if its classical HMR bit is one.
    k=n-r
    assert k>=2 and k-1<=r
    v=1;T=0
    for i in range(k):
        v&=x>>i
        if i:T+=1
    v&=1
    w=v
    for i in range(k,n):w&=x>>i;T+=1
    phase=m&v
    if m:
        u=1
        for i in range(k-1):
            u&=x>>i
            if i:T+=1
        phase^=u&(x>>(k-1))&1
    assert t^w==t^int(x==(1<<n)-1) and phase==0
    assert T==n-1+m*(k-2)
    return T
def matrix_rank(rows):
    piv={}
    for x in rows:
        while x:
            k=x.bit_length()
            if k not in piv:piv[k]=x;break
            x^=piv[k]
    return len(piv)
def extension_terms():
    with archive(ZIP) as z:
        terms=json.loads(z.read('tower_terms.json'))['terms']
        with zipfile.ZipFile(io.BytesIO(z.read('vendor/dqi_source.zip'))) as v:
            name=next(p for p in v.namelist() if p.endswith('/extension24_tensor.py'))
            code=v.read(name).decode()
        scope=dict(F=F,__name__='extension_terms')
        exec(compile('from functools import cache\n'+code[code.index('def trace('):],name,'exec'),scope)
        assert scope['DELTA']==2048
        return terms,scope['multiplication_tensor']()
def product(terms,x,y,z=0):
    for a,b,w in terms:
        if parity(a&x)&parity(b&y):z^=w
    return z
def test():
    rand=Random(8823)
    bad=Counter();counts=Counter()
    words=rand.getrandbits
    for n in (3,4,5,6,12,24):
        if n<=6:tests=((x,d,t) for x in range(1<<n) for d in range(1<<(n-2)) for t in (0,1))
        else:
            tests=(((1<<n)-1 if i%4==0 else (i&4095 if n==12 else words(n)),words(n-2),i&1) for i in range(16384))
        for x,d,t in tests:
            bad['one_sweep_'+str(n)]+=and_borrowed(n,x,d,t)
            counts['borrow_'+str(n)]+=1
    for r in range(12,23):
        for i in range(1024):
            x=words(24) if i%3 else (1<<24)-1
            if i%3==2:x=(1<<24)-1-(1<<(i%24))
            for m in range(2):
                split(24,r,x,i&1,m);counts['guarded_prefix']+=1
    terms12,terms24=extension_terms()
    rank_probes={}
    for n,terms,fn in ((12,terms12,mul),(24,terms24,mul24)):
        assert len(terms)=={12:42,24:99}[n]
        for i in range(n):
            for j in range(n):
                x,y=1<<i,1<<j
                q=words(n)
                assert product(terms,x,y,q)==fn(x,y)^q
                counts['basis_'+str(n)]+=1
        for _ in range(4096):
            x,y=words(n),words(n)
            m,h=words(n),words(n)
            zh=product(terms,x,y,h)
            assert product(terms,x,y,zh)==h
            f=fn(x,y)
            assert parity(m&zh)^parity(m&h)==parity(m&f)
            bad['raw_dirty_mul_'+str(n)]+=parity(m&zh)!=parity(m&f)
            counts['dirty_mul_'+str(n)]+=1
            a,v=words(n),words(n);d=words(2*n);u=words(2*n)
            # Evaluate the product of two dual numbers. Check a concrete
            # three-real-product version, independent of the cited faster ranks.
            Y=dual(x,a,y,v,fn,n)
            G=product(terms,x,y,d&((1<<n)-1)) | (product(terms,a,y,product(terms,x,v,d>>n))<<n)
            assert Y^d==G and parity(u&G)^parity(u&d)==parity(u&Y)
            assert G^Y==d
            bad['raw_dirty_dual_'+str(n)]+=parity(u&G)!=parity(u&Y)
            counts['dirty_dual_'+str(n)]+=1
        probes=range(1,4096) if n==12 else [1<<j for j in range(n)]+[rand.randrange(1,1<<n) for _ in range(4096)]
        ranks=Counter(matrix_rank([fn(1<<i,y) for i in range(n)]) for y in probes)
        assert set(ranks)=={n}
        rank_probes[n]=ranks
    for x in range(4096):
        for d in (0,1,4095,words(12)):
            y=d^inv(x);m=words(12)
            assert inv(inv(x))==x and (y^inv(x))==d
            assert parity(y&m)^parity(d&m)==parity(inv(x)&m)
            # Contaminating norm before inv0 is nonlinear even with a difference readout.
            bad['nonlinear_inv12']+=((inv(d^x)^inv(d))!=inv(x))
            counts['inv12']+=1
    for m in (1,2,3,4):
        for i in range(4096):
            x=0 if i%131==0 else words(24)
            N=mul24(x,conj(x));assert N<4096
            f=inv(N)
            d=words(12);targets=[(words(24),words(24)) for j in range(m)]
            c,s=words(24),words(12)
            def phase(w):
                y=mul24(conj(x),w)
                return parity(y&c)^parity(w&s)^reduce(xor,(parity(mul24(p,y)&a) for p,a in targets),0)
            assert mul24(x,inv24(x))==int(x!=0)
            assert phase(f)==(phase(f^d)^phase(d))
            assert f^(f^d)==d
            bad['raw_dirty_stream']+=phase(f^d)!=phase(f)
            counts['dirty_stream']+=1
    # Compute once and HMR a dirty qubit? The reset channel maps both
    # computational inputs to zero and loses a relative phase on a superposition.
    for d in (0,1):
        for a in (0,1):
            for b in (0,1):
                for m in (0,1):
                    f=a&b
                    bad['dirty_hmr_value']+=d!=0
                    bad['dirty_hmr_phase']+=bool(((d^f)&m)^(f&m))
                    counts['hmr']+=1
    for d in (0,1):
        for p in (0,1):
            for z in (0,1):
                for w in (0,1):
                    # Cache two outputs on a dirty wire, two toggles required.
                    zz=z^d;ww=w^d;h=d^p
                    zz^=h;ww^=h;h^=p
                    assert (h,zz,ww)==(d,z^p,w^p)
                    counts['two_uses']+=1
    # Test the pure one-sweep bottleneck on each actual CRT update.
    blocks=[(i,tr-tl,entry) for i,j,file,fn,line,l,r,tl,tr,entry,st in getcalls()
            if file=='fused_crt_synthesis.py' and fn=='emit_prefix']
    assert len(blocks)==33 and sum(t for _,t,_ in blocks)==27720 and set(t for _,t,_ in blocks)=={42*i for i in range(4,37)}
    assert all(en==865 for _,_,en in blocks)
    for i in range(17):
        t=2*i;kap=2048^mul(t,t)^t
        assert not any(mul(x,x)^x^kap==0 for x in range(4096))
    # For rank-n field multiplication and a mixed linear allocation, any
    # earlier outputs that can depend on a retiring input fill a full word.
    cuts=[]
    for n,terms in ((12,terms12),(24,terms24)):
        for mode in ('source','reversed'):
            ts=list(terms if mode=='source' else reversed(terms))
            before=[matrix_rank([v for _,v,_ in ts[i:]]) for i in range(len(ts)+1)]
            after=[matrix_rank([w for _,_,w in ts[:i]]) for i in range(len(ts)+1)]
            k=next(i for i,r in enumerate(before) if r<n)
            assert after[k]==n
            cuts.append(dict(n=n,order=mode,retirement=k,partial=after[k],remaining=before[k],
                             peak_required=max(before[i]+after[i+1] for i in range(len(ts)))))
    data=dict(tests=counts,negative_controls=bad,rank_probes=rank_probes,first_cuts=cuts,CRT_calls=blocks,
              split24={r:[23,23+22-r,23+(22-r)*.5] for r in range(12,23)},
              and_costs={n:dict(clean=n-1,borrowed=4*n-8,borrowed_wires=n-2) for n in (12,24)})
    dump('borrow.json',data)
    for k in data:
        if k!='CRT_calls':print(k,data[k])
if __name__=='__main__':test()
