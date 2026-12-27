"""Independent exact cross-ratio certificates for quantized one-pole models."""
from common import *
from fractions import Fraction as Fr
from functools import lru_cache
RQ=ROOT.parent/'receipts'
def cr(x):
    a,b,c,d=x
    return Fr((a-b)*(c-d),(a-c)*(b-d))
@lru_cache(maxsize=16384)
def refpair(x):
    q=math.isqrt((1<<130)//x)
    return (q+1)>>1,q>>25
def original():
    file=RQ/'pade_obstruction.json'
    d=json.loads(file.read_text())
    nextx=1<<18
    gaps=[]
    for i,w in enumerate(d['witnesses']):
        xs=w['xs']
        assert xs[0]==nextx and all(l<r for l,r in zip(xs,xs[1:]))
        bounds=[]
        for x in xs:
            y,t=refpair(x)
            bounds.append([2*(y-t)-1,2*(y+t)+1])
        assert all(a[0]>b[1] for a,b in zip(bounds,bounds[1:]))
        assert bounds==w['twice_units']
        lo=cr([q[j%2] for j,q in enumerate(bounds)])
        gap=lo-cr(xs)
        assert lo==Fr(w['min_CR_y']) and cr(xs)==Fr(w['CR_x'])
        assert gap==Fr(w['gap']) and gap>0 and w['strict']
        gaps.append(gap)
        nextx=xs[-1]
    assert nextx==(1<<20)-1 and len(gaps)==35
    return dict(blocks=len(gaps),minimum_gap=str(min(gaps)),minimum_float=float(min(gaps)),file_sha256=digest(file))
def edge(i,n,base=18,power=2):
    # nearest integer to 2^(base+power*i/n), using bisection on exact powers
    lo=1<<base;hi=1<<(base+power)
    M=1<<(base*n+power*i)
    while hi-lo>1:
        m=(hi+lo)//2
        if m**n<=M:lo=m
        else:hi=m
    return lo+((2*lo+1)**n<=(M<<n))
def centers(n=35,base=18,power=2):
    edges=[edge(i,n,base,power) for i in range(n+1)]
    edges[-1]-=1
    for l,r in zip(edges,edges[1:]):
        yield (l,(3*l+r)//4,(l+3*r)//4,r)
def bounds(x,F=25,cap=0,mode='grid'):
    # k=1 throughout, half unit endpoints doubled. Common denominator 2^21.
    y,t=refpair(x)
    unit=1<<(55-F)
    M=1<<21
    if mode=='grid':
        L=(y-t+unit-1)//unit
        U=(y+t)//unit
        assert L<=U
        return (2*L-1)*M-2*cap,(2*U+1)*M+2*cap
    assert mode=='wide'
    # Accept every finer output step, allow half a grid and +cap/M grid drift.
    return (2*(y-t)*M-(M+2*cap)*unit,2*(y+t)*M+(M+2*cap)*unit)
def validate(xs,bs):
    assert all(l<r for l,r in zip(xs,xs[1:]))
    assert all(a[0]>b[1] for a,b in zip(bs,bs[1:]))
    lo=cr([q[j%2] for j,q in enumerate(bs)])
    return lo-cr(xs)
def best_four(xs,F,radius=128,capfn=None):
    out=[]
    for i,x in enumerate(xs):
        a,b=((0,radius) if i==0 else (-radius,0) if i==3 else (-radius,radius))
        # Prefer narrow one-sided preimages, then points close to desired placement.
        def want(v):
            y,t=refpair(v)
            unit=1<<(55-F)
            delta=((y+t) if i&1 else (t-y))%unit
            e=0 if capfn is None else capfn(v)
            return e*unit-delta*(1<<21),abs(v-x)
        out.append(min(range(x+a,x+b+1),key=want))
    return out
def fixed_proof(n,F,radius=128,base=18,power=2,capfn=None,mode='grid'):
    violations=0;worst=Fr(1);lines=[]
    for xs in centers(n,base,power):
        if mode=='grid':vs=best_four(xs,F,radius,capfn)
        else:vs=xs
        caps=[0 if capfn is None else capfn(x) for x in vs]
        bs=[bounds(x,F,c,mode) for x,c in zip(vs,caps)]
        gap=validate(vs,bs)
        violations+=gap<=0
        worst=min(worst,gap)
        lines.append(dict(x=vs,cap=caps,gap=str(gap)))
    return dict(F=F,n=n,radius=radius,base=base,power=power,mode=mode,invalid=violations,least_gap=str(worst),
                least_float=float(worst),witnesses=lines)
def failure(F):
    # A coarse grid can miss an individual tolerance interval outright.
    unit=1<<(55-F)
    for x in range(1048575,1048000,-1):
        y,t=refpair(x)
        if (y-t+unit-1)//unit>(y+t)//unit:
            return dict(F=F,x=x,target=y,tolerance=t,grid=unit)
def main():
    report=original()
    print(report)
    empty=failure(23)
    assert empty
    proofs=[]
    for F in range(24,30):
        failures=sum(validate(xs,[bounds(x,F) for x in xs])<=0 for xs in centers())
        best=None
        for n in range(35,47):
            p=fixed_proof(n,F,16 if F>=27 else 128)
            if p['invalid']:break
            best=p
        assert best, F
        best.update(failed_fixed_displacements=failures)
        proofs.append(best)
        print(F,'original invalid',failures,'new n',best['n'],best['least_float'])
    fine=fixed_proof(35,30,0,mode='wide')
    assert fine['invalid']==0
    proofs.append(fine)
    print('fine>=30',fine['least_float'])
    save('r2_pade',dict(previous=report,coarse=empty,proofs=proofs),['common.py','r2_pade.py'])
if __name__=='__main__':main()

