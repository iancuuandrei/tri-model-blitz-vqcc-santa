# SPDX-License-Identifier: Apache-2.0
"""One-pole test. Integer references and finite-word evaluations. No float-based verdicts."""
from common import *
from decimal import Decimal as D, localcontext, getcontext, ROUND_HALF_EVEN
from bisect import bisect_right
getcontext().prec=72
def rnd(x):return int(x.to_integral_value(rounding=ROUND_HALF_EVEN))
def mobius(j0,j1,b,kind):
    """Output scale 2^10/sqrt(n), n=h*2^(b-1), h in [j0,j1]."""
    l,u=D(j0),D(j1);scale=(D(2)**(21-b)).sqrt()
    if kind=='pade':
        M=(l+u)/2;C=D(3);z=D(1)
    else:
        M=(l*u).sqrt()
        Z=(u/M).sqrt()
        def f(z,c): return z*(z*z+c)/(c*z*z+1)
        def pair(c):
            # Two critical points are reciprocal. Use the one on the right.
            a=(c*c-3)/(2*c);t=(a+(a*a-1).sqrt()).sqrt()
            return f(Z,c),f(t,c)
        lo,hi=D(3),Z+1/Z+1
        for _ in range(108):
            m=(lo+hi)/2
            y,t=pair(m)
            if y*t>1:lo=m
            else:hi=m
        C=(lo+hi)/2; y,t=pair(C)
        z=2/(y+1/y)
    A=z*scale/M.sqrt()/C
    B=A*M*(C-1/C);shift=M/C
    return A,B,shift

def cuts(p):
    for i in range(1<<p):
        b=i>>(p-1)
        j=(1<<(p-1))+(i&((1<<(p-1))-1)); h=1<<(22-p)
        yield j*h,(j+1)*h,b

def geometric(count):
    # All n in [2^20,2^22). Each interval is geometrically spaced.
    edges=[rnd(D(2)**(D(20)+D(2)*j/count)) for j in range(count+1)]
    for l,r in zip(edges,edges[1:]):yield l,r,1

def mantissa(x):
    k=np.zeros_like(x);n=x.copy()
    for j in (8,4,2,1):
        m=n<(1<<(22-2*j))
        k[m]+=j;n[m]<<=2*j
    assert n.min()>=1<<20 and n.max()<1<<22
    return n,k

def address(x,p):
    n,k=mantissa(x)
    b=n>>21;h=n<<(1-b);w=22-p
    j=(h>>w)+(b-1)*(1<<(p-1))
    return j,h&((1<<w)-1),k

def nearest_table(bins,F,kind,frac=0):
    """D rounded in sub-input units. B and A are integer, with F mantissa fraction bits.
       Rounding uses leading coefficient translated to match the centre.
    """
    t=[]
    for l,u,b in bins:
        a,r,s=mobius(l,u,b,kind)
        g=(D(l)+u)/2
        # Round D then match slope and value. Truncation bias +1/2.
        d=rnd((s+l)*(1<<frac))
        h=D(d)/(1<<frac)-l
        c=a+r/(g+s)
        A=rnd((c-r*(g+h)/(g+s)**2)*(1<<F)+D('.5'))
        B=rnd(((1<<F)*c-A+D('.5'))*(g+h)*(1<<frac))
        assert B<1<<63 and d>0
        t.append((A,B,d))
    return np.array(t,I)

def phase(data,tab,F,frac=0):
    j,r,k=data
    Y=tab[j,0]+(tab[j,1]//(tab[j,2]+(r<<frac)))
    return (Y<<(54-F+k)).view(U)
def check_many():
    groups=[]
    for p in (4,5,6,7,8):
        for kind in ('pade','minimax'):
            for F,f in ((35,4),(26,0),(25,0)):
                bins=list(cuts(p));tab=nearest_table(bins,F,kind,f)
                groups.append((p,kind,F,f,tab,None,Check()))
    for count in (16,32,34,35,36,37,38,40,44,48,52,56,60,64):
        for F,f in ((35,4),(26,0)):
            bins=list(geometric(count));tab=nearest_table(bins,F,'minimax',f)
            groups.append((count,'geometric',F,f,tab,np.array([l for l,r,b in bins],I),Check()))
    for x in chunks(65536):
        y=ref(x)
        n,k=mantissa(x);keys={p:address(x,p) for p in (4,5,6,7,8)}
        for p,kind,F,f,tab,geom,chk in groups:
            if geom is None:data=keys[p]
            else:
                j=np.searchsorted(geom,n,side='right')-1
                data=(j,n-geom[j],k)
            chk.update(x,phase(data,tab,F,f),y)
    out={}
    for p,kind,F,f,tab,geom,chk in groups:
        name=f'{kind}-{len(tab)}-F{F}-g{f}'
        out[name]=dict(**chk.result(),table_sha256=digest(tab.tobytes()),max_coeff_bits=[int(m).bit_length() for m in tab.max(axis=0)])
        if F!=25:print(name,chk.bad,chk.m,round(chk.ratio,7),chk.worst)
    write('pade_scan',dict(candidates=out))
def cross(xs,extra=0):
    """Necessary condition for a pole-free Mobius function. Strictly monotone legal y.
       Work in twice the verifier's unit to allow final half-up rounding.
    """
    ys,tols=ref(np.array(xs,dtype=I))
    bounds=[(2*(int(y)-int(t))-1-extra,2*(int(y)+int(t))+1+extra) for y,t in zip(ys,tols)]
    assert all(lo>bounds[i+1][1] for i,(lo,hi) in enumerate(bounds[:-1]))
    def cr(z):
        a,b,c,d=map(int,z)
        return Fraction((a-b)*(c-d),(a-c)*(b-d))
    target=cr(xs);lower=cr([q[i%2] for i,q in enumerate(bounds)])
    return dict(xs=xs,twice_units=bounds,CR_x=str(target),min_CR_y=str(lower),gap=str(lower-target),strict=bool(lower>target))
def obstruction():
    # 35 pairs of endpoints. No single piece can contain its four sample points.
    X=[rnd(D(2)**(D(18)+D(2)*j/35)) for j in range(36)]
    X[-1]-=1
    proof=[]
    for l,r in zip(X,X[1:]):
        z=[l,(3*l+r)//4,(l+3*r)//4,r]
        a=cross(z)
        assert a['strict']
        proof.append(a)
    for count in (16,32):
        p=count.bit_length()-1
        h=1<<(21-p)
        a=cross([2**20,2**20+h//4,2**20+3*h//4,2**20+h-1])
        assert a['strict']
    out=dict(segments_at_least=len(proof)+1,least_gap=min(float(Fraction(o['gap'])) for o in proof),witnesses=proof)
    print('witnesses',len(proof),out['least_gap'])
    write('pade_obstruction',out)
if __name__=='__main__':
    obstruction();check_many()
