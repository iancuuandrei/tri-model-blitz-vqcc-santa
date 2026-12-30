"""Forward and inverse without a stored slope. All quantities are integers."""
from tree import *
@lru_cache(None)
def settings():
    return expand(json.loads((ROOT/'tree.json').read_text()))

def first(g,d,trace=False):
    # 12 signed digits of the unmodified quotient. Each consumes one
    # position. z represents the odd cell center.
    a=g.copy()
    z=np.zeros_like(g)
    rows=[]
    for i in range(5,-7,-1):
        s=np.where(a>=0,1,-1)
        if i>=0:a=a-s*(d<<i)
        else:a=2*a-s*d
        z=2*z+s
        if trace:rows.append(a.copy())
    k=shift(z,d,settings())
    initial=a+7*d-k
    r=initial.copy()
    tail=np.zeros_like(g)
    after=[]
    for j in range(8,-1,-1):
        s=np.where(r>=0,1,-1)
        v=d<<(j-6) if j>=6 else (d+(1<<(5-j)))>>(6-j)
        r-=s*v
        tail=2*tail+s
        if trace:after.append(r.copy())
    # floor code E. D is the bitwise complement used by DIV2.
    E=64*(z-7)+tail-(r<0)
    if trace:return ~E,z,a,k,initial,tail,r,rows,after
    return ~E

def floor3(u,d):
    delta=np.zeros_like(d)
    for i in (2,1,0):
        trial=d<<(i+1)
        take=u>=trial
        u=u-trial*take
        delta+=take.astype(np.int64)<<i
    assert np.all((u>=0)&(u<2*d))
    return delta

def restore(D,d):
    # b is a block index in the final quotient. Six low signed weights
    # carry the rounding error. The exact higher weights telescope.
    E=~D
    b=E>>7
    low=sum((2*((E>>(j+1))&1)-1)*((d+(1<<(5-j)))>>(6-j)) for j in range(6))
    # Approximate inverse curvature. Omit the lowest bit of b.
    z0=4*(b>>1)+2
    chi=(3*z0*z0+2048)>>12
    t=d+low+chi
    # Only the bottom six bits of 2bd are needed for overlap repair.
    r6=(t+2*(b&31)*(d&31)+32)%64-32
    delta=floor3(t-r6,d)
    z=2*(b+delta)+1
    k=shift(z,d,settings())
    last=chi-r6-k
    # A separate direct inverse can restore g without generating delta.
    g=(2*b*d+t+32)>>6
    return g,z,k,last,delta,-r6

def undo(D,d,z,last):
    # Undo the nine signed digits with just E,z and the sign residue.
    E=~D
    off=E-64*(z-7)
    assert np.all((-512<=off)&(off<512))
    r=last.copy()
    for j in range(9):
        a=2*(((off+512)>>(j+1))&1)-1
        v=d<<(j-6) if j>=6 else (d+(1<<(5-j)))>>(6-j)
        r+=a*v
        assert np.array_equal(a>0,r>=0)
    r+=shift(z,d,settings())-7*d
    for i in range(-6,6):
        a=2*(((z+4095)>>(i+7))&1)-1
        if i<0:
            assert not ((r+a*d)&1).any()
            r=(r+a*d)>>1
        else:r+=a*(d<<i)
        assert np.array_equal(a>0,r>=0)
    return r

