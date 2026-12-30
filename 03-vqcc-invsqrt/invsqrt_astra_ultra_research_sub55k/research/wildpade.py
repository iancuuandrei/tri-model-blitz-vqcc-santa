# SPDX-License-Identifier: Apache-2.0
"""Coarse normalization, local Padé, truncated divisor, corrected numerator,
one integer quotient, rounded word and explicit 32/31 rotation encodings."""
from common import *
from wildpalette import quant
def rootround(n,den):
    a=math.isqrt(n*n//den)
    return a+(4*n*n>den*(2*a+1)**2)
def shifted(x,r,w):
    # j in 18..21, p in 0..5. Align only for arithmetic, retain j in the address.
    j=np.frexp(x)[1].astype(I)-1
    p=(21-j)//4;l=21-j-4*p
    N0=x<<(4*p+l);f=21-r
    addr=(l<<r)|((N0>>f)&((1<<r)-1))
    center=(N0>>f<<f)+(1<<(f-1))
    delta=N0-center
    b=24-w;M0=1<<b
    d=(4*center+3*delta+(M0>>1))>>b
    assert np.all((d>=(1<<(w-1)))&(d<(1<<w)))
    e=4*center+3*delta-(d<<b)
    assert np.all((e>=-M0//2)&(e<M0//2))
    return p,l,addr,center,delta,d,e
@lru_cache(None)
def tables(r,w,g,v,cf=True):
    # Table rows are exact nearest integers. v is precision on the short slope.
    b=24-w
    tab=[]
    for a in range(4<<r):
        m=(a>>r);p=(1<<r)+(a&((1<<r)-1))
        C=(2*p+1)<<(20-r)
        A=rootround(1<<(35+g),C>>m)
        B=rootround(1<<(36+g-b),C>>m)
        D0=(4*C)>>b
        slope=((B<<v)+(D0<<b)//2)//(D0<<b) if cf else 0
        tab.append((A,B,D0,slope))
    return np.array(tab,I)
def word(x,r,w,g,v,mode,pre=None):
    if pre is None:pre=shifted(x,r,w)
    p,l,a,C,delta,d,e=pre
    A,B,D0,H=tables(r,w,g,v)[a].T
    if mode=='exact':
        d=d*(1<<(24-w))+e
        prod=(2*A)*delta
    else:
        if mode=='correct':B=B-((H*e+(1<<(v-1)))>>v)
        elif mode=='perfectB':
            den=d<<(24-w)
            B=B-((B*e+(den>>1))//den)
        else:assert mode=='plain'
        prod=B*delta
    # Round via arithmetic floor with positive half. In the circuit this is
    # floor of the signed quotient followed by G fixed low bits of A.
    y=A+((-prod)//d)
    if g:y=(y+(1<<(g-1)))>>g
    return y<<(2*p)
def scan(r,w):
    shapes=[(7,12,'exact'),(7,12,'plain')]+[(g,v,'correct') for g in (4,6,8)for v in ([12,16]if g==6 else [14])]+[(7,14,'perfectB')]
    runs={key:[Check(),Check()]for key in shapes}
    for x in chunks(65536):
        geo=shifted(x,r,w)
        for k in shapes:
            z=word(x,r,w,*k,pre=geo).astype(U)
            runs[k][0].update(x,z<<29)
            runs[k][1].update(x,quant(z))
    out=[]
    for cfg,(a,b) in runs.items():
        tab=tables(r,w,*cfg[:2])
        t=[int(j).bit_length()for j in tab.max(axis=0)]
        p=a.result(32,1);q=b.result(31,2)
        print(r+2,w,cfg,'widths',t,'32',p['failures'],p['min_margin'],'31',q['failures'],q['min_margin'],flush=True)
        out.append(dict(g=cfg[0],v=cfg[1],mode=cfg[2],table_sha256=digest(tab.tobytes()),widths=t,R32=p,R31=q))
    write(f'wildpade_{r+2}_{w}',dict(N=N,width=w,segments=4<<r,per_octave=1<<r,trials=out))
if __name__=='__main__':scan(*map(int,sys.argv[1:]))
