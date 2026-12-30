# SPDX-License-Identifier: Apache-2.0
"""A displacement solve which carries the zero factor in place.
No modular regularization, measured on the exact same padded (D,P) pairs.
"""
from terminal_sweep import *
from unified import rem,divide_one

def data():
    info=read(R9/'receipts'/'terminal35.json')['VERIFIED']
    a=R9/'tmp'/'terminal35-u16.bin';b=R9/'tmp'/'terminal35-P.bin'
    assert digest(a)==info['fixture_sha256'] and digest(b)==info['P_sha256']
    return np.memmap(a,dtype='<u2',mode='r',shape=(103078,106)),np.memmap(b,dtype='<u2',mode='r',shape=(103078,35))

def lift_dual(b,c,U,V,stats,undo=False):
    # b has n+1 words, c n. U,V and the outputs each have n.
    # Shared Euclidean step. Remainder and two taps, grouping solely on CPU.
    n=len(c);N=c.shape[1];r=blank(n,N);s=blank(n,N)
    if not n:return r,s
    for d,ii in groups(degree(c)):
        B=b[:,ii]
        if d<0:
            # At this boundary the common factor is exactly X^n.
            assert not B[:-1].any() and not U[:,ii].any() and not V[:,ii].any()
            stats['end_'+str(n)]+=len(B[0])
            continue
        k=n-d;C=c[:d+1,ii];R=rem(B,C)
        assert B[-1].all() and C[-1].all()
        stats['gap_'+str(k)]+=len(B[0])
        def advance(x):
            f,z=divide_one(x,C)
            return f[::-1],z
        def append(y,f):
            # rev(v)/c* is known only through d coefficients. The k unseen
            # terms must be reinserted by a middle product.
            impact=prod(C[::-1],y)[d:] if d else blank(0,len(B[0]))
            z=ag.solve(cut(impact,k),C[::-1],k)
            if undo:return series(B[::-1],f^z,k)
            return ag.solve(f,B[::-1],k)^z
        if not undo:
            f,x=advance(U[:,ii]);g0,y=advance(V[:,ii])
            u,v=lift_dual(C,R,x,y,stats)
            r[:,ii]=np.vstack((u,append(u,f)))
            s[:,ii]=np.vstack((v,append(v,g0)))
        else:
            u=U[:d,ii];v=V[:d,ii]
            f=append(u,U[d:,ii]);g0=append(v,V[d:,ii])
            x,y=lift_dual(C,R,u,v,stats,True)
            r[:,ii]=prod(C,f[::-1])^cut(x,n)
            s[:,ii]=prod(C,g0[::-1])^cut(y,n)
    return r,s
def encode(d,p,stats):
    x=ref.sqrt_table[d];a=x[::2];b=x[1::2]
    u=ref.sqrt_table[p[::2]];v=ref.sqrt_table[p[1::2]]
    T=mul(u[17],I[b[17]])
    U=rem(u,b);C=rem(a,b)
    y,z=lift_dual(b,C,U,v,stats)
    L=blank(35,len(T))
    L[:34:2]=z;L[1:34:2]=y;L[34]=T
    # Compare the two high expansions with unreduced representatives.
    Y=series(b[::-1],y,17)[::-1];Z=series(b[::-1],z,17)[::-1]
    eq(rem(prod(a,Y),b),U);eq(rem(prod(a,Z),b),v)
    s=np.minimum(first(a),first(b))
    assert (degree(Y)<17-s).all() and (degree(Z)<17-s).all()
    return L

def apply(d,L):
    x=ref.sqrt_table[d[::-1]]
    out=series(x,L,34)
    last=L[-1].copy()
    last^=plus1(mul(x[1:34:2][::-1],L[1:34:2]),0)
    return sq(np.vstack((out,last))[::-1])

def recover(d,K):
    x=ref.sqrt_table[d];a=x[::2];b=x[1::2]
    z=ref.sqrt_table[K[::-1]]
    L=ag.solve(z[:34],x[::-1],34)
    T=z[-1]^plus1(mul(a[1:],L[1:34:2]),0)
    U,V=lift_dual(b,rem(a,b),L[1:34:2],L[:34:2],Counter(),True)
    P=blank(35,len(T));P[::2]=sq(plus(U,mul(b,T)));P[1::2]=sq(V)
    return P,np.vstack((L,T))

def main():
    check7();fast='--fast' in sys.argv
    rows,p=data();start=0;out={}
    if not fast:cache=np.memmap(R9/'tmp'/'dual35-u16.bin',dtype='<u2',mode='w+',shape=(103078,35))
    for name,n in (('historical',14),('directed',664),('weighted',102400)):
        m=min(256,n) if fast and name=='weighted' else n
        stats=Counter();hh=Hs('all_D_K','dual','all_P')
        for i in range(start,start+m,2048):
            sl=slice(i,min(i+2048,start+m));d=rows[sl,:36].T.astype(np.int32);P=p[sl].T.astype(np.int32)
            want=rows[sl,71:].T.astype(np.int32)
            L=encode(d,P,stats);Y=apply(d,L)
            eq(Y,want);p2,L2=recover(d,Y);eq(p2,P);eq(L2,L)
            for h,u in zip(hh.values(),(np.vstack((d,Y)),L,P)):h.update(canonical_bytes(u))
            if not fast:cache[sl]=L.T
        start+=n
        h=hexes(hh)
        if not fast:
            old=read(R9/'receipts'/'terminal35.json')['VERIFIED']['cohorts'][name]
            assert h['all_D_K']==old['hashes']['all_D_K']
        out[name]=dict(rows=m,stats=dict(stats),hashes=h,failed=0)
        print('VERIFIED',name,m,{k:v for k,v in stats.items() if k.startswith('gap')},flush=True)
    if fast:return
    cache.flush();del cache
    finish9('dual35',dict(cohorts=out,fixture_sha256=digest(R9/'tmp'/'dual35-u16.bin'),
        scope='Reference for the simultaneous Euclidean recurrence with common zero factors and compact output. No s, eta or denominator lift at the interface.'),
        dict(missing=['in-place common solve with jumps and sign corrections','true tape extraction, alignment, long jumps and scan','full gate accounting'],
             full_T=None,full_Q=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
