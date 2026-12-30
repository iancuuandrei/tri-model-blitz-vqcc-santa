# SPDX-License-Identifier: Apache-2.0
"""Full S3 polynomial map at first singular pivots, with dual payloads,
packed K and independent unpacking. Retains the public eight quadratics.
The representation below is algebraic; it is not a physical wire schedule."""
from transpose36 import modified,LAB,ROOT,np,P,read,sha,save,sys
from routes36 import chart,divmod2
from pairs36 import adj,qmul
from archive36 import Counter,hashlib,Path
import coordinate36
M=P.mul
def rem(u,k):
    if len(u)==1:return np.array([u[0],np.zeros_like(u[0])])
    return divmod2(u,k)[0]
def eq(a,b):assert np.array_equal(a,b)
def qr(x,k):
    r,y=divmod2(x,k);assert not np.any(r)
    return y
def ratio(a,b,k):
    u,v=rem(a,k);p,q=rem(b,k)
    z=M(p,p^q)^M(k,M(q,q))
    return np.array([M(M(u,p^q)^M(k,M(v,q)),P.INV[z]), M(M(u,q)^M(v,p),P.INV[z])]),z
def scaled(y,h,n):
    out=np.zeros((n,y.shape[1]),np.int32)
    return adj(out,y,h)
def prod(a,b):
    v=np.zeros((len(a)+len(b)-1,max(a.shape[1],b.shape[1])),np.int32)
    for i,x in enumerate(a):v[i:i+len(b)]^=M(b,x)
    return v
def square(a):
    t=np.zeros((2*len(a)-1,a.shape[1]),np.int32)
    t[::2]=P.SQ[a];return t
def small(a,b,k):
    p,q=a;r,t=b
    return np.array([M(p,r)^M(k,M(q,t)),M(p,t)^M(q,r)^M(q,t)])
def unroll(D,N):
    A=P.SQRT[D[1::2]];G=P.SQRT[D[::2]]
    tau=M(G[-1],P.INV[A[-1]])
    B=(G^M(A,tau))[:-1]
    H=M(P.SQRT[N[-1]],P.INV[A[-1]])
    rows=[P.SQRT[N[0:-1:2]]^M(H,A[:-1]),P.SQRT[N[1::2]]]
    return A,B,G,tau,H,rows
places=chart.places()
def factors():
    tables=[np.ones((1,1),np.int32)]
    for k in reversed(places):tables.append(qmul(tables[-1],k))
    return list(reversed(tables))
polys=factors()
def prefix(A,B,k):
    # k_0 is public, b mod m need not be invertible.
    n=len(B);r,z=ratio(A,B,k);flag=z==0
    remc,C=divmod2(adj(A.copy(),B,r),k)
    assert not np.any(remc[:,~flag])
    if flag.any():
        E0=qr(B[:,flag],k)
        h,den=ratio(A[:,flag],E0,k)
        assert np.all(den),'double zero of B'
        C[:,flag]=qr(adj(A[:,flag].copy(),E0,h),k)
    u,d=ratio(B,C,k)
    assert np.all(d[~flag]),'second ordinary pivot'
    u[:,flag]=0
    E=qr(adj(B.copy(),C,u),k)
    if flag.any():
        u[:,flag]=h
        eq(E[:,flag],E0)
    assert (len(C),len(E))==(n-1,n-2)
    return C,E,r,u,flag
def restore(C,E,r,u,f,k):
    B=qmul(E,k)
    g=u.copy();g[:,f]=0
    adj(B,C,g)
    A=qmul(C,k);adj(A,B,r)
    if f.any():A[:,f]=adj(A[:,f].copy(),E[:,f],u[:,f])
    return A,B
def choose(C,E,f):
    w=C.copy()
    if f.any():
        w[:-1,f]=E[:,f];w[-1,f]=0
    return w
def up(x,y,r,u,h,f,k,Q):
    # X*C+Y*E = Q*Tnext. Q is the product of the not-yet-consumed places.
    U=qmul(x,k);V=qmul(y,k)
    adj(adj(U,y,u),Q,h)
    adj(V,U,r)
    if f.any():
        U[:,f]=qmul(x[:,f],k)
        V[:,f]=adj(adj(V[:,f].copy(),x[:,f],u[:,f]),Q,h[:,f])
    return U,V
def down(U,V,r,u,f,k,Q):
    y=qr(adj(V.copy(),U,r),k) if not f.any() else None
    if y is None:
        y=np.zeros((len(V)-2,V.shape[1]),np.int32)
        y[:,~f]=qr(adj(V[:,~f].copy(),U[:,~f],r[:,~f]),k)
    x=np.zeros((len(U)-2,U.shape[1]),np.int32)
    aux=adj(U.copy(),y,u);h,z=ratio(aux,Q,k)
    assert np.all(z)
    x[:,~f]=qr(adj(aux[:,~f].copy(),Q,h[:,~f]),k)
    if f.any():
        x[:,f]=qr(U[:,f],k)
        aux=adj(V[:,f].copy(),x[:,f],u[:,f])
        h[:,f],zz=ratio(aux,Q,k);assert np.all(zz)
        y[:,f]=qr(adj(aux,Q,h[:,f]),k)
    return x,y,h
def pack(A,G,tau,H,xy):
    (l,u),(s,v)=xy
    even=M(tau,u)^M(polys[0],H)
    even=np.vstack((even,np.zeros((1,even.shape[1]),np.int32)))
    even[:16]^=l;even[1:]^=v
    odd=M(tau,v)^u;odd[:16]^=s
    K=np.empty((35,even.shape[1]),np.int32)
    K[::2]=P.SQ[even];K[1::2]=P.SQ[odd]
    return K
def unpack(D,K,A,G,tau):
    # Recover the two Y's modulo each m using D as the determinant,
    # even when A mod m is zero. Interpolate the remaining 16 coordinates.
    ev=P.SQRT[K[::2]];od=P.SQRT[K[1::2]]
    y=[M(polys[0],od[-1]^M(tau,ev[-1])),M(polys[0],ev[-1])]
    for k in places:
        aa=rem(A,k);bb=rem(G,k);ee=rem(ev,k);oo=rem(od,k)
        x=lambda a:np.array([M(k,a[1]),a[0]^a[1]])
        d=rem(D,k)
        h0=small(aa,small(bb,ee,k)^x(small(aa,oo,k)),k)
        h1=small(aa,small(aa,ee,k)^small(bb,oo,k),k)
        for h,v in zip((h0,h1),y):
            u,z=ratio(h,d,k);assert np.all(z),'singular packed K'
            basis=qr(polys[0],k)
            coef,w=ratio(u^rem(v,k),basis,k);assert np.all(w)
            adj(v,basis,coef)
            eq(rem(v,k),u)
    a,b=y
    Q=ev.copy();Q[1:]^=b;Q[:-1]^=M(tau,a);assert not np.any(Q[-1])
    H=Q[-2].copy();Q[:-1]^=M(polys[0],H)
    Z=od^a^M(tau,b);assert not np.any(Z[-1])
    return H,[(Q[:-2],a),(Z[:-1],b)]
def batch(D,N):
    A,B,G,tau,H,T=unroll(D,N)
    a=A;b=B;frames=[];events=Counter()
    for i,k in enumerate(places):
        c,e,r,u,flag=prefix(a,b,k)
        if flag.any():events[i+1]+=int(flag.sum())
        W=choose(c,e,flag)
        hh=[]
        for j,t in enumerate(T):
            h,den=ratio(t,W,k);assert np.all(den)
            T[j]=qr(adj(t.copy(),W,h),k);hh.append(h)
        frames.append((r,u,flag,hh))
        a,b=c,e
    assert len(b)==1 and b[0].all()
    xy=[(np.empty((0,len(b[0])),np.int32),M(t,P.INV[b]))for t in T]
    for i in reversed(range(8)):
        r,u,f,hh=frames[i];k=places[i]
        xy=[up(x,y,r,u,h,f,k,polys[i+1]) for (x,y),h in zip(xy,hh)]
        a,b=restore(a,b,r,u,f,k)
    eq(a,A);eq(b,B)
    K=pack(A,G,tau,H,xy)
    # Independent 35-coefficient check of the target identity.
    U=prod(square(A),K)
    U[:67]^=prod(square(polys[0]),N)
    dinv=P.INV[D[-1]]
    for j in range(len(U)-1,34,-1):U[j-35:j+1]^=M(D,M(U[j],dinv))
    assert not np.any(U)
    H1,back=unpack(D,K,A,G,tau)
    eq(H,H1)
    for (x,y),(xx,yy) in zip(xy,back):eq(x,xx);eq(y,yy)
    rb=[]
    for i,k in enumerate(places):
        c,e,r,u,f=prefix(a,b,k)
        hh=[]
        for j,(x,y) in enumerate(back):
            l,t,h=down(x,y,r,u,f,k,polys[i+1])
            back[j]=(l,t)
            eq(h,frames[i][-1][j])
            hh.append(h)
        rb.append((r,u,f,hh));a,b=c,e
    T0=[M(y,b)for x,y in back]
    for i in reversed(range(8)):
        r,u,f,hh=rb[i];k=places[i]
        W=choose(a,b,f)
        T0=[adj(qmul(t,k),W,h) for t,h in zip(T0,hh)]
        a,b=restore(a,b,r,u,f,k)
    eq(a,A);eq(b,B)
    new=N.copy()
    new[::2]=P.SQ[np.vstack((T0[0],np.zeros((1,len(H)),np.int32)))^M(A,H1)]
    new[1::2]=P.SQ[T0[1]]
    eq(new,N)
    return K,events
def check():
    tape=np.load(LAB/'free_width_arch_06/tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    top=1024 if '--fast' in sys.argv else 102400
    x=read(ROOT/'tmp/diagnose-e1dee6e5f471-engine-1.json')[0]['sample']
    a=read(ROOT/'tmp/diagnose-008850d0c956-engine-2.json')
    b=read(ROOT/'tmp/diagnose-008850d0c956-engine-4.json')
    ex=np.array([t['sample']['shifted']for t in a+b]+[x['shifted']],np.int32)
    forced=np.array([t['syndromes']for t in read(ROOT/'receipts/forced36.json')['VERIFIED']['witnesses']],np.int32)
    tr=np.array([coordinate36.phi(i,9)for i in range(4096)],dtype=np.int32)
    f=modified();out={};hist=Counter()
    for key,arr in [('observed',ex),('forced',forced),('controls',tape[102400:102414,:70]),('directed',tape[102414:,:70]),('weighted',tape[:top,:70])]:
        v=hashlib.sha256();n=0;bad=Counter()
        for start in range(0,len(arr),2048):
            S=arr[start:start+2048].T.astype(np.int32)
            if key=='weighted':S=tr[S]
            failed,D,N,*_=f(S,first_test=1)
            ix=[i for i,w in enumerate(failed)if not w]
            bad.update(w for w in failed if w)
            assert not P.verify_congruence_batch(S[:,ix],D[:,ix],N[:,ix],P.build_76_tables()['U'])
            K,h=batch(D[:,ix],N[:,ix])
            v.update(K.T.astype('<u2').tobytes());n+=len(ix);hist.update(h)
        out[key]=dict(seen=len(arr),tested=n,blocked=dict(bad),packed_sha=v.hexdigest())
        print('VERIFIED',key,out[key],hist,flush=True)
    return dict(rows=out,transposed=dict(hist),total=sum(q['tested']for q in out.values()),source_sha=sha(Path(__file__)))
if __name__=='__main__':
    data=check()
    save('dual36',data,scope='Polynomial test, including dual data transport, packed map and reversal. No price, physical HMR schedule or handling of double zeros claimed.')
