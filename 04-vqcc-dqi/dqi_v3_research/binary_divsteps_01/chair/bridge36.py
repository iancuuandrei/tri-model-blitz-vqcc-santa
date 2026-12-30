# SPDX-License-Identifier: Apache-2.0
"""Exact polynomial bridge across the other two S3 zero patterns.
Directed controls drawn from the coefficient space, not the shot law."""
from forced36 import M,invpoly,plus,times,div,c,sha,Path,save,sys,random
def mod(a,b):return M.trim(M.pmod(a,b))
def quo(a,b):return M.trim(M.pdivmod(a,b)[0])
def eq(a,b):assert M.trim(a)==M.trim(b)
def prod(xs):
    y=[1]
    for x in xs:y=times(x,y)
    return y
def ratio(a,b,m):return mod(times(a,invpoly(b,m)),m)
def solve(A,B,T,Q):
    # Independent reference, A of full grade. The bridge itself is
    # tested without assuming a gate cost for this smaller solve.
    V=times(T,Q);Y=ratio(V,B,A);X=div(plus(V,times(B,Y)),A)
    assert len(X)<len(A)-1 and len(Y)<len(A)
    return X,Y
def test(A,B,T,places,mode):
    n=len(A)-1
    m=places[0];Q=prod(places)
    if mode=='C':
        r=ratio(A,B,m)
        F=div(plus(A,times(r,B)),times(m,m))
        U=B
        skip=1
    else:
        F=div(B,times(m,m));U=A
        skip=2;r=[]
    H=prod(places[1:skip+1]);R=prod(places[skip+1:])
    # Require F to be a unit at the borrowed places.
    s=ratio(U,F,H)
    L=div(plus(U,times(F,s)),H)
    d=n-skip-2
    assert len(L)==d+1 and len(F)<=d and len(R)==d-skip
    h=ratio(T,U,m)
    W=div(plus(T,times(U,h)),m)
    t,V=M.pdivmod(W,L)
    assert len(t)<=2*skip and len(V)<=d
    u,v=solve(L,F,V,R)
    a=plus(u,times(R,t))
    b=plus(times(H,v),times(s,a))
    j=times(m,plus(times(m,a),times(times(H,R),h)))
    X,Y=(b,plus(j,times(r,b))) if mode=='C' else (j,b)
    assert len(X)<=n-1 and len(Y)<=n
    eq(plus(times(X,A),times(Y,B)),times(Q,T))
    xx,yy=solve(A,B,T,Q);eq(X,xx);eq(Y,yy)
    # Reverse from X,Y and the pivot frame. Check each local word
    # separately. Only the small child result needs its own inverse.
    k,l=(plus(Y,times(r,X)),X)if mode=='C' else (X,Y)
    j=div(k,m)
    hp=ratio(j,times(H,R),m)
    up=div(plus(j,times(times(H,R),hp)),m)
    vp=div(plus(l,times(s,up)),H)
    tp=quo(plus(times(L,up),times(F,vp)),times(L,R))
    child_x=plus(up,times(R,tp))
    eq(h,hp);eq(a,up);eq(u,child_x);eq(v,vp);eq(t,tp)
    Wp=plus(times(L,tp),div(plus(times(L,child_x),times(F,vp)),R))
    eq(plus(times(m,Wp),times(U,hp)),T)
    return d
def main():
    rng=random.Random(243637)
    samples=2 if '--fast' in sys.argv else 64
    p=[[a,1,1]for a in c.places()]
    def poly(k):
        assert k>=0
        return [rng.randrange(4096) for i in range(k)]+[rng.randrange(1,4096)]
    rows=[]
    for mode in ('C','B2'):
        for i in range(7 if mode=='C' else 6):
            n=17-2*i;m=p[i]
            passed=0
            for _ in range(samples):
                if mode=='C':
                    F=poly(n-4);B=poly(n-1);r=poly(1)
                    A=plus(times(m,times(m,F)),times(r,B))
                    assert len(A)==n+1
                else:
                    A=poly(n);B=times(m,times(m,poly(n-5)))
                for t in (poly(n-1),poly(n-2)):
                    d=test(A,B,t,p[i:],mode)
                    passed+=1
            rows.append(dict(mode=mode,level=i+1,n=n,d=d,payloads=passed))
    print('VERIFIED',len(rows),sum(r['payloads'] for r in rows),flush=True)
    return dict(rows=rows,tested=sum(r['payloads']for r in rows),source=sha(Path(__file__)))
if __name__=='__main__':
    data=main()
    save('bridge36',data,scope='Directed coefficient-space identities. Single second-pivot singularity through level 7 or a double B zero through level 6. Requires the next places to be units and both child and parent of full leading degree. No gate or sampling claim.')
