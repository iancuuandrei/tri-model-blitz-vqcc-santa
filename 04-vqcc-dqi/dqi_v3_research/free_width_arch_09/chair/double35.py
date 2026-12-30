# SPDX-License-Identifier: Apache-2.0
"""Paired raw quotients and one fixed 35-clock layout.
A physical state with no class flag or input support. Only word arithmetic here.
"""
from stieltjes import *
from transfer import transfer

def paired(s,stats):
    M,N=s.shape
    p=s.copy();w=np.zeros_like(p)
    t=np.zeros_like(s);off=np.zeros(N,np.int32)
    for n in range(0,M,2):
        ids=np.flatnonzero(off==n)
        if not len(ids):continue
        L=M-n
        for ell,ss in groups(first(p[:L,ids])):
            ix=ids[ss]
            if ell==L:continue
            k=ell+2;h=2*ell+2
            assert h<=L
            a=p[:L,ix];b=a[ell:h]
            d=recip(b) if ell else np.vstack((I[b[0]],mul(b[1],sq(I[b[0]]))))
            t[n+ell:n+h,ix]=d
            y=mul(sq(d[0]),a)
            for i,c in enumerate(d[1:],1):y[2*i:]^=mul(a[:L-2*i],sq(c))
            y[ell:h]^=d;assert not y[:h].any()
            p[:L-h,ix]=y[h:]^w[:L-h,ix];w[:L-h,ix]=a[:L-h]
            off[ix]+=h
            stats['jump_'+str(ell+1)]+=len(ix)
    return t,off//2

def normal(t):
    M,N=t.shape
    A=blank(36,N);B=blank(35,N);A[0]=1
    off=np.zeros(N,np.int32)
    good=np.ones(N,bool);jumps=np.zeros(N,np.int32)
    for n in range(0,M,2):
        ids=np.flatnonzero(off==n)
        if not len(ids):continue
        m=n//2
        for l,sl in groups(first(t[n:,ids])):
            ix=ids[sl];h=l+1
            if l==M-n:continue
            assert n+2*h<=M
            if l>1:good[ix]=False
            if l==1:jumps[ix]+=1
            u=A[:m+1,ix];v=B[:m,ix]
            d=t[n+l:n+2*h,ix]
            y=prod(u,d)
            if m:y[h+1:]^=v
            A[:m+h+1,ix]=y;B[:m+h,ix]=sh(u,l)
            off[ix]=n+2*h
    return A,B,off//2,good,jumps

def recover_from_pair(A,B,degrees):
    # Independent triangular reconstruction of all moments. Start with the
    # final denominator pair, no seed from the quotient or residual history.
    off=degrees.copy();N=len(off);S=blank(70,N);T=blank(70,N)
    for k in range(35,0,-1):
        ids=np.flatnonzero(off==k)
        if not len(ids):continue
        for ell,sel in groups(first(B[:k,ids])):
            h=ell+1;ix=ids[sel];m=k-h
            assert m>=0
            x=B[ell:k,ix];y=A[:k+1,ix]
            d=ag.solve(y[:h+1],x,h+1)
            assert d[0].all()
            T[2*m+ell:2*k,ix]=d
            z=y^prod(x,d);assert not z[:h+1].any()
            A[:m+1,ix]=x;B[:m,ix]=z[h+1:];off[ix]=m
    assert (A[0]==1).all() and not off.any()
    for m in range(35):
        n=2*m;ids=np.flatnonzero(off==m)
        if not len(ids):continue
        for ell,sl in groups(first(T[n:,ids])):
            ix=ids[sl];h=ell+1
            stop=(ell==70-n);r=70-n if stop else 2*h
            a=A[:m+1,ix]
            c=sq(a);d0=I[c[0]];assert d0.all()
            p=blank(r,len(ix))
            if not stop:
                d=T[n+ell:n+r,ix];p[ell:]=recip(d)
            for j in range(r):
                i=n+j
                if m:p[j]^=plus1(mul(c[1:],S[i-2::-2][:m,ix]),0)
                S[i,ix]=mul(p[j],d0)
            if not stop:
                new=prod(a,d)
                if m:new[h+1:]^=B[:m,ix]
                B[:m+h,ix]=sh(a,ell);A[:m+h+1,ix]=new
                off[ix]=m+h
    eq(off,degrees)
    return T,S

def expose(A,B,degrees):
    # Normalized outputs use precisely the same contract as lookahead.
    out=blank(71,len(degrees))
    for k,ix in groups(degrees):
        D,E=A[:k+1,ix][::-1],B[:k,ix][::-1]
        assert D[0].all()
        out[:k+1,ix]=mul(D,I[D[0]])
        if k:out[36:36+k,ix]=psi(D,E)
    return out

def layout(k):
    u=[0];v=[]
    for i in range(k):
        u,v=[2*i+1,2*i+2]+v,u
    return u,v

def target(A,B,degree):
    y=blank(71,len(degree))
    x,z=layout(35)
    for m,ix in groups(degree):
        a,b=A[:m+1,ix],B[:m,ix].copy()
        if m==35:
            # At the very end the carried tag remains physically present.
            b[1:]^=np.where(b[0]==0,a[2:],0)
        for k in range(m,35):
            a,b=sh(b,2),a
        rows=np.vstack((a,b))
        g=y[:,ix].copy();g[x+z]=rows;y[:,ix]=g
    return y

def one(z,m,back):
    # a,b are the two cells of the current pair. The third and fourth
    # are used exclusively for a zero-leading jump, possible only at m<34.
    x,y=layout(m);A=z[x];B=z[y]
    L=2*m+1
    a,b=z[L],z[L+1]
    c,d=(z[L+2],z[L+3]) if m<34 else (np.zeros_like(a),np.zeros_like(a))
    active=(A[0]!=0)
    j=(a==0)&((c if back else b)!=0)
    # Both tests are in the physical wire chart on the appropriate side.
    assert not (j&~active).any()
    mid=(~active)&(a!=0)
    U=cut(A,3);q=U[0];inv0=I[q]
    if back:
        l=mul(np.where(j,c,a),inv0)
        r=mul(np.where(j,d,b)^mul(l,U[1]),inv0)
        w=mul(b^mul(l,U[2])^mul(r,U[1]),inv0)^1
        a[active]=np.where(j,0,l)[active];b[active]=np.where(j,l,r)[active]
        c[j]=r[j];d[j]=w[j]
    alpha=np.where(active,np.where(j,b,a),0)
    beta=np.where(active,np.where(j,c,b),0)
    gamma=np.where(j,d^1,0)
    tri=np.vstack((np.where(j,alpha,0),np.where(j,beta,alpha),np.where(j,gamma,beta)^mid))
    if m:
        adjust=prod(tri,A[1:])[2:]
        if not back:
            tilt=active&(B[0]==0)
            if m>=2:B[1:]^=np.where(tilt,A[2:],0)
        B^=adjust
        if back:
            tilt=active&(B[0]==0)
            if m>=2:B[1:]^=np.where(tilt,A[2:],0)
        z[y]=B
    if not back:
        t=mul(alpha,q);u=mul(alpha,U[1])^mul(beta,q)
        v=mul(alpha,U[2])^mul(beta,U[1])^mul(gamma,q)
        a[active]=np.where(j,0,t)[active];b[active]=np.where(j,v,u)[active]
        c[j]=t[j];d[j]=u[j]
    return np.vstack((j,mid,active))

def wire_test(t,a,b,m):
    src=np.vstack((homogeneous(len(m)),t));y=src.copy()
    counts=Counter()
    for i in range(35):
        j,mid,en=one(y,i,False);counts['first']+=pop(j);counts['second']+=pop(mid)
    goal=target(a,b,m)
    eq(y,goal)
    for i in range(34,-1,-1):one(y,i,True)
    eq(y,src)
    return goal,counts

def main():
    check7();q='--fast' in sys.argv
    out={}
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if q and name=='weighted':src=src[-256:]
        hashes=Hs('normalized_terminal','moments','quotients','supported_tape','boundary')
        stats=Counter();N=0;events=Counter()
        for pos,s in pieces(src,4096):
            t,m=paired(s[:70],stats)
            a,b,k,ok,j=normal(t)
            eq(k,m)
            out0=expose(a,b,m)
            t2,s2=recover_from_pair(a.copy(),b.copy(),m.copy())
            eq(t2,t);eq(s2,s[:70])
            raw=t[:,ok];N+=pop(ok)
            y,c=wire_test(raw,a[:,ok],b[:,ok],m[ok])
            assert c['first']==c['second']==j[ok].sum()
            events.update(c)
            if q:
                s1,off=transfer(s[:70],Counter());eq(off,2*m)
                orig,_=build(s1);eq(orig,out0)
            for hh,v in zip(hashes.values(),(out0,s2,t,raw,y)):hh.update(canonical_bytes(v))
        v=hexes(hashes)
        if not q:
            for k in ('normalized_terminal','moments'):
                assert v[k]==read(R9/'receipts'/'stieltjes.json')['VERIFIED']['cohorts'][name]['hashes'][k]
        print('VERIFIED',name,len(src),N,dict(events),v['quotients'],flush=True)
        out[name]=dict(rows=len(src),supported=N,other=len(src)-N,events=dict(events),stats=dict(stats),hashes=v,failed=0)
    finish9('double35',dict(cohorts=out,
             scope='Paired word reconstruction for all degrees, uniform fixed schedule restricted to jumps up to two.'),
             dict(missing=['extraction of paired tape','gaps of length three or greater on wires','terminal scan and gates','physical accounting'],
             gate_T=None,peak_Q=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
