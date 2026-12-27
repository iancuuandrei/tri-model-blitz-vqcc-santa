"""Independent fixed-width serial data (not a gate simulator). Run beside *json."""
from math import isqrt, pi, log2
from pathlib import Path
import numpy as np, json, psutil
from collections import Counter
ROOT=Path(__file__).parent
N=3133452
def wr(x,b):return ((x+(1<<(b-1)))&((1<<b)-1))-(1<<(b-1))
def undo(s,nxt,b,add):
    # sign s in 0,1 here is a negativity bit
    return (nxt+add)&((1<<(b-1))-1) | (-s<<(b-1))
def ho(i,b):
    # Return nearest correction with prescribed low parity, no floating point.
    pm=(i<<b)+(1<<(b-1));K=3<<25
    den=3*(1<<48)-2*(pm<<24)+pm*pm
    num=3*(K<<24)**2
    fl=isqrt(num//den)
    e=i&1
    t=fl-K-2*pm+2-e
    assert num!=fl*fl*den or t%2==0
    return e+2*((t+1)//2)
def crtrial(d,z,j,m,e,F,f):
    # High digits explicitly reconstructed from stored signs. z is offset code.
    l=9-m+e+F
    h=9-m
    u=l-1-j
    pre=(z>>(u+2))
    ctr=((d-(1<<e))<<(F+h))+((pre*2+1)<<(u+1))
    sgn=2*((z>>(u+1))&1)-1
    v=2*ctr+(sgn<<u)
    t=2*F-f-u
    return sgn*((v+(1<<(t-1)))>>t) if t>0 else sgn*(v<<(-t))
def crundo(d,z,m,F,f,e):
    # Reconstruct the f measured bits from the quotient alone and undo.
    l=9-m+e+F
    zw=z+(1<<l)
    b0=22-m+f+e+1
    assert b0-l-1==f
    low=0
    for j in range(l):low-=crtrial(d,zw,j,m,e,F,f)
    r=(low&((1<<f)-1))-(((~zw)&1)<<f)
    for j in range(l-1,-1,-1):
        a=crtrial(d,zw,j,m,e,F,f)
        old=r; r=undo((~zw>>(l-j))&1,r,b0-j,a)
        assert np.all(wr(r-a,b0-j-1)==old) # width explicit
    assert np.all((r&((1<<f)-1))==0)
    return r>>f
def tail(d,j,neg,s1,kind):
    if j==1:return neg
    if j==2:return 1-neg
    a=d>>(j-1)&1
    if kind=='main':return a
    return np.where(neg==s1,a,d>>(j-2)&1)
def take(d,t,f,neg,s1,kind):
    j=-f-t
    u=(d<<-j) if j<=0 else ((d>>j)+tail(d,j,neg,s1,kind))
    return (1-2*neg)*u
def rows(d,b,a,t,sh,f,init,kind):
    r=(a<<f)+init
    ns=0;ys=0;s1=None
    for step in range(t,-sh-1,-1):
        neg=(r<0).astype(np.int64)
        if step==-f-1:s1=neg
        ns=2*ns+neg
        r=wr(r-take(d,step,f,neg,s1,kind),b-1)
        b-=1
        ys=ys*2+(r>=0)
    return ys,r,ns,b
def back(d,b,ns,last,t,sh,f,kind,init=0):
    def neg(k):return (ns>>(k+sh))&1
    s1=neg(-f-1)
    if kind=='div2':
        assert b-1==f
        # reconstruct all discarded low bits, conditioned on retained signs.
        v=init
        for i in range(-1,-sh-1,-1):v-=take(d,i,f,neg(i),s1,kind)
        assert np.all(((v^last)&((1<<f)-1))==0)
        last=(v&((1<<f)-1))-((last<0).astype(np.int64)<<f)
    for i in range(-sh,t+1):
        b+=1
        last=undo(neg(i),last,b,take(d,i,f,neg(i),s1,kind))
    assert np.all(((last-init)&((1<<f)-1))==0)
    return (last-init)>>f
def run(name):
    data=json.loads((ROOT/(name+'.json')).read_text());kw=data['kw']
    m=kw['m'];e=kw.get('e',2);F=kw['F'];f=kw['f'];f2=kw['f2'];f3=kw['f3'];cut=kw['cut']
    assert (F,f,f3,kw['r2'],kw['r3'])==(13,5,1,1,4)
    h=9-m;Z=h+e+F+1;top=Z-1-m-2;sh=24-F-h
    psize=top+sh+2
    s=14 if m==6 else 12
    b_main=s+m+3+f3;L=s+m
    K=3<<25
    Htable=np.array([ho(i,cut) for i in range(-(1<<(psize-cut-1)),1<<(psize-cut-1))],np.int64)
    M0=1<<(psize-cut-1)
    angles=np.array(data['angles'],np.uint64)
    counts=Counter()
    st=[np.zeros(1<<(11+l),np.int8) for l in range(6)]
    used=set()
    for lo in range(1,N+1,32768):
        x=np.arange(lo,min(lo+32768,N+1),dtype=np.int64)
        k=np.zeros_like(x);n=x.copy()
        for i in range(10):
            g=(n<2**20).astype(np.int64);n<<=2*g;k+=g
        # restoring root, high to low
        q=np.full_like(x,1<<m)
        for i in range(m-1,-1,-1):
            t=q+(1<<i);q=np.where((t*t<<(2*h+2))<=n,t,q)
        d=2*q+1
        if 'split' in kw:d=np.where(q<kw['split'],d,2*(q&~1)+2)
        a=d<<h
        D=n-a*a
        # The stored Z is recomputed by a centered restoring decision tree.
        prec=h+e+F
        code=np.zeros_like(x)
        ctr=a<<F
        R=(3*D)<<f
        for j in range(prec):
            z=np.where(R>=0,1,-1)
            code=(code<<1)+(z>0)
            nxt=ctr+(z<<(prec-1-j))
            mag=(np.abs(nxt*nxt-ctr*ctr)+(1<<(2*F-f-1)))>>(2*F-f)
            R-=z*mag
            assert np.all(wr(R,22-m+f+e-j)==R)
            ctr=nxt
        Zval=(code<<1)+(R>=0)-(1<<prec)
        neg=(~Zval<0).astype(np.int64)
        init=1<<(f2-1)
        yy,r,ns,b=rows(d,top+m+4+f2,~Zval,top,sh,f2,init,'div2')
        p=yy-(neg<<(psize-1))
        assert np.all((~ns&((1<<(psize-2))-1))==(p>>1&((1<<(psize-2))-1)))
        A=p>>cut;used.update(np.unique(A).tolist())
        U=2*p+Htable[A+M0]
        M=(K+((d<<s)>>1))//(d<<s)
        r0=K+U-M*(d<<s)
        assert np.all(abs(r0)<(d<<s))
        low,rend,ss,bm=rows(d,b_main,r0,s-1,m,f3,0,'main')
        sig=(r0<0).astype(np.int64)
        y=((M-sig)<<L)+low
        assert np.all(ss>> (L-1) ==sig)
        g=low>>(L-2)
        assert np.all(sig==(((2*g-3+8*M)*(d<<s))>8*K))
        counts['max_U_over_D']=max(counts['max_U_over_D'],float((abs(U)/(d<<s)).max()))
        assert np.all((~ss&((1<<(L-1))-1))==(y>>1&((1<<(L-1))-1)))
        for j,stj in enumerate(st):
            key=(d<<j)+(low>>(L-j))
            np.bitwise_or.at(stj,key,(1<<sig).astype(np.int8))
        # integer phase check of all 36 per-bit angles
        w=y<<k
        theta=np.zeros_like(w,dtype=np.uint64)
        for j,ang in enumerate(angles):theta+=((w>>j)&1).astype(np.uint64)*ang
        assert np.all(w>>36==0)
        rs=[isqrt((1<<130)//t) for t in x.tolist()]
        target=np.array([((i+1)>>1)%2**64 for i in rs],np.uint64)
        tol=np.array([i>>25 for i in rs],np.int64)
        usederr=np.abs((theta-target).view(np.int64));sl=tol-usederr
        if sl.min()<counts.get('margin',2**64):
            counts['margin']=int(sl.min());counts['margin_x']=int(x[sl.argmin()])
        if (usederr/tol).max()>counts['ratio']:
            counts['ratio']=float((usederr/tol).max());counts['worst_x']=int(x[(usederr/tol).argmax()])
        counts['bad']+=int((sl<0).sum())
        # Now descend from retained symbols. ss includes sig, restored by decoder.
        assert np.all(back(d,bm,ss,rend,s-1,m,f3,'main')==r0)
        u=r0-K+M*(d<<s)
        parity=u&1
        B=1<<(cut+1)
        aa=parity+2*((u-parity*B+128)//(2*B))
        assert np.all(aa==A)
        pp=(u-Htable[aa+M0])>>1
        assert np.all(pp==p)
        nsign=((pp<0).astype(np.int64)<<(psize-2))|((~pp>>1)&((1<<(psize-2))-1))
        z0=~back(d,b,nsign,r,top,sh,f2,'div2',init)
        assert np.all(z0==Zval)
        DD=crundo(d,z0,m,F,f,e)
        assert np.all(DD==3*D)
        assert np.all((((d<<h)**2+DD//3)>>(2*k))==x)
        counts['n']+=len(x)
    if N==3133452:
        for key in ('n','margin','margin_x','ratio','worst_x','bad'):assert counts[key]==data['fit'][key],key
    conf=[int(np.sum(t==3)) for t in st]
    assert conf[-1]==0
    res=dict(counts=counts,widths=dict(cr=Z+f,z=Z,div2=psize+f2,p=psize,main=b_main,end_remainder=bm-1,ylow=L),
        prefix_sign_conflicts=conf,holimbs=len(used),ho_range=[int(min(Htable[i+M0] for i in used)),int(max(Htable[i+M0] for i in used))],
        peak_ws=psutil.Process().memory_info().peak_wset)
    print(name,res,flush=True)
    return res
if __name__=='__main__':
    out={n:run(n) for n in ('f13','f13mix','narrow7')}
    (ROOT/'replay.json').write_text(json.dumps(out,indent=2)+'\n')