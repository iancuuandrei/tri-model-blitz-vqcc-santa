"""Inverse intervals. Every comparison uses an integer threshold.
The square root in encode() is a fast test oracle for the same decisions.
The actual recurrence uses threshold() and the sign of a shrinking remainder.
"""
from finish import *
from budget import word,rank,pack
from narrow import M6
import finish as engine
from math import isqrt
def encode(n,q,m):
    c=(2*q+1)<<(9-m)
    t=(c*c/np.sqrt(n)-c)*32768
    D=np.ceil(t).astype(np.int64)-1
    # Certify each candidate with a rounded threshold whose tie is handled by
    # exact integer arithmetic. See domain proof in check_boundaries.
    for i in np.flatnonzero(abs(t-np.rint(t))<1e-5):
        h=int(round(t[i]));ci=int(c[i]);ni=int(n[i])
        D[i]=h-int((h+(ci<<15))**2*ni>=(ci**4<<30))
    return D
def threshold(c,a):
    # ceil(c^4 * 2^30 / ((c << 15) - a)^2)
    raw=c.astype(float)**4*2.**30/((c<<15)-a).astype(float)**2
    y=np.ceil(raw).astype(np.int64)
    for i in np.flatnonzero(abs(raw-np.rint(raw))<1.e-6):
        base=int(c[i]);d=((base<<15)-int(a[i]))**2
        y[i]=((base**4<<30)+d-1)//d
    return y
def inputs(x,m):
    k=np.maximum(0,(21-np.floor(np.log2(x)).astype(np.int64))//2)
    n=x<<(2*k)
    for i,r in enumerate(SMALL_N,1):
        n[x==i]=r;k[x==i]=8
    q=np.sqrt(n).astype(np.int64)>>(10-m)
    return n,q,k
def use(m,bit):
    def raw_m(n,q,k,D,low):
        z,P=M6.div2_alpha1(q,D,m,24-m,1,25-m)
        if bit==-1 and m==7:return adjusted(q,2*P,k)[0]
        return M6.main_m(q,2*P+bit,m)[0]
    def make_full_m(cfg,low,fn):
        F=here/('w%d_%d.npz'%(m,bit))
        if F.exists():
            cache=np.load(F)
            return cache['W'],cache['D0']
        W=np.empty(N,np.int64); hits=0;bad=0;ex=0;d0=1<<50;d1=0
        for i in range(0,N,65536):
            x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
            n,q,k=inputs(x,m);c=(2*q+1)<<(9-m)
            D=encode(n,q,m)
            if i==0:D0=D[:63].copy()
            # Adjacent decisions bracket the exact integer input.
            assert np.all(threshold(c,-D-1)<=n)
            assert np.all(threshold(c,-D)>n)
            assert np.all((q<<(10-m))**2<=n)and np.all(n<((q+1)<<(10-m))**2)
            y=raw_m(n,q,k,D,low)
            hits+=int(((y<1<<25)|(y>=1<<26)).sum())
            ex+=int(((D<-(1<<(24-m)))|(D>=(1<<(24-m)))).sum())
            d0=min(d0,int(D.min()));d1=max(d1,int(D.max()))
            W[i:i+len(x)]=observable(y,k)
        np.savez(F,W=W,D0=D0,raw_y_out_of_range=hits,extended=ex,dmin=d0,dmax=d1)
        return W,D0
    engine.data=lambda x:inputs(x,m)
    engine.raw=raw_m
    engine.make_full=make_full_m
def census(m):
    # All data here are integer N. No fractional low remainder is allocated.
    x=np.unique(np.r_[np.arange(1,257),np.arange(1<<20,(1<<20)+256),np.random.default_rng(11611).integers(1,N+1,32768)])
    n,q,k=inputs(x,m);c=(2*q+1)<<(9-m)
    a=np.zeros_like(n)
    r=n-c*c
    d=encode(n,q,m)
    fixed=[(1<<len(x))-1]+word(q,m)+word(k,4)+[pack(k==9)]
    start=fixed+word(r,22-m)
    finish=fixed+word(d,26-m)
    path=start+finish
    terms=[];rows=[]
    sgn=[]
    for j in range(25-m):
        minus=(r<0).astype(np.int64)
        w=1<<(24-m-j)
        nex=a+(1-2*minus)*w
        old=r;r=n-threshold(c,nex)
        T=np.abs(old-r)
        a=nex
        width=int(max(r.max(),-(r.min()+1))).bit_length()+1
        tw=int(T.max()).bit_length()
        sgn.append(pack(minus))
        path+=word(r,width)+[sgn[-1]]
        terms+=word(T,tw)
        rows.append(dict(j=j,width=width,operand_bits=tw,physical_signed_labels=m+4+j+1+width,
                       rank=rank(path),with_operand=rank(path+terms)))
    assert np.all((r==0)|(r==-1))
    assert np.array_equal(-a-(r>=0),d)
    def bound(z):return 2*rank(z)-rank(start)-rank(finish)
    out=dict(m=m,sample=len(x),rounds=len(rows),peak_labels=max(r['physical_signed_labels'] for r in rows),
             rank_start=rank(start),rank_finish=rank(finish),residue_bound=bound(path),with_operands=bound(path+terms),rows=rows)
    (here/f'int_rank{m}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(m,'census',out['peak_labels'],out['residue_bound'],out['with_operands'],flush=True)
if __name__=='__main__':
    for m in [5,6,7]:census(m)
    for m,bit in [(5,0),(6,0),(7,-1)]:
        use(m,bit)
        engine.finish(dict(m=m,bit=bit),name='int%d'%m)

