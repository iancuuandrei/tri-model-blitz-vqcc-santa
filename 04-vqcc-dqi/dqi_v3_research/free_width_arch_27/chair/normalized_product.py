# SPDX-License-Identifier: Apache-2.0
"""Unit diagonal in the lower half via reciprocal t-polynomials.
The scale occupies the leading pair. The center is stored as one base-field word.
Only active states are normalized. Padding and recovery use the R16 convention.
"""
from product import *
from functools import cache
C=P.m
times,square,inv,rev=C.times,C.square,C.reciprocal,C.rev
def one(n):
    v=zero(2,n);v[0]=1;return v
def unit_product(x,f,divide):
    if not len(x):return
    eq(f[0],one(f.shape[-1]))
    for j in (range(len(x)) if divide else range(len(x)-1,-1,-1)):
        k=min(len(x)-1-j,len(f)-1)
        if k:x[j+1:j+1+k]^=times(f[1:1+k],x[j])
def frobenius(x,f,offset,first,asc):
    # No diagonal product. Each read index precedes its targets.
    R=(len(x)-offset+1)//2
    for i in (range(R) if asc else range(R-1,-1,-1)):
        j=offset+2*i
        a=max(first-j,0);b=min(len(f),len(x)-j)
        if a<b:
            assert j+a>i
            x[j+a:j+b]^=times(f[a:b],square(x[i]))
def high_t(y,d,k):
    src=square(y[:k])
    for i,v in enumerate(d):
        m=max(0,(k-i+1)//2);tail=y[i+2*m::2]
        if len(tail):tail^=times(v,src[m:m+len(tail)])
def rinv(x):
    y=zero(*x.shape);y[0]=inv(x[0])
    for t in range(1,len(x)):
        y[t]=times(y[0],np.bitwise_xor.reduce(times(x[1:t+1],y[t-1::-1]),axis=0))
    return y
def encode(a,f,g):
    i=len(g);n=len(a[0])
    eq(f[0],one(n));assert len(f)==i+1
    if not i:
        eq(a,one(n));return a[:1].copy()
    c=times(g[i//2],inv(a)) if i%2 else times(a,f[i//2])
    assert not c[1].any()
    z=np.vstack((a,f[1:(i+1)//2].reshape(-1,n),g[:i//2].reshape(-1,n),c[:1]))
    assert len(z)==2*i+1
    return z
def decode(z):
    i=len(z)//2;n=z.shape[-1]
    f=zero(i+1,2,n);f[0]=one(n)
    g=zero(i,2,n)
    if i==0:
        eq(z,f[0,:1]);return f[0],f,g
    a=z[:2];ia=inv(a);rho=times(ia,rev(a))
    l=(i+1)//2;r=i//2
    f[1:l]=z[2:2*l].reshape(l-1,2,n)
    g[:r]=z[2*l:2*l+2*r].reshape(r,2,n)
    f[-l:]=times(rho,rev(f[:l][::-1]))
    if r:g[-r:]=times(rev(rho),rev(g[:r][::-1]))
    if i%2:g[r]=mul(a,z[-1])
    else:f[r]=mul(ia,z[-1])
    return a,f,g
def whole(x,scale):
    rho=times(rev(scale),inv(scale))
    return np.concatenate((x,times(square(rev(rho)),rev(x[::-1]))))
def add_mul(f,d,g,e):
    y=C.prod(d,f) if len(d)<len(f) else C.prod(f,d)
    if len(g):y[e+1:e+1+len(g)]^=g
    return y
def step_t(z,y,e):
    a,f,g=decode(z);k=(len(y)+1)//2;r=e+1
    assert k>=r
    unit_product(y[:k],f,False)
    frobenius(y[:k],g,r,r,True)
    lo=y[:r].copy()
    unit_product(lo,f,False)
    d=whole(rinv(lo),a);b=d[0]
    an=times(b,inv(a))
    fn=times(inv(b),add_mul(f,d,g,e))
    gn=zero(len(fn)-1,2,y.shape[-1]);gn[e:e+len(f)]=times(b,f)
    out=encode(an,fn,gn)
    high_t(y,d,k)
    frobenius(y[:k],times(b,fn),0,r,False)
    unit_product(y[r:k],f,True)
    return out,y[r:]
def undo_t(z,y,e):
    an,fn,gn=decode(z);b=gn[e];a=times(b,inv(an))
    r=e+1;n=len(y[0,0]) if len(y) else len(an[0])
    p=len(gn)-(2*e+1)
    f=times(inv(b),gn[e:e+p+1])
    assert not gn[e+p+1:].any()
    D=times(b,fn)
    lo=D[:r].copy();unit_product(lo,f,True)
    d=whole(lo,a)
    g=add_mul(f,d,zero(0,2,n),e)^D
    assert not g[:r].any() and not g[r+p:].any()
    g=g[r:r+p]
    old=encode(a,f,g)
    w=zero(len(y)+r,2,n)
    w[r:]=y;w[:r]=rinv(D[:r]);k=(len(w)+1)//2
    unit_product(w[r:k],f,False)
    frobenius(w[:k],D,0,r,True)
    high_t(w,d,k)
    frobenius(w[:k],g,r,r,False)
    unit_product(w[:k],f,True)
    return old,w
def ordinary(f):
    n=f.shape[-1];size=len(f)
    if not size:return zero(0,n)
    eq(rev(f[::-1]),f)
    a=(size+1)//2
    c=C.linear(C.chart(a,size-1)[1],f[:a].reshape(2*a,n))
    result=B.from_q(c);assert not result[size:].any()
    return result[:size]
def conjugate(f):
    n=f.shape[-1];size=len(f)
    if not size:return zero(0,2,n)
    h=zero(2*size,n);h[:size]=f
    t=C.linear(C.chart(size,size-1)[0],B.by_q(h)).reshape(size,2,n)
    eq(t,rev(t[::-1]));return t
def to_dp(z):
    a,f,g=decode(z)
    return ordinary(times(a,f)),ordinary(times(inv(a),g))
def from_dp(f,g):
    f=conjugate(f);g=conjugate(g)
    a=f[0].copy()
    return encode(a,times(inv(a),f),times(a,g))
def go(x):
    n=x.shape[-1];z=zero(71,n);z[0]=1
    y=x.copy();clock=zero(n);stats=Counter()
    for i in range(35):
        loc=np.flatnonzero(clock==i);L=35-i
        if not len(loc):continue
        for e,w in part(order(y[:L,:,loc])):
            ids=loc[w];stats[f'{i}/{e}']+=len(ids)
            if e==L:continue
            h=2*e+1;assert h<=L
            a,b=step_t(z[:2*i+1,ids],y[e:L,:,ids],e)
            assert len(a)+2*len(b)==71
            y[:,:,ids]=0;y[:L-h,:,ids]=b
            z[:len(a),ids]=a;clock[ids]+=h
    assert not y.any()
    d=zero(36,n);g=zero(35,n)
    for i,ids in part(clock):
        f,b=to_dp(z[:2*i+1,ids])
        d[35-i:,ids]=f;g[35-i:,ids]=b
    return d,g,stats
def back(d,g):
    n=d.shape[-1]
    pos=35-j.first(d);z=zero(71,n);y=zero(35,2,n);stats=Counter()
    for i,ids in part(pos):
        z[:2*i+1,ids]=from_dp(d[35-i:,ids],g[35-i:,ids])
        if i<35:stats[f'{i}/{35-i}']+=len(ids)
    for i in range(35,0,-1):
        loc=np.flatnonzero(pos==i)
        if not len(loc):continue
        # Determine e from the encoded pair, with no supplied branch history.
        a,f,b=decode(z[:2*i+1,loc])
        for e,w in part(order(b)):
            idx=loc[w];h=2*e+1;m=i-h
            assert m>=0
            stats[f'{m}/{e}']+=len(idx)
            u,v=undo_t(z[:2*i+1,idx],y[:35-i,:,idx],e)
            assert len(u)+2*(len(v)+e)==71 and v[0].any(0).all()
            z[:,idx]=0;z[:len(u),idx]=u
            y[:,:,idx]=0;y[e:35-m,:,idx]=v
            pos[idx]=m
    z[0]^=1
    assert not z.any() and not pos.any()
    return y,stats
def main():
    q='--fast' in sys.argv
    ref=json.loads((ROOT27/'receipts'/'product.json').read_text('utf-8-sig'))['VERIFIED']
    lin,unlin=C.inputs()
    buf=hashlib.sha256();tot=0;rows={}
    for name,data in cohorts(q):
        stat=Counter()
        for start in range(0,len(data),4096):
            raw=data[start:start+4096].T.astype(Z);n=raw.shape[-1]
            x=C.linear(lin,raw[::-1]).reshape(35,2,n)
            d,g,counts=go(x);stat.update(counts)
            # Exact same terminal involution as the measured back-end.
            p=P.transform(d,g);eq(P.restore_moments(d,p),raw[::-1])
            buf.update(j.canonical_bytes(np.vstack((d,p))))
            gg=P.transform(d,p)
            z,events=back(d,gg);eq(x,z)
            assert counts==events
            eq(C.linear(unlin,z.reshape(70,n))[::-1],raw)
            tot+=n
            if name=='weighted':print('VERIFIED weighted',start+n,flush=True)
        if not q:assert dict(stat)==ref['cohorts'][name]['events']
        rows[name]=dict(rows=len(data),failed=0,steps=sum(stat.values()))
    if not q:assert tot==ref['rows'] and buf.hexdigest()==ref['DP_sha']
    finish('unit',dict(rows=tot,cohorts=rows,DP_sha=buf.hexdigest(),max_boundary_words=71,lower_diagonal_multiplies=0,
        scope='No nontrivial diagonal in the transformations of y alone. Scaling the encoded prefix and completing its conjugate terms are separate operations.'),
        missing=['variable scales and changes to prefix representation','other products, controls, HMR and final inversion on gates'])
if __name__=='__main__':main()
