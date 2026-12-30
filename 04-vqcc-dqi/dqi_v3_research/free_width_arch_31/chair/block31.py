# SPDX-License-Identifier: Apache-2.0
"""R31 fixed independent power series model, homogeneous extraction and
polynomial representer. Inverse only from the padded pair. Word tests only."""
from jets31 import *
def level(t,s,items,exception,rho):
    # rho * R -> 1/(rho * R) + p/rho in a different local ring.
    q=qjet(t,s)
    old=rho
    a=[]
    for p in items:
        a.append(scale(recip3(rho),pjet(p,s)))
        rho=conv(q,recip3(rho))
    alt=None
    if exception.any():
        assert len(items)==3
        eq(rho,conv(q,recip3(old)))
        # Jump uses P=items[1]+q*items[2]. P/(q*rho) is public-linear in P.
        alt=scale(recip3(old),scale(recip3(q),pjet(items[1],s))^pjet(items[2],s))
    return a,alt,rho
def emit_digits(f,jet,s,k,stopped):
    n=len(f);active=~stopped
    t=zeros(k,2,n)
    # When f, jet is V/U. Otherwise it is U/V and starts at zero.
    t[0]=point(jet[0],s)
    b=jet[1].copy();b[0]^=t[0,1]
    d=inv(b)
    t[1]=point(d,s)
    if k==3:
        a=times(sq(d),jet[2]^b)
        a[0]^=t[1,1]
        t[2]=point(inv(a),s)
    gap=(~f)&active&jet[1].any(0)
    if gap.any():
        assert k==3,('double-start gap',int(gap.sum()))
        t[0,:,gap]=0
        t[2,:,gap]=point(a,s)[:,gap].T
    # Signal unsupported cases even when produced only by a small test.
    if k==3:
        assert not ((~stopped)&~b.any(0)&jet[2].any(0)).any(),'gap crosses the block'
    t[:,:,stopped]=0
    return t,gap,stopped|(~t[-1].any(0)&~gap)
def extract(raw,ref=True):
    n=len(raw);M,h,L,_=data_basis()
    y=F.lin(L,raw[:,::-1].T).reshape(35,2,n)
    begin=0;book=[];halt=np.zeros(n,bool);hist=Counter()
    for i,(s,k) in enumerate(geometry()):
        y0=zeros(3,2,n);y0[:k]=y[begin:begin+k];begin+=k
        state=start(y0)
        if ref:
            a=y0.copy();b=np.zeros_like(a);b[0,0]=1
        rho=np.array([1,0,0],Z)
        for t,items,jump in book:
            seq,extra,rho=level(t,s,items,jump,rho)
            original=state
            if ref:aa=a;bb=b
            for c in seq:
                state=next4(state,c)
                if ref:
                    a,b=b^muljet(c,a),a
                    hist['intermediate_zero']+=int((~a[0].any(0)).sum())
                    hist['intermediate_pole']+=int((~b[0].any(0)).sum())
            if extra is not None:
                alt=next4(original,extra)
                state=tuple(np.where(jump,x,z) for x,z in zip(alt,state,strict=True))
                if ref:a,b=np.where(jump,bb^muljet(extra,aa),a),np.where(jump,aa,b)
        f,z=unpack(state)
        if ref:
            ff,v=direct_jet(a,b);eq(f,ff);eq(z,v)
        z=np.where(f,scale(rho,z),scale(recip3(rho),z))
        t,jump,out=emit_digits(f,z,s,k,halt)
        hist['new_stops']+=int((out&~halt).sum())
        hist['zero_digit_at_pole']+=int((f&~halt&~z[0].any(0)).sum())
        hist['inside_triple']+=int(jump.sum())
        book.append((s,t,jump));halt=out
    assert begin==35
    return book,hist
def block(p,c):
    out=zeros(len(p)+2,p.shape[-1]);out[:len(p)]^=mul(p,c);out[1:len(p)+1]^=p;out[2:]^=p
    return out
def column(book):
    # Propagate from the last active digit. For ordinary steps use
    # (dF+qG,F). For a jump the matrix is (P F+q^2 G,q F).
    n=book[0][1].shape[-1]
    tape=np.concatenate([t for _,t,_ in book]);w=35-np.argmax(tape[::-1].any(1),axis=0)
    w[~tape.any((0,1))]=0
    D=zeros(36,n);G=zeros(35,n)
    for h,idx in S.groups(35-w):
        p=np.array(S.padding(h,False),Z);D[:h+1,idx]=p[:,None]
    end=35
    for s,t,jump in reversed(book):
        if jump.any():oldD,oldG=D[:,jump],G[:,jump]
        c=delta(s)
        for a in t[::-1]:
            end-=1
            keep=np.flatnonzero(w>end)
            if not len(keep):continue
            u=D[:,keep];v=G[:,keep]
            assert not u[-1].any() and not v[-1].any()
            z=block(v,c)[:36]^mul(a[0,keep],u)
            z[1:]^=mul(a[1,keep],u[:-1])
            D[:,keep],G[:,keep]=z,u[:-1]
        if jump.any():
            u,v=oldD,oldG
            p=block(t[2][:,jump],c);p[:2]^=t[1][:,jump]
            assert not u[-3:].any() and not v[-3:].any()
            D[:,jump]=block(block(v,c),c)[:36]^S.prod(p,u)[:36]
            G[:,jump]=block(u,c)[:35]
    assert end==0 and D[35].all()
    return np.vstack((D,G)),w,tape
def oracle(raw,pair,w):
    # Monic comparison to R13, programmed on the previous q^35. The
    # weighted numerator changes. Verify A=M P+D H without a shared pivot.
    n=len(raw);m=raw[:,::-1].T
    dig,_,a,_=S.extract(m.astype(np.int32))
    _,prev,aa,_=S.oracle(dig)
    eq(a,aa);eq(a,w)
    D,A=pair[:36],pair[36:]
    for h,idx in S.groups(35-w):
        f=prev[h:36,idx]
        p=np.array(S.padding(h,False),Z)[:,None]
        eq(mul(D[:,idx],f[-1]),mul(S.prod(p,f),D[35,idx]))
    M,B,_,_=data_basis()
    H=F.lin(B,m)
    P=zeros(35,n)
    for i in range(1,36):P[:i]^=mul(D[i],m[i-1::-1])
    val=S.prod(D,H)^S.prod(P,M[:,None])
    assert not val[35:].any()
    eq(A,val[:35])
    return P
def run():
    fast='--fast' in sys.argv
    arr=np.load(old(6)/'tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    assert arr.shape==(103078,141) and arr.dtype==Z
    print('VERIFIED places',[(s,delta(s),k) for s,k in geometry()],flush=True)
    cases=[('extra',S.targeted_cases()[0]),('historical',arr[102400:102414,:70]),('directed',arr[102414:,:70]),('weighted',arr[:1024 if fast else 102400,:70])]
    groups={}
    for name,x in cases:
        hh={k:hashlib.sha256() for k in ('raw','tape','pair','P','back')}
        stats=Counter();deg=Counter()
        for o in range(0,len(x),2048):
            raw=x[o:o+2048]
            book,hist=extract(raw)
            pair,w,tape=column(book)
            P=oracle(raw,pair,w)
            back=restore_word(pair)
            eq(raw,back)
            for k,y in [('raw',raw),('tape',tape.reshape(70,-1).T),('pair',pair.T),('P',P.T),('back',back)]:hh[k].update(canon(y))
            stats.update(hist);deg.update(map(int,w))
            if o%20480==0:print('VERIFIED progress',name,o,len(x),flush=True)
        hashes={k:h.hexdigest() for k,h in hh.items()}
        assert hashes['raw']==hashes['back']
        groups[name]=dict(rows=len(x),hashes=hashes,events=dict(stats),weights=dict(sorted(deg.items())),
                         failed_values=0,failed_return=0)
        print('VERIFIED word',name,len(x),dict(stats),flush=True)
    if not fast:
        assert groups['weighted']['hashes']['raw']==read(old(30)/'receipts/linked30.json')['VERIFIED']['physical']['raw_sha']
    save('block31',dict(groups=groups,geometry=[(s,delta(s),k) for s,k in geometry()],
         modulus=list(map(int,data_basis()[0])),slots=35,rows=sum(r['rows'] for r in groups.values())),
         dict(scope='Polynomial values and restoration from the padded pair. No physical cost inferred, no phase test here.'))
if __name__=='__main__':run()
