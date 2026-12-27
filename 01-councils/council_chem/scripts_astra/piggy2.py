"""Measured algebraic loader costs on real #48 words. No KMB. Rank-two writes, actual paid product span.
Prefix fixtures benchmark coding, not tied chemistry. The full #48 readback uses the real shifted M."""
from geometry import *
from cliffs import cell
def sensitivity(u,w):
    y=build(u,w).reshape(len(w),w.shape[2],-1)
    return 4*np.sum((w@y)**2,axis=-1).ravel()
def masses(u,e):
    v=u.copy();h=np.zeros((len(v),75))
    for k in reversed(range(75)):
        x,y=e[k]
        v[:,x]=np.hypot(v[:,x],v[:,y])
        h[:,k]=v[:,x]**2
    return h
def alloc(h,eps):
    # A removed bit increases normalized independent-rounding distortion by 3 h 4^k.
    delta=(3*h[...,None]*(4.**np.arange(7))).ravel()
    ix=np.argsort(delta)
    nfree=np.searchsorted(np.cumsum(delta[ix]),eps*h.sum(),side='right')
    mask=np.zeros(len(delta),np.uint8);mask[ix[:nfree]]=1
    return mask.reshape(*h.shape,7).sum(2).astype(int)
def gauge(q,e,J,lo,zero=False):
    # Canonicalize prescribed top-two XOR labels. A change at an internal edge requires propagation.
    tags=[3,5,6,7,48,80,96,112] if lo==3 else [3,5,6,9,10,12,7,11]
    tags=np.array(tags[:J])
    a=np.arange(len(q))[:,None]
    lab=((a&tags)==tags).astype(int)
    if zero:lab[:]=0
    z=q.copy();s=np.zeros((len(q),76),int)
    for k in range(74,-1,-1):
        p,c=e[k]
        neg=s[:,p]^s[:,c]
        u=(q[:,k]*(1-2*neg))%128
        flip=(u>>6)^((u>>5)&1)^lab[:,k%J]
        z[:,k]=u^(flip<<6)
        s[:,p]^=flip
    assert np.max(abs(abs(np.sum(decode(z,e)*decode(q,e),axis=1))-1))<2e-12
    return z,lab
def factor(col,d,split=False):
    L=1<<d; H=(len(col)+L-1)//L
    t=np.zeros((H,L),np.uint8);t.ravel()[:len(col)]=col
    if len(col)%L:t[-1,len(col)%L:]=(t[-1,0]^t[0,0]^t[0,len(col)%L:])
    Z=t^t[:,0:1]^t[0:1,:]^t[0,0]
    terms=[]
    while Z.any():
        i0,j0=divmod(int(Z.argmax()),L)
        h=Z[:,j0:j0+1].copy();l=Z[i0:i0+1,:].copy()
        Z^=h&l;terms.append((h,l))
    # Each pair has rank <=2. Correct pure terms by XOR from the basis.
    prods=[]
    for a in range(0,len(terms),2):
        h,l=terms[a];g,v=terms[a+1] if a+1<len(terms) else (0,0)
        if split and not a and len(terms)>1:
            for term in (h&l,g&v):
                prods.append(term.ravel()[:len(col)])
                t^=term
            continue
        prod=(h^v)&(g^l)
        prods.append(prod.ravel()[:len(col)])
        t^=prod
    assert not (t^t[:,0:1]^t[0:1,:]^t[0,0]).any()
    return prods
def pure(A,d):
    x=np.arange(A);L=1<<d;H=math.ceil(A/L)
    return [np.ones(A,np.uint8)]+[(x%L==k).astype(np.uint8) for k in range(1,L)]+[(x//L==k).astype(np.uint8) for k in range(1,H)]
def packed(mat):
    return [int.from_bytes(v,'little') for v in np.packbits(mat,axis=1,bitorder='little')]
def interp(F,target,priority):
    # Each address gives a GF(2) equation on fan coefficients. Skip only dependent equations.
    basis={};coef=0
    for a in np.argsort(-priority,kind='stable'):
        v=F[a];t=int(target[a])
        while v:
            p=v.bit_length()-1
            if p not in basis:
                basis[p]=(v,t);break
            x,y=basis[p];v^=x;t^=y
    for p,(x,y) in sorted(basis.items()):
        if ((x&coef).bit_count()&1)^y:coef|=1<<p
    return np.fromiter(((x&coef).bit_count()&1 for x in F),np.uint8,len(F)),len(basis)
def measure(A,J,sel,q,h,drop,e,method='actual',nominal=13,details=False,loose=False):
    K=math.ceil(75/J)
    d0={1727:5,1024:4,512:3}[A]
    orig=q[:A]
    q,lab=gauge(orig,e,J,d0)
    out=np.zeros_like(q);prev=np.zeros((A,J),int)
    base=msb=lower=full=0
    failed=cared=changed=0
    ranks=[];prices=[];width=0;free=0;testcnt=0
    for k in range(K):
        start=k*J;slots=min(J,75-start)
        keep=0 if k==0 else slots
        d=d0
        while True:
            H=math.ceil(A/(1<<d))
            D=(1<<d)-d-1+H-(H-1).bit_length()-1
            if sel+7*J+D-keep<=128:break
            d+=1
            if d>5:raise ValueError('width')
        width=max(width,sel+7*J+D-keep)
        # Affine factors reduced in place on cache wires with a reversible CNOT basis change.
        # No ancilla for payload writes. A non-pure paired term has two independent factors.
        target=np.zeros_like(prev);target[:,:slots]=q[:,start:start+slots]
        delta=target^prev
        curr=target.copy()
        p=pure(A,d);n0=len(p)
        for t in range(J):
            for bit in range(2,6):
                p.extend(factor(((delta[:,t]>>bit)&1).astype(np.uint8),d))
        price=D-keep+len(p)-n0
        msb+=len(p)-n0;base+=D-keep
        F=packed(np.stack(p if method=='actual' else p[:n0],axis=1))
        C=0
        for t in range(J):
            edge=start+t
            for bit in (0,1):
                goal=((delta[:,t]>>bit)&1).astype(np.uint8)
                full+=len(factor(goal,d))
                if edge>=75:
                    # Clear every padded word exactly. Use a separate direct correction.
                    C+=len(factor(goal,d));continue
                need=drop[:A,edge]<=bit
                score=h[:A,edge]
                pred,rank=interp(F,goal,need*1e8+score)
                if t==0 and bit==0:ranks.append(rank)
                mism=(pred^goal).astype(bool)
                failed+=np.count_nonzero(mism&need);cared+=np.count_nonzero(need)
                changed+=np.count_nonzero(mism&~need)
                # Full-rank fallback is always available. Correction fills zero on free rows.
                if method=='actual' or method=='pure':
                    pc=len(factor((mism&need).astype(np.uint8),d))
                    direct=len(factor(goal,d))
                    if loose:
                        curr[:,t]^=mism.astype(int)<<bit
                    elif pc<direct:
                        C+=pc
                        curr[:,t]^=(mism&~need).astype(int)<<bit
                    else:C+=direct
                else:raise ValueError(method)
                free+=np.count_nonzero(~need)
        lower+=C
        # The exposed coordinate is not necessarily equal to bit 6 after edits; here only LSBs change.
        assert np.array_equal((curr[:,:slots]>>6)^((curr[:,:slots]>>5)&1),lab[:,:slots])
        assert not curr[:,slots:].any()
        testcnt+=2*A
        prices.append(price+C)
        out[:,start:start+slots]=curr[:,:slots]
        prev=curr
    diff=out^q
    if not loose:
        assert not np.any(diff>>drop[:A])
        assert np.array_equal(out[:76],q[:76])
    H0,Q,*_=cell(nominal,127,416//nominal,7,J,show=False)
    score=lambda v:round(47*(H0+2*v)*Q)
    price=base+msb+lower
    print('A sel J width solver',A,sel,J,width,method,'cache top directLow residualLow',base,msb,full,lower,
        'total score47',price,score(price),'topAndCache',base+msb,'ranks',min(ranks),max(ranks),
        'failedCares / cares',failed,cared,'free',free,'edited',int(np.count_nonzero(diff)),'per',prices if details else '-',flush=True)
    return out,price
def get():
    z=np.load(w12/'best/submission.npz')
    q=z['angle_words'].astype(int);e=z['tree_edges'].astype(int);w=z['W']
    u=decode(q,e)
    h=sensitivity(u[76:],w)[:,None]*masses(u[76:],e)
    h[np.abs(h)<1e-27]=0
    return q,e,w,h
if __name__=='__main__':
    q,e,w,h=get()
    for ep in (.02,.05,.10):
        drop=alloc(h,ep)
        print('actual #48 free/word, histogram',ep,drop.mean(),np.bincount(drop.ravel()).tolist())
    zz=np.load(w12/'s13_127_33d1.npz')
    U=zz['V'].reshape(-1,n);U/=np.linalg.norm(U,axis=1)[:,None]
    hc=sensitivity(U,zz['W'])[:,None]*masses(U,e)
    print('cold 33 Fable retained bits',7-alloc(hc,.10).mean())
    weights=np.vstack([np.full((76,75),1e5),h])
    D=np.vstack([np.zeros((76,75),int),drop])
    if '--full' not in sys.argv:
        for A,sel in [(1024,11),(1024,12),(512,12)]:
            for J in (5,6,7,8):
                for method in (('pure','actual') if J==8 else ('actual',)):
                    measure(A,J,sel,q,weights,D,e,method,13 if sel==11 else 26,J==8)
    else:
        M,_,_=raw()
        def err(p):return loss(build(decode(p[76:],e),w),M)
        print('full raw baseline',err(q))
        rng=np.random.default_rng(8731)
        for ep in (.02,.05,.10):
            drop=alloc(h,ep)
            D=np.vstack([np.zeros((76,75),int),drop])
            mask=(1<<D)-1;mask6=mask&63
            print('eps e2 zero, random, nearest, only bottom2',ep,err(q&~mask6),
                err((q&~mask6)|(rng.integers(0,128,q.shape)&mask6)),
                err(((q+((mask6+1)//2))&~mask6)%128),err(q&~(mask6&3)),flush=True)
        for method in ('actual','pure'):
            out,count=measure(len(q),5,11,q,weights,D,e,method,13,True)
            print('full #48',method,'actual packed e2 after correcting all cares',err(out))
            if method=='actual':
                out,count=measure(len(q),5,11,q,weights,D,e,method,13,True,loose=True)
                print('full #48',method,'actual packed e2 without corrections',err(out))
    peak()
