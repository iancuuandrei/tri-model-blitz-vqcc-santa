"""Reversible digit synthesis by toggling the high bit of the *input*.
This file never updates a running remainder. The truth function of one
mixed comparator still has to be lowered into primitive gates.
"""
from mid import *
def signed(v):
    return (v^65536)-65536

def toggle(w,d,j,trace=False):
    if j==16:return 1^((w>>14)&1)
    # Previous decisions fix a signed dyadic cell. p is its midpoint.
    p=((signed(w)>>(j+1))*2+1)<<(j+2)
    t=theta(p,d)
    i=min(14,j)
    mask=(1<<i)-1
    bit=1^((t>>i)&1)^((w&mask)>(t&mask)).astype(np.int64)
    if j==15:bit^=(w>>14)&1
    if trace:return bit,t,p
    return bit

def encode(g,d,trace=False):
    w=g&32767
    if trace:rows=[]
    for j in range(16,-1,-1):
        if j==16:a=toggle(w,d,j)
        else:
            a,t,p=toggle(w,d,j,True)
            if trace:rows.append((w.copy(),a,t,p))
            bits=min(15,j+1)
            assert np.array_equal(wrap(t-g,bits),t-g)
        w=w^(a<<j)
    if trace:return signed(w),rows
    return signed(w)

def decode(h,d):
    w=h&131071
    for j in range(17):
        w=w^(toggle(w,d,j)<<j)
    assert w.max()<=32767
    return (w^16384)-16384

def evidence(last=N):
    hsh=hashlib.sha256();mo=hashlib.sha256()
    minus=np.full(16,1<<31,np.int64);plus=-minus
    pmin=0;pmax=0
    for x in batches(last):
        k,q,d,g=normalized(x)
        h,rows=encode(g,d,True)
        for i,(_,a,t,p) in enumerate(rows):
            minus[i]=min(minus[i],int((t-g).min()))
            plus[i]=max(plus[i],int((t-g).max()))
        del rows
        assert np.array_equal(decode(h,d),g)
        assert np.array_equal(h,midpoint(g,d))
        pmin=min(pmin,int(h.min()));pmax=max(pmax,int(h.max()))
        _,_,_,w=route(h*4+2,k,q)
        hsh.update(h.astype('<i4').tobytes());mo.update(w.astype('<i8').tobytes())
    ph=read(ROOT/'mid.json')
    if last==N:assert mo.hexdigest()==ph['observables_sha256']
    return dict(inputs=last,quotient_range=[pmin,pmax],prefix_wires=17,code_sha256=hsh.hexdigest(),
      observables_sha256=mo.hexdigest(),signed_min=minus.tolist(),signed_max=plus.tolist(),
      inverse_errors=0,comparison_errors=0,phase_errors=ph['actual_failed'],products_known='exterior only')
def cuts():
    x=np.arange(1,32769,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,q,d,g=normalized(x)
    h,rows=encode(g,d,True)
    base=[(np.ones_like(k),1),(q,7),(k,4),((k==9).astype(np.int64),1)]
    pre=base+[(g,15)]
    end=base+[(h,17)]
    rb=rank(pre);re=rank(end)
    ts=[];borrows=[];msb=[];output=[];live=[]
    for i,(w,a,t,p) in enumerate(rows):
        j=15-i
        n=min(14,j)
        ts.append((t,n+1))
        output.append((a,1))
        msb.append(((t>>n)&1,1))
        live.append(rank(base+[(w,17),(t,n+1)])-1)
        for b in range(1,n+1):
            mask=(1<<b)-1
            borrows.append((((w&mask)>(t&mask)).astype(np.int64),1))
    bds={}
    for name,extra in [('control',output),('threshold',ts),('borrow',borrows+msb),('threshold_borrow',ts+borrows)]:
        rr=rank(pre+end+extra)
        bds[name]=dict(rank=rr,forward=rr-rb,reverse=rr-re,roundtrip=2*rr-rb-re)
    return dict(witnesses=len(x),bounds=bds,live_with_threshold=live,start=rb,final=re)
if __name__=='__main__':
    cost=cuts()
    print(cost,flush=True)
    save('peel_cuts.json',cost)
    test=evidence()
    save('peel.json',test)
    print(test)
