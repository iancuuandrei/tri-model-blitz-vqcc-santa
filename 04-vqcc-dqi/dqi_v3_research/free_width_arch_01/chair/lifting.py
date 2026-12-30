# SPDX-License-Identifier: Apache-2.0
"""Repair the normal-cut assumption of the old one-level lifting reference.
A preceding normal index is determined solely by 2m low moments. This test is algebraic,
not a promise that switching cuts or computing a convergent is free on quantum registers."""
from core import *
from direct import divide_one,locator,special
def resize(a,n):
    if len(a)>=n:return a[:n]
    return np.vstack([a,np.zeros((n-len(a),a.shape[1]),np.int32)])
def series(a,b,n):
    assert (b[0]==1).all()
    z=resize(a,n).copy()
    for i in range(n-1):
        m=min(len(b)-1,n-1-i)
        if m:z[i+1:i+1+m]^=mul(b[1:1+m],z[i])
    return z
def convergents(s,limit):
    """Only the truncated left 2*limit moments are visible to the cut selector."""
    assert s.shape[0]==2*limit
    w=s.shape[1];m=2*limit
    X=np.zeros((m+1,w),np.int32);X[-1]=1
    zero=np.zeros((1,w),np.int32);one=zero^1
    def advance(a,b,P,Q,N,D,ids):
        deg=degree(b)
        fin=deg<limit
        if fin.any():
            d=len(D)-1
            u=D[-1,fin];iv=I[u];assert u.all()
            nr=resize(mul(N[:,fin],iv),d)[::-1]
            dr=mul(D[:,fin],iv)[::-1]
            qr=resize(mul(Q[:,fin],u),d)[::-1]
            pr=resize(mul(P[:,fin],u),max(0,d-1))[::-1]
            yield ids[fin],nr,dr,pr,qr
        for j in np.unique(deg[~fin]):
            ix=deg==j
            k=slice(None) if ix.all() else ix
            y=b[:int(j)+1,k]
            q,c=divide_one(a[:,k],y)
            n=plus(P[:,k],prod(q,N[:,k]))
            v=plus(Q[:,k],prod(q,D[:,k]))
            assert len(v)<=limit+1 and v[-1].all()
            assert not n[len(v)-1:].any()
            yield from advance(y,c,N[:,k],D[:,k],n[:len(v)-1],v,ids[k])
    yield from advance(X,s[::-1],one,zero,zero,one,np.arange(w))
def rational(s,n):
    a=np.full((n,s.shape[1]),-1,np.int32);b=np.zeros((n+1,s.shape[1]),np.int32)
    for ids,v,w,_,_ in convergents(s,n):
        a[:,ids]=resize(v,n);b[:,ids]=resize(w,n+1)
    assert np.min(a)>=0 and (b[0]==1).all()
    assert np.array_equal(series(a,b,2*n),s)
    return a,b
def moebius(x,A):
    h=prod(x,A)[:len(x)].copy();h[0]^=1
    return series(x,h,len(x))
def verify(s,stats):
    n=35
    acc=np.empty_like(s);raw=np.empty_like(s);out=np.empty_like(s)
    labels=np.full(s.shape[1],-1,np.int32)
    for idx,nn,dd,pp,qq in convergents(s[:36],18):
        t=s[:,idx];m=len(dd)-1;r=n-m
        labels[idx]=m
        stats['cut'][m]+=len(idx)
        if not m:
            # Empty left convergent. Correctness is an identity cut, no progress.
            acc[:,idx]=t;raw[:,idx]=t;out[:,idx]=t
            stats['no_progress']+=len(idx)
            continue
        if m==1:pp=np.zeros((1,len(idx)),np.int32)
        h=plus(prod(dd,pp),prod(nn,qq));h[2*m-2]^=1
        assert not h.any()
        pred=series(nn,dd,70);assert np.array_equal(pred[:2*m],t[:2*m])
        delta=pred[2*m:]^t[2*m:]
        a=np.zeros((2*r,len(idx)),np.int32)
        a[2:]=series(qq,dd,2*r-2)
        d2=lift(sq(dd))
        arg=prod(delta,d2)[:2*r]
        nxt=moebius(arg,a)
        # Second, direct residual form using the original 70 moments.
        num=plus(prod(dd,t),nn);den=plus(prod(qq,t),pp)
        assert not num[:2*m].any() and not den[:2*m-2].any() and (den[2*m-2]==1).all()
        assert np.array_equal(nxt,series(num[2*m:],den[2*m-2:],2*r))
        assert np.array_equal(moebius(nxt,a),arg)
        nr,dr=rational(nxt,r)
        # The complete merge, checked including its right inverse with both columns present.
        def shift(x,k):return np.vstack([np.zeros((k,len(idx)),np.int32),x])
        N=plus(prod(nn,dr),shift(prod(pp,nr),2))
        D=plus(prod(dd,dr),shift(prod(qq,nr),2))
        assert not N[n:].any() and not D[n+1:].any()
        N=N[:n];D=D[:n+1]
        assert np.array_equal(series(N,D,70),t)
        x=plus(prod(dd,N),prod(nn,D))
        y=plus(prod(qq,N),prod(pp,D))
        assert not x[:2*m].any() and not y[:2*m-2].any()
        rhsN=resize(x[2*m:],r);rhsD=resize(y[2*m-2:],r+1)
        assert np.array_equal(rhsN,nr) and np.array_equal(rhsD,dr)
        restored=series(moebius(series(rhsN,rhsD,2*r),a),d2,2*r)
        acc[:,idx]=np.vstack([pred[:2*m],pred[2*m:]^restored])
        raw[:,idx]=np.vstack([nn,dd[1:],nxt])
        out[:,idx]=np.vstack([N,D[1:]])
        stats['zero_child']+=pop(~nxt.any(axis=0))
        stats['zero_child_initial_nonzero_rest']+=pop((nxt[0]==0)&nxt.any(axis=0))
        stats['zero_Q0']+=pop(qq[0]==0)
    assert (labels>=0).all() and np.array_equal(acc,s)
    return labels,raw,out
def blank():return dict(cut=collections.Counter(),no_progress=0,zero_child=0,zero_child_initial_nonzero_rest=0,zero_Q0=0)
def main():
    x=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    oracle=read(ROOT/'receipts'/'direct.json')['VERIFIED']
    assert sha(x)==oracle['raw_70_moments_sha256']
    fast='--fast' in sys.argv
    if fast:x=np.vstack((x[::101][:1000],x[-14:]))
    n=len(x)-14
    tables=[blank(),blank()];failed=[]
    hh=hashlib.sha256();hout=hashlib.sha256()
    for k,b in batches(x,2048):
        s=b.T.astype(np.int32)
        label,raw,out=verify(s,tables[int(k>=n)])
        hh.update(raw.T.astype(np.uint16).tobytes());hout.update(out.T.astype(np.uint16).tobytes())
        failed.extend((k+np.flatnonzero(label<18)).tolist())
        if not k or k>=n:print('VERIFIED adaptive cut',k+len(b),tables,flush=True)
    stats=blank()
    for xs,e,s in special():verify(s,stats)
    verify(np.zeros((70,1),np.int32),stats)
    print('VERIFIED directed',stats,flush=True)
    if fast:return
    assert len(failed)==38 and tables[0]['cut']=={17:38,18:102362}
    sys.path.insert(0,str(R7/'gemini_workspace'))
    import hgcd_lifting as r7
    baseline=collections.Counter()
    for i in failed:
        st,reason=r7.hgcd_70word_step_forward(list(map(int,x[i])),35)
        assert not st
        baseline[reason['reason']]+=1
    print('VERIFIED old fixed cut',baseline)
    store('lifting',dict(VERIFIED=dict(scope="Adaptive one-level word split, direct residual and inverse recovery of all 70 moments. Only forward low prefix chooses a cut, no gate claim.",
        sha_input=sha(x),weighted=n,historical=14,cohorts=tables,directed=stats,directed_total=631,old_r7_status_on_missed_indices=baseline,
        missed_indices=failed,old_code_sha256=digest(R7/'gemini_workspace'/'hgcd_lifting.py'),zero_reconstruction_errors=0,
        split_sha256=hh.hexdigest(),merged_sha256=hout.hexdigest()),PROJECTED=dict(oblivious_selector_T=None,all_levels_Q=None,charged_T=None,net_saving=None,build=False)))
if __name__=='__main__':main()
