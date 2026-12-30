# SPDX-License-Identifier: Apache-2.0
"""Fresh local sample for the frozen t=2 solver. No historical tape as input.
Weight law from council/chair/projective.py. Field elements drawn in
natural order by full-column rejection without repeated nonzero roots.
"""
from triple33 import *
from chart33 import transaction
from collections import Counter
import math
SEED=0xD017BEEF
def weights():
    j=np.arange(36,dtype=np.float64)
    off=np.sqrt(j[1:]*(4096-j[1:]))
    v=np.diag(j*(64/math.sqrt(2016*2080)))+np.diag(off,1)+np.diag(off,-1)
    _,vec=np.linalg.eigh(v)
    p=vec[:,-1]**2
    return p/p.sum()
def roots(rng,n,m):
    r=rng.integers(1,4096,(m,n),dtype=np.uint16)
    while True:
        bad=(np.diff(np.sort(r,axis=0),axis=0)==0).any(0)
        if not bad.any():return r
        r[:,bad]=rng.integers(1,4096,(m,int(bad.sum())),dtype=np.uint16)
def horner(d,x):
    r=np.zeros_like(x)
    for c in d[::-1]:r=mul(r,x)^c
    return r
def sample(fast):
    n=256 if fast else 102400
    rng=np.random.default_rng(SEED)
    hist=np.bincount(rng.choice(36,size=n,p=weights()),minlength=36)
    src=[];dst=[];raw=hashlib.sha256();supp=hashlib.sha256()
    stats=Counter();before=Counter();after=Counter();nroots=flips=0
    u=np.array(P.build_76_tables()['U_eval'],F.Z)
    for k,m in enumerate(hist):
        for start in range(0,int(m),2048):
            b=min(2048,int(m)-start)
            xx=roots(rng,b,k)
            e=rng.integers(1,4096,xx.shape,dtype=F.Z)
            supp.update(canon(xx));supp.update(canon(e))
            X=P.moments_batch(xx,e)
            raw.update(canon(X))
            errors,d,p,_,_=P.run_76_batch(X.T.astype(np.int32))
            stats.update([s for s in errors if s])
            ok=np.array([i for i,s in enumerate(errors) if not s],int)
            if not len(ok):continue
            d=d[:,ok].astype(F.Z);p=p[:,ok].astype(F.Z)
            K,Y,_=solve(d,p,before)
            z=transaction(d,p,Y,after);flips+=int(z.sum())
            a=xx[:,ok];nroots+=a.size
            assert not horner(d,a).any()
            eq(horner(K,a),mul(mul(a,u[a]),e[:,ok]))
            src.append(np.vstack([d,p]).T);dst.append(np.vstack([d,K]).T)
        if m and k%3==2:print('VERIFIED fresh',k,nroots,stats,flush=True)
    stats=dict(stats)
    def group(ct):return {str(k):sum(v for (m,j),v in ct.items() if j==k) for k in sorted({h for m,h in ct})}
    v=dict(seed=SEED,weights=hist.tolist(),rows=n,admitted=n-sum(stats.values()),upstream_failures=stats,
        support_sha=supp.hexdigest(),raw_sha=raw.hexdigest(),tested_roots=nroots,chart_flips=flips,
        gaps_before=group(before),gaps_after=group(after),failed_word_values=0)
    print('VERIFIED fresh profile',v,flush=True)
    assert v['raw_sha']!=read(PARENT/'receipts/front.json')['VERIFIED']['groups']['weighted']['digests']['raw']
    x,y=np.vstack(src),np.vstack(dst)
    assert len(x)==len(y)==v['admitted']
    if max(h for m,h in after)<=3:
        v['gates']=run(x,y,program)
        assert v['gates']['total_T']==173904 and v['gates']['peak_Q']==889
    else:v['gates']=None
    return v
if __name__=='__main__':
    write_result('fresh',sample('--fast' in sys.argv),
      scope='Fresh local w_k squared. The amplitude identity for the roots is checked in words and S3 with a phase probe is timed in gates. No contest score.')
