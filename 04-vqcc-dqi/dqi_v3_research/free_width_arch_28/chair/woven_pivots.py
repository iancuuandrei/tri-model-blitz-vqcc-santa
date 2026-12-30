# SPDX-License-Identifier: Apache-2.0
"""A pre-existing sample of 2,048,000 independent supports drawn from w_k^2.
Two public, fixed charts. No input-dependent selection in the tested schedules.
The pivot property is independent of every nonzero error amplitude."""
from singular import *
import idle28 as prefix
from holdout import unique,weights
def collect(quick):
    reference=load(LAB/'free_width_arch_25'/'receipts'/'holdout.json')['VERIFIED']
    seed=reference['seed'];rng=np.random.default_rng(seed)
    n=8192 if quick else reference['n']
    hist=np.bincount(rng.choice(36,size=n,p=weights()),minlength=36)
    assert quick or hist.tolist()==reference['counts']
    digest0=hashlib.sha256();seen=0
    layers=prefix.family()
    by={str(c):Counter() for c in (1,2)}
    cases=[];both=0
    for m,cnt in enumerate(hist):
        for start in range(0,int(cnt),4096):
            size=min(4096,int(cnt)-start)
            roots=unique(rng,m,size)
            digest0.update(j.canonical_bytes(roots))
            d=tw.locator(I[roots])
            # Substitute X^h via one ordinary polynomial product, and
            # cross-check the actual adapter at the head of each batch.
            h=35-m
            poly=[0,1] if h&1 else [1]
            for u in layers:
                if h>>(u['k']+1)&1:poly=A.poly_mul_scalar(poly,u['poly'])
            assert len(poly)==h+1
            g0=A.prod_vec(np.array(poly,np.int32)[:,None],d[h:])
            eq(g0[:,:5],A.apply_padding_words(d[:,:5],np.zeros_like(d[:-1,:5]),layers)[0])
            reasons=[]
            for scale in (1,2):
                g=g0 if scale==1 else dilate(g0,scale)
                why=check_poly(g)
                reasons.append(why);by[str(scale)].update(why)
            for i,(a,b) in enumerate(zip(*reasons,strict=True)):
                if a==b=='ok':continue
                both+=int(a!='ok' and b!='ok')
                cases.append(dict(row=seen+i,weight=m,roots=roots[:,i].tolist(),scale_1=a,scale_2=b))
            seen+=size
        if cnt and m%2:print('VERIFIED',m,seen,len(cases),both,flush=True)
    assert seen==n and (quick or digest0.hexdigest()==reference['label_sha'])
    assert all(sum(x.values())==n for x in by.values())
    return dict(rows=n,seed=seed,original_support_sha=digest0.hexdigest(),weights=hist.tolist(),
                reasons=by,failed={p:n-k['ok'] for p,k in by.items()},both=both,examples=cases)
def main():
    v=collect('--fast' in sys.argv)
    print('VERIFIED held out',v['rows'],v['failed'],v['both'],flush=True)
    finish('woven_pivots',v,scope='Word diagnosis on the support marginal, amplitudes irrelevant. Two fixed evaluation charts. No fallback or per-shot routing credit.')
if __name__=='__main__':main()
