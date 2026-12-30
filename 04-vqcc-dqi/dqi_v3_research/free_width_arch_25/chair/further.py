# SPDX-License-Identifier: Apache-2.0
"""Fresh marginal samples, independent of the original DQI fixtures.
Tests only the sizes of quotient blocks, never the challenge verifier.
"""
from orientation import *
from holdout import unique,weights
def main():
    q='--fast' in sys.argv
    seed=0x5C00A252
    size=8192 if q else 8192000
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=size,p=weights()),minlength=36)
    rec=[];heights=Counter();seen=0;digest0=hashlib.sha256()
    for w,count in enumerate(hist):
        for start in range(0,int(count),4096):
            n=min(4096,int(count)-start)
            roots=unique(rng,w,n)
            digest0.update(j.canonical_bytes(roots))
            d=tw.locator(inv[roots])
            if not start:eq(invert_support(tw.locator(roots)),d)
            h,events=gap(d)
            for x,y in zip(*np.unique(h,return_counts=True)):heights[int(x)]+=int(y)
            for i in np.flatnonzero(h>=3):
                g=gap(tw.locator(roots[:,[i]]))[0]
                rec.append(dict(index=int(seen+i),weight=w,roots=roots[:,i].tolist(),oriented_jump=int(h[i]),direct_jump=int(g[0])))
            seen+=n
        if w%4==0 and count:print('VERIFIED',w,seen,heights,flush=True)
    assert seen==size and sum(heights.values())==size
    print('VERIFIED',seen,heights,len(rec),flush=True)
    finish('further',dict(seed=seed,n=size,counts=hist.tolist(),label_sha=digest0.hexdigest(),max_gap_histogram=heights,
        unsupported=len(rec),examples=rec),
        scope='Second independent support sample. Amplitudes have no effect on pivot degrees. No gate or score claim.')
if __name__=='__main__':main()
