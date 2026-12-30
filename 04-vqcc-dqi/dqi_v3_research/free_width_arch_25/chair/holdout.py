# SPDX-License-Identifier: Apache-2.0
"""Fresh marginal samples, independent of the original DQI fixtures.
Tests only the sizes of quotient blocks, never the challenge verifier.
"""
from orientation import *
from projective import weights
def unique(rng,w,n):
    cols=rng.integers(1,4096,(w,n),dtype=np.int32)
    if w<2:return cols
    while True:
        repeats=(np.diff(np.sort(cols,axis=0),axis=0)==0).any(axis=0)
        if not repeats.any():return cols
        cols[:,repeats]=rng.integers(1,4096,(w,int(repeats.sum())),dtype=np.int32)


def main():
    q='--fast' in sys.argv
    seed=0x5C00A251
    size=8192 if q else 2048000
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
    examples=[]
    for r in tw.old_cases()+[tw.find_b()]:
        roots=np.array(r['roots'],np.int32)[:,None]
        h,k=gap(tw.locator(inv[roots]));examples.append(dict(roots=roots[:,0].tolist(),oriented_jump=int(h[0])))
    # Construct an input OUTSIDE the short solver's domain, by applying
    # the involution to the largest gap from the directed test set.
    rows,p=j.dw.data()
    orig=rows[14:678,:36].T.astype(np.int32);g,k=gap(orig)
    i=int(np.argmax(g));opp=invert_support(orig[:,[i]])
    assert gap(invert_support(opp))[0][0]==15
    a=j.data6()[j.COHORTS['directed']][i,:70].astype(np.int32)
    assert not j.series(opp[::-1],a[::-1,None],70)[35:].any()
    bad=dict(source_directed_row=i,raw_input=a[::-1].tolist(),short_solver_jump=int(g[i]),witness='reverse of a directed input')
    print('VERIFIED',seen,heights,len(rec),bad['source_directed_row'],flush=True)
    finish('holdout',dict(seed=seed,n=size,counts=hist.tolist(),label_sha=digest0.hexdigest(),max_gap_histogram=heights,
        unsupported=len(rec),examples=rec,constructed_counterexample=bad,previous_cases=examples),
        scope='Support law w_k squared. The amplitude distribution has been marginalized. No HMR or gate claim for holdout.')
if __name__=='__main__':main()
