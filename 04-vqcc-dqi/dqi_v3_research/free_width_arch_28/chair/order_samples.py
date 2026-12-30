# SPDX-License-Identifier: Apache-2.0
"""Reproduce the two earlier samples, then evaluate an independent third.
A single order for all rows, with all singular examples retained."""
from reorder import permutation
from singular import *
from holdout import weights,unique
def sample(a,seed,n,expected=None):
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=n,p=weights()),minlength=36)
    hd=hashlib.sha256();cases=[];tags=Counter();seen=0
    layers=A.build_padding_family()
    for m,cnt in enumerate(hist):
        for start in range(0,int(cnt),4096):
            size=min(4096,int(cnt)-start)
            roots=unique(rng,m,size);hd.update(j.canonical_bytes(roots))
            d=tw.locator(I[roots])
            h=35-m
            poly=[0,1] if h&1 else [1]
            for u in layers:
                if h>>(u['k']+1)&1:poly=A.poly_mul_scalar(poly,u['poly'])
            dp=A.prod_vec(np.array(poly,np.int32)[:,None],d[h:])
            bad,reasons,_=a.s3_diagnose_and_convert(dp,np.zeros_like(dp[:-1]),False)
            tags.update(reasons)
            for i in np.flatnonzero(bad):
                cases.append(dict(row=seen+int(i),weight=m,roots=roots[:,i].tolist(),first_failure=reasons[i]))
            seen+=size
        if cnt and m%4==1:print('VERIFIED',seed,seen,len(cases),flush=True)
    assert seen==n and n-tags['ok']==len(cases)
    if expected is not None:assert hd.hexdigest()==expected
    return dict(rows=n,seed=seed,sha=hd.hexdigest(),weights=hist.tolist(),outcomes=tags,failures=len(cases),examples=cases)
def main():
    a,solver=permutation()
    samples={}
    if '--fast' not in sys.argv:
        for tag,key in (('marginal','original_support_sha'),('fresh','support_sha')):
            prev=load(ROOT/'receipts'/(tag+'.json'))['VERIFIED']
            samples[tag]=sample(a,prev['seed'],prev['rows'],prev[key])
    samples['blind']=sample(a,0x5C00A282,8192 if '--fast' in sys.argv else 1024000)
    print('VERIFIED counts',[(k,v['rows'],v['failures']) for k,v in samples.items()],flush=True)
    finish('order_samples',dict(order=list(solver.D),cohorts=samples),
        scope='Reordered S3 word-level pivot diagnosis only, no claim of full decoder pass or tape coverage.')
if __name__=='__main__':main()
