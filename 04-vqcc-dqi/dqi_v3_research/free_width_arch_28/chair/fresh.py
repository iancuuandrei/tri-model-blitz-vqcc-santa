# SPDX-License-Identifier: Apache-2.0
"""Fresh two-stage domain check, same public orientation throughout.
No chart or seed is reselected based on the outcome of an individual row."""
from singular import *
from holdout import unique,weights
import placed
def main():
    q='--fast' in sys.argv
    n=8192 if q else 1024000
    seed=0x5C00A281;ea=0xE42870
    rng=np.random.default_rng(seed);amp=np.random.default_rng(ea)
    hist=np.bincount(rng.choice(36,size=n,p=weights()),minlength=36)
    hd=hashlib.sha256();he=hashlib.sha256();cases=[];tags=Counter()
    layers=A.build_padding_family();seen=0
    for m,cnt in enumerate(hist):
        for start in range(0,int(cnt),4096):
            size=min(4096,int(cnt)-start)
            roots=unique(rng,m,size)
            weights0=amp.integers(1,4096,(m,size),dtype=np.int32)
            hd.update(j.canonical_bytes(roots));he.update(j.canonical_bytes(weights0))
            raw=moments(roots,weights0)
            d=tw.locator(I[roots])
            f=np.zeros(size,np.int32)
            t,ok=placed.extraction(A.sq(raw[::-1]),f)
            eq(ok,f==0)
            if ok.any():
                df,pa=placed.synth_word(t[:,ok])
                eq(A.SQRT[df],mul(d[:,ok],A.SQRT[df[-1]]))
            dp=A.apply_padding_words(d,np.zeros_like(d[:-1]),layers)[0]
            reasons=check_poly(dp)
            idx=set(map(int,np.flatnonzero(~ok)))
            idx.update(i for i,k in enumerate(reasons) if k!='ok')
            for i in sorted(idx):
                ix=slice(i,i+1)
                src=A.sq(raw[::-1,ix])
                tape,_,count=A.ref.all_digits(src)
                dx,ax,m2=A.ref.reverse_order(tape)
                eq(count,m2);eq(count,np.array([m],np.int32))
                eq(A.SQRT[dx],mul(d[:,ix],A.SQRT[dx[-1]]))
                dp1,pa1,_,_=A.apply_padding_words(A.SQRT[dx],A.SQRT[ax],layers)
                fail,why,k=A.s3_diagnose_and_convert(dp1,pa1,True)
                assert why[0]==reasons[i]
                cases.append(dict(row=seen+i,weight=m,roots=roots[:,i].tolist(),amplitudes=weights0[:,i].tolist(),
                    first_nonunit=int(f[i]),converter=reasons[i],general_word_column_recovered=True))
            tags['simple_excluded']+=int((~ok).sum())
            tags['converter_failed']+=sum(z!='ok' for z in reasons)
            tags['unsupported_union']+=len(idx)
            seen+=size
        if cnt and m%2:print('VERIFIED fresh',m,seen,dict(tags),flush=True)
    assert seen==n and tags['unsupported_union']==len(cases)
    finish('fresh',dict(rows=n,histogram=hist.tolist(),seed=seed,amplitude_seed=ea,
        support_sha=hd.hexdigest(),amplitude_sha=he.hexdigest(),counts=dict(tags),cases=cases),
        scope='Independent weighted supports and nonzero amplitudes. Word-level domain diagnosis, not simulated shot errors or official results.')
if __name__=='__main__':main()
