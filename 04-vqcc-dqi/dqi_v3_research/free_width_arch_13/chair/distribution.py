# SPDX-License-Identifier: Apache-2.0
"""Fresh q-tape singularity census, separate from the gate fixtures.
Replay the independent support draw from study 12, now with amplitudes too.
"""
from placed import *
from exceptional import unique
from projective import weights
from direct import seq as moments

def inspect_case(x,e,s,at):
    # Only numerical reference. Its change of precision follows actual data.
    f,stats,_=br.lift(s)
    r=br.unlift(f)
    if isinstance(r,tuple):r=r[0]
    eq(r,s)
    d=lift(x)
    eq(f[:36],mul(f[35],d))
    assert max(stats)>=3
    return dict(first_nonunit_1based=int(at),roots=x[:,0].tolist(),amplitudes=e[:,0].tolist(),
                degrees={str(k):int(v) for k,v in stats.items()},reference_roundtrip=True)
def main():
    check7();quick='--fast' in sys.argv
    info=read(ROOT12/'receipts'/'exceptional.json')['VERIFIED']['support_holdout']
    rng=np.random.default_rng(info['seed'])
    amp_seed=0xE41370;amplitudes=np.random.default_rng(amp_seed)
    n=8192 if quick else info['n']
    hist=np.bincount(rng.choice(36,size=n,p=weights()),minlength=36)
    if not quick:assert hist.tolist()==info['histogram']
    h=hashlib.sha256();a=hashlib.sha256()
    counts=Counter();examples=[]
    for w,count in enumerate(hist):
        for start in range(0,int(count),4096):
            size=min(4096,int(count)-start)
            roots=unique(rng,w,size);h.update(canonical_bytes(roots))
            e=amplitudes.integers(1,4096,(w,size),dtype=np.int32)
            a.update(canonical_bytes(e))
            raw=moments(roots,e)
            fail=np.zeros(size,np.int32)
            t,ok=extraction(raw,fail)
            eq(ok,fail==0)
            if ok.any():
                d=lift(roots[:,ok]);F,G=synth_word(t[:,ok])
                eq(F,mul(d,F[-1]))
                assert (first(F)==35-w).all()
            counts['draws']+=size;counts['supported']+=pop(ok)
            for i in np.flatnonzero(~ok):
                ix=slice(i,i+1)
                examples.append(inspect_case(roots[:,ix],e[:,ix],raw[:,ix],fail[i]))
        if count>0 and w%4==0:print('SUPPORT',w,dict(counts),flush=True)
    if not quick:assert h.hexdigest()==info['sha_labels']
    assert counts['draws']==counts['supported']+len(examples)==n
    print('FRESH',n,len(examples),flush=True)
    finish13('distribution',dict(scope='Independent support plus amplitude draw. q-tape domain and reconstructed locator on words only. No HMR or official shots.',
                   counts=dict(counts),amplitude_seed=amp_seed,amplitude_sha=a.hexdigest(),support_seed=info['seed'],support_sha=h.hexdigest(),examples=examples),
           dict(build=False,new_score=None,net_saving=None,missing=['coherent nonunit handling','raw input gates and full benchmark qualification']))
if __name__=='__main__':main()
