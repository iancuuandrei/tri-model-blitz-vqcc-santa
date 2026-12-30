# SPDX-License-Identifier: Apache-2.0
"""Empirical binary rank certificates on the actual full-weight inputs.
Investigate all clean suffix frontiers after the first four jets, including
all choices of subsequent block sizes. These are conditional lower bounds.
"""
from jet_four import *
from functools import lru_cache

def columns(z):
    return [int.from_bytes(b,'little') for b in np.packbits(
        ((z[:,None,:].astype(np.uint16)>>np.arange(12)[None,:,None])&1).astype(np.uint8),
        axis=-1,bitorder='little').reshape(-1,(z.shape[-1]+7)//8)]

def grow(base,items):
    count=0
    for v in items:
        while v:
            i=v.bit_length()-1
            q=base[i]
            if not q:base[i]=v;count+=1;break
            v^=q
    return count

def states(n):
    raw=data6()[COHORTS['weighted']][-n:,:70].T.astype(np.int32)
    expected=fixture(False)[-n:]
    assert (expected[:,70]!=0).all()
    mapped=br.change(br.basis('input',70),raw)
    jet=mapped.reshape(35,2,n)
    digits=blank(70,n)
    frames={0:columns(mapped)}
    traces={}
    for i in range(35):
        assert jet[0].any(axis=0).all()
        jet=br.reciprocal(jet,None,None)
        a=jet[0].copy();digits[2*i:2*i+2]=a
        jet=jet[1:].copy()
        if len(jet):jet[0]^=br.conjugate(a)
        k=i+1
        if k>=4:
            z=np.vstack((mapped[:8],digits[8:2*k],jet.reshape(70-2*k,n)))
            frames[k]=columns(z)
            traces[str(k)]=sha(z.T.astype(np.uint16))
    eq(digits,expected[:,:70].T)
    # Inverse of the t-chart recurrence, independently recovering the jets.
    for i in range(34,-1,-1):
        a=digits[2*i:2*i+2]
        if len(jet):jet[0]^=br.conjugate(a)
        jet=br.reciprocal(np.concatenate((a[None],jet)),None,None)
    eq(jet.reshape(70,n),mapped)
    return frames,traces

def main():
    check7()
    q='--fast' in sys.argv
    n=1792 if q else 2818
    frames,traces=states(n)
    bases={};ranks={}
    for i,cols in frames.items():
        b=[0]*n
        ranks[i]=grow(b,[(1<<n)-1]+cols)
        bases[i]=b
        assert ranks[i]==841
    cert={};drops=Counter()
    for i in frames:
        shared=24*max(4,i)
        for k in frames:
            if k<=i:continue
            if q and k-i not in (1,2,3,4,5,8,35):continue
            assert frames[i][:shared]==frames[k][:shared]
            r=grow(bases[i].copy(),frames[k][shared:])
            assert r<=840-shared
            cert[i,k]=r
            drops[840-shared-r]+=1
        if i%10==0:print('RANK',i,len(cert),dict(drops),flush=True)
    if q:return
    assert len(cert)==528
    limits={}
    for width in (877,889):
        spare=width-840
        rates={}
        for size in (1,2,3,4,5,6,7,8,9,10,12,16,24,31):
            # First transition may absorb the four input jets together with
            # up to size additional digits. Every next block takes <= size.
            @lru_cache(None)
            def dp(i):
                if i==35:return 0,[]
                a=max(i,4)
                options=[]
                for k in range(a+1,min(35,a+size)+1):
                    cost,trail=dp(k)
                    ops=(max(0,cert[i,k]-spare)+11)//12
                    options.append((cost+2*42*ops,[k]+trail))
                return min(options)
            cost,path=dp(0)
            rates[str(size)]=dict(min_both_T=cost,cuts=path)
        limits[str(width)]=rates
        print('BOUNDS',width,{k:v['min_both_T'] for k,v in rates.items()},flush=True)
    finish14('suffix_rank',dict(sample=n,all_state_ranks_including_one=list(ranks.values()),
         state_hashes=traces,differential_rank_deficits={str(k):v for k,v in drops.items()},
         pair_count=len(cert),new_binary_dimensions={str(k):v for k,v in cert.items()},
         scope='All intervals for a raw four-jet prefix plus exposed q digits and a normalized residual at each frontier. Full-weight reference subset.'),
         dict(build=False,new_score=None,net_saving=None,conditional_floor=limits,
         assumptions=['only priced nonlinear primitives returning at most 12 independent bits for at least 42 T',
         'all other quantum operations on the data are binary affine; no data-bearing classical history',
         'both forward and reverse expose the listed cut family with any spare wires admitted'],
         missing=['nonlinear register redesign may invalidate these lower bounds','a global gate schedule and true score']))
if __name__=='__main__':main()
