"""Falsifiable GF(2) rank certificates for one layer of scale-times-data products."""
import os
for t in ('OPENBLAS','MKL','OMP','NUMEXPR'): os.environ[t+'_NUM_THREADS']='1'
from pathlib import Path
import math, json, hashlib, sys, itertools
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'chair'/'fusion36'
sys.path.insert(0,str(SRC))
from oracle import words
from numeric import reference
from router import observable

SHA='117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2'
N=3133452
def charge(n=33,m=38669880):
    return n/4*(.56*math.log2((1<<64)*n/(math.pi*int(m)))+5.3)+.25
def score(a,n=33,m=38669880):
    return 36*(a+charge(n,m))
def rank(rows,idx=False):
    pivots={}; used=[]
    for i,z in enumerate(rows):
        z=int(z)
        while z:
            p=z.bit_length()-1
            if p not in pivots:
                pivots[p]=z;used.append(i);break
            z^=pivots[p]
    return used if idx else len(used)
def griesmer(k,d):
    return sum((d+(1<<i)-1)>>i for i in range(k))
def proof():
    assert hashlib.sha256((SRC/'output'/'invsqrt.kmb').read_bytes()).hexdigest()==SHA
    costs=json.loads((SRC/'output'/'stages.json').read_text())
    assert costs['expected_toffolis']==1422 and costs['kmb_sha256']==SHA
    out=dict(sha=SHA,score=score(1422),phase=charge(),
             rank1_route_budget=58000/36-1320.5-charge(),
             route_plus_fold_budget=58000/36-1311.5-charge())
    # Establish affine span on each actual class. Sample legal x's across
    # the whole interval so the high positions are not artificially fixed.
    spans={}; samples={}
    for k in range(10):
        mn=(1<<(20-2*k)); mx=min(4*mn,N+1)
        x=np.unique(np.linspace(mn,mx-1,min(4096,mx-mn),dtype=np.int64))
        if k==8:x=np.r_[np.arange(1,4,dtype=np.int64),x]
        kk,_,_,_,y,_=words(x,'root')
        assert np.all(kk==k)
        if k<=8:
            assert np.all(((observable(y,kk)^(y<<kk))>>8)==0)
        indices=rank(y,idx=True)
        spans[k]=len(indices)-1
        samples[k]=[int(x[i]) for i in indices]
    out['affine_dimensions']=spans;out['witness_x']=samples
    assert min(spans[k] for k in range(9))==25
    # For exact zero-filled selectors 0..32, every nonzero XOR of
    # k-slices relative to k=0 has full column rank. Convolution on GF(2).
    hist={}
    for a in range(1,256):
        mask=(a<<1) ^ (a.bit_count()&1)
        r=rank(mask<<i for i in range(25))
        hist[r]=hist.get(r,0)+1
    assert hist=={25:255}
    out['zeropad_rank_hist']=hist
    out['zeropad_griesmer']=griesmer(8,25)
    # For the free-padding basis, consider only phase j=8..25. For each
    # sum, the first j with a 1 is a pivot after shift. Verify the 2^18-1
    # possibilities, quotienting out free y and scale-only functions.
    h={}
    for v in range(1,1<<18):
        w=v<<8
        rows=[(w^(w>>k)) & ((1<<25)-1) for k in range(1,9)]
        r=rank(rows)
        h[r]=h.get(r,0)+1
    assert h=={8:(1<<18)-1}
    out['interior_rank_hist']=h
    # B=2 arbitrary mixed forms of live storage. For the first s outputs
    # use Griesmer(s,d). Later blocks of s outputs have 1 of 2 mixed
    # directions already fixed by the preceding emitted selector.
    # Of s new output directions at least s-1 are independent modulo
    # the incoming mixed span (projection along the previous selector).
    def lower(n,d,B):
        best=[0]+[griesmer(i,d) for i in range(1,n+1)]
        for i in range(2,n+1):
            best[i]=max([best[i]]+[best[i-j]+griesmer(max(j-B+1,0),d) for j in range(1,i)])
        return best[n]
    table={}
    for B in (1,2,3,4):
        r=lower(18,8,B)
        table[B]=dict(products=r,fixed_score=score(1320.5+r),
                      remove_fold_for_free=score(1311.5+r))
    out['live_mixed_forms']=table
    out['zeropad_floor_fixed']=score(1320.5+griesmer(8,25))
    out['phase_extra']={n:charge(n) for n in (33,34,35,36,37,38)}
    # k=9 has only 12 legal rows. A rank-11 affine interpolation in y
    # exists. k=8 still requires full data. Excluding k=9 from the bounds
    # makes them valid for any completion on this sparse slice.
    return out

if __name__=='__main__':
    out=proof()
    (ROOT/'rank.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='witness_x'},indent=2))
