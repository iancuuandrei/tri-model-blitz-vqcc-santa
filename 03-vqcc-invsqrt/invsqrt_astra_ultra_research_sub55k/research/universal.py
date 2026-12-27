# SPDX-License-Identifier: Apache-2.0
"""A non-dyadic subset-sum lower bound and sharp conditional cost ceilings.
All inequalities for the angular witness in half a verifier tick.
"""
from common import *
from math import comb
def bound():
    v=refs();p=2**62 # one eighth-turn in half ticks
    # The interval convention allows arbitrary exact real synthesis angles.
    # After evaluation the simulator rounds the *total* once to a tick.
    r=23;d=9;first=N-2**(r-2)
    a=v[first-1:,0].view(I);t=v[first-1:,1].view(I)
    # For x>=first the targets do not wrap modulo the period.
    low=int(2*(a-t).min())-1;high=int(2*(a+t).max())+1
    assert 0<low<high<p
    gap=2*((a[:-1]-a[1:])-t[1:]-t[:-1])-2
    assert gap.min()>0
    size=len(a);w=high-low
    # Anchors for the maximum circular empty interval. x=64 at phase 0;
    # all the remaining points sorted in reverse x. Expand each adjacent
    # gap by *both* legal tolerances plus final rounding.
    sample=np.r_[np.int64(64),np.arange(N,63+1,-1,dtype=I)]
    vals=(2*(v[sample-1,0]%(1<<61))).view(I)
    err=2*v[sample-1,1].view(I)+1
    gaps=np.diff(vals,append=p)+err+np.roll(err,-1)
    g=int(gaps.max());i=int(gaps.argmax())
    assert np.all(np.diff(vals)>=0)
    # If m < d, d or fewer centers with width <= r*w. If m >= d,
    # an antichain violation forces a rational with denominator h <= d.
    cert=[]
    for h in range(1,d+1):
        # upper bound on covered measure including every complementary gap
        upper=(h+1)*r*w+h*g
        assert upper<p
        cert.append(dict(h=h,max_covered=upper,deficit=p-upper,max_turns=upper/2**65))
    assert 4*size>2**r and size>comb(d,d//2)*2**(r-d)
    return dict(period_half_ticks=p,bits=r,first=first,last=N,count=size,one_quarter=2**(r-2),
                min_pair_gap_half_ticks=int(gap.min()),window_half_ticks=w,window_turns=w/2**65,
                max_gap_half_ticks=g,gap_x=[int(sample[i]),int(sample[(i+1)%len(sample)])],
                max_gap_turns=g/2**65,antichain_dim=d,central_count=comb(d,d//2),
                inequalities=cert,min_R_every_transcript=24)
def scores():
    m=int(refs()[-1,1])
    q={str(k):price(m,k) for k in range(22,35)}
    need={}
    for v in (160,175,180,185,190):
        need[v]={k:math.ceil(2**64*k/(math.pi*2**((4*v/k-5.3)/.56))) for k in range(24,30)}
    base=dict(Q=36,expected=1459.75,direct=0.25,rot=235.851016522108)
    a=36*(base['expected']+base['direct']+base['rot'])
    counts={}
    for tag in ('base_r69','base_r56'):
        paper=json.loads((BASE/'receipts'/(tag+'.json')).read_text())
        x=paper['ledger']
        scores0={}
        for goal in [58583.97,55000]:
            scores0[str(goal)]=dict(must_cut=x['expected_score']/36-goal/36,products_budget=goal/36-x['rotation_equivalents']-x['direct_t']/4)
        counts[tag]=dict(targets=scores0,expected=x['expected_score'])
    return dict(max_margin=m,perfect_price=q,required_margin=need,baselines=counts,
                fixed_arithmetic_R24_optimistic=36*(1459.75+q['24']),baseline_expected=a)
if __name__=='__main__':
    d=bound();e=scores()
    print(d);print(e)
    write('universal',dict(subset=d,rotation=e))
