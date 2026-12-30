# SPDX-License-Identifier: Apache-2.0
"""Unit Padé leaf, with reversible bypass on zero leading input. The surrounding
look-ahead step is not part of this kernel. All masks paid on both directions."""
from core import *
from pivot import TestSim,bitpack,g,inv_into,zero,xorprod,payprod
def step(sim,back=False):
    a=list(range(12));b=list(range(12,24))
    z=sim.alloc(1);zero(sim,a,z)
    flag=sim.v[z];sim.cx(z,a[0])
    inv,finish=inv_into(sim,a)
    t=sim.alloc(12);xorprod(sim,b,a if back else inv,t)
    sim.swap(b,t)
    m=sim.hmr(t);payprod(sim,b,inv if back else a,m);sim.settle(m)
    finish()
    sim.cx(z,a[0]);zero(sim,a,z);sim.release(z)
    sim.check_clean()
    return flag
def verify(x):
    s=TestSim(x,43,840)
    a,b=x
    before=s.v.copy()
    f=step(s);cost=s.t_count()
    assert f==bitpack((a==0).astype(np.int32))[0]
    assert s.v[:12]==bitpack(a)
    assert s.v[12:24]==bitpack(mul(b,I[a^(a==0)]))
    mid=s.next_mid
    mask=0
    for j in range(12,24,2):s.z_ext(j,s.one);mask^=s.v[j]
    assert step(s,True)==f
    assert s.v==before and mask==s.phase
    assert cost==s.t_count()-cost==130 and s.peak==883
    assert s.hmr_checked_lanes==s.next_mid*len(a)
    ledger=dict(peak=s.peak,aux=s.peak-840,forward=cost,reverse=s.t_count()-cost,forward_masks=mid,
        total_masks=s.next_mid,ops=dict(s.ops),max_pending_masks=s.hmr_peak)
    return ledger,dict(rows=len(a),zeros=pop(a==0),defer_jump=pop((a==0)&(b!=0)),mask_coefficients=s.hmr_checked_lanes,
                           masks_with_pre_payment_witness=sum(s.nonzero),residual_masks=0,value_errors=0)
def main():
    s=np.load(ROOT/'tmp'/'S.npy',mmap_mode='r')
    assert sha(s)==read(ROOT/'receipts'/'direct.json')['VERIFIED']['raw_70_moments_sha256']
    u=s[:,:2].T.astype(np.int32)
    a,one=verify(u)
    x=np.arange(4096,dtype=np.int32)
    b,direct=verify(np.vstack([np.tile(x,3),np.r_[x,1^x,sq(x)^1223]]))
    assert a==b
    print('VERIFIED leaf',a,one,direct,flush=True)
    store('leaf',dict(VERIFIED=dict(scope="One local normalized Padé leaf and its inverse. The zero branch is an identity, not a resolution of longer jumps.",
        ledger=a,weighted=102400,historical=14,matched=one,all_denominators=direct),
        PROJECTED=dict(complete_T=None,complete_Q=None,new_score=None,build=False)))
if __name__=='__main__':main()
