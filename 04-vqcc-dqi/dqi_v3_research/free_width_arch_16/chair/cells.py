# SPDX-License-Identifier: Apache-2.0
"""A local readout with exact sign checks and a conditional cost bound.
This tests point gates in isolation, not a phase over all grid nodes.
"""
from right import *
from pivot import inv_into,zero,bitpack,xorprod,payprod
from chart import ops as scale_ops

def trace6(x):
    v=0
    for _ in range(6):v^=x;x=g.M6[x][x]
    assert v<=1
    return v
@cache
def dual_ops():
    a=[sum(trace6(g.M6[1<<i][1<<j])<<j for j in range(6)) for i in range(6)]
    return g.cx_ops_for_rows(a)
@cache
def trace12():
    x=np.arange(4096,dtype=np.int32);y=x.copy()
    for _ in range(11):x=sq(x);y^=x
    assert y.max()==1
    return y
@cache
def dual12():
    tr=trace12()
    x=np.arange(4096,dtype=np.int32)
    left=sum(tr[mul(1<<j,x)]<<j for j in range(12))
    assert np.unique(left).size==4096
    vals=[int(np.flatnonzero(left==1<<i)[0]) for i in range(12)]
    for i,k in enumerate(vals):eq(tr[mul(x,k)],(x>>i)&1)
    return vals

def predicate(s,d):
    for v in d:s.x(v)
    work=[];a=d[0]
    for b in d[1:]:
        c=s.alloc(1);s.ccx(a,b,c);work.append((a,b,c));a=c
    def close():
        for i,j,z in reversed(work):
            h=s.hmr(z);s.pay_cz(h[0],i,j);s.settle(h)
        for v in d:s.x(v)
    return a,close

def phase(s,d,x,y,mask):
    if y is None:
        z=x;gate,end=predicate(s,d)
    else:
        gate=s.alloc(1);zero(s,d,gate)
        z=s.alloc(12);xorprod(s,x,y,z)
    q=g.quad_basis(12);ops=scale_ops(int(I[mask]))
    s.apply_linear(z,ops)
    s.apply_linear(z,q['to_ops']);lo,hi=z[:6],z[6:]
    norm=s.alloc(6)
    for w,col in zip((lo,hi),g.norm_cols(6,q['delta'])):s.xor_linear_cols(w,norm,col)
    xorprod(s,lo,hi,norm)
    inv,clear=inv_into(s,norm);mat=dual_ops()
    s.apply_linear(inv,mat)
    for a,b in zip(hi,inv):s.ccz(gate,a,b)
    s.apply_linear(inv,mat[::-1]);clear()
    s.erase_norm_hmr(lo,hi,norm,q['delta'],6)
    s.apply_linear(z,q['from_ops']);s.apply_linear(z,ops[::-1])
    if y is None:end()
    else:
        p=s.hmr(z);payprod(s,x,y,p);s.settle(p)
        zero(s,d,gate);s.release(gate)

def local(d,x,y,amps,mask_index):
    vals=[d,x] if y is None else [d,x,y]
    data=[bit for row in vals for bit in bitpack(row)]
    sim=g.ExactGateSim(data+[0]*(852-len(data)),len(d),37,852)
    before=sim.v.copy()
    a,b,c=[list(range(j,j+12)) for j in (0,12,24)]
    phase(sim,a,b,None if y is None else c,dual12()[mask_index])
    sim.check_clean()
    refbits=bitpack(np.where(d==0,amps,0))[mask_index]
    assert sim.phase==refbits and sim.v==before and sim.live==852
    assert sim.hmr_checked_lanes==len(d)*sim.next_mid and not sim.hmr_targets
    return dict(peak_Q=sim.peak,T=sim.t_count(),hmr=sim.next_mid,ops=dict(sim.ops))

def inspect(quick,two):
    # Re-generate the actual sparse labels, then recompute the polynomial
    # pair from the tape with no root input to pair_word.
    cells,count,n,src=reference(quick)
    data=fc.fixture(quick)[-n:,:70]
    fg=np.zeros((n,71),np.uint16)
    odd=np.zeros(n,dtype=bool)
    for k in range(0,n,2048):
        t=data[k:k+2048].T.astype(np.int32)
        fg[k:k+2048]=pair_word(t).T
        odd[k:k+2048]=((35-(t[::2]|t[1::2]).astype(bool).sum(axis=0))%2).astype(bool)
    samples=Counter();signed=0;z=0;archive={};orders={}
    for start in range(1,4096,128):
        ct=count[start:start+128]
        points=np.repeat(np.arange(start,start+len(ct),dtype=np.int32),ct)
        w=np.concatenate([cells[i,:count[i]] for i in range(start,start+len(ct))])
        ids=(w>>12).astype(np.int32);amp=(w&4095).astype(np.int32)
        assert len(w)==len(points)
        def poly(indices):
            p=np.zeros(len(w),np.int32)
            arg=points if indices.step==1 else sq(points)
            for i in reversed(indices):p=mul(p,arg)^fg[ids,i]
            return p
        f=poly(range(36));g0=poly(range(36,71))
        h=odd[ids];a=np.where(h,g0,f);b=np.where(h,f,g0)
        assert not a.any() and b.all()
        dx=np.where(h,poly(range(37,71,2)),poly(range(1,36,2)))
        dx=mul(mul(points,sq(points)^points^2048),dx)
        eq(mul(mul(dx,b),amp),np.ones(len(w),np.int32))
        mask=(start//128)%12
        if not two:dx=mul(dx,b);b=None
        # The second set explicitly checks inactive selectors and
        # zero factors, using fixed test inputs beyond the support.
        ctrl=np.arange(4096,dtype=np.int32)
        u=np.concatenate((dx,ctrl))
        v=np.concatenate((b,ctrl^1)) if two else None
        den=np.concatenate((a,ctrl))
        target=np.concatenate((amp,np.zeros(4096,np.int32)))
        r=local(den,u,v,target,mask)
        if archive:
            for k in ('T','peak_Q','hmr'):assert r[k]==archive[k]
        if mask in orders:assert r==orders[mask]
        orders[mask]=r
        archive=r
        signed+=len(den)*r['hmr'];samples[mask]+=len(w);z+=4096
    ans=dict(physical=orders[0],all_coordinates=orders,marked=sum(samples.values()),by_mask=dict(samples),
        extra_selector_tests=z,sign_lane_pairs=signed,weighted_source_sha=src,failed_phases=0,
        failed_values=0,unclean_scratch=0)
    print('VERIFIED',two,archive['peak_Q'],archive['T'],archive['hmr'],signed,sum(samples.values()),flush=True)
    return ans

def degree():
    # The unique polynomial on (F*)^j for nonzero mask lambda is
    # sum_s lambda^(2^s) * product_i x_i^(4095-2^s).
    powers=[4095-(1<<s) for s in range(12)]
    assert len(set(powers))==12 and all(i.bit_count()==11 for i in powers)
    assert np.count_nonzero(I[1:])==4095
    # Direct ANF cross-check for all 12 coordinate masks at once,
    # including both possible extensions at zero.
    a=I[:4096].astype(np.int32).copy();a[0]=0
    for i in range(12):
        t=a.reshape(-1,2,1<<i);t[:,1]^=t[:,0]
    assert a[-1]==0
    top=[int(a[k]) for k in powers]
    assert len(set(top))==12
    possible={0}
    for v in top:possible|={i^v for i in possible}
    assert len(possible)==4096
    return dict(inverse_exponents=powers,top_anf_vectors=top,top_rank=12,nonzero_masks=4095,
        single_factor=dict(payload_degree=11,selector_phase_degree=23,min_T_per_cell=21),
        two_factors=dict(payload_degree=22,selector_phase_degree=34,min_T_per_cell=32))

def main():
    check7();q='--fast' in sys.argv
    cert=degree()
    one=inspect(q,False);two=inspect(q,True)
    if q:return
    assert one['marked']==two['marked']==3178965
    finish16('cells',dict(degree_witness=cert,from_reciprocal=one,from_factors=two,
       scope='Isolated phase kernels, every original nonzero amplitude, one public coordinate per incident. 4096 extra test inputs per group. No polynomial evaluation charged.'),
       dict(build=False,new_score=None,net_saving=None,full_Q=None,full_T=None,
          scope='Separate cells on independent inputs, one nonzero public mask at every point, fixed HMR branch and no cross-point reuse.',
          per_grid={k:dict(conditional_min_T=4095*t,isolated_repetition_T=4095*r['physical']['T'])
          for k,r,t in [('single',one,21),('pair',two,32)]}))
if __name__=='__main__':main()
