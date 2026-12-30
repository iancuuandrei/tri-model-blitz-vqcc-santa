# SPDX-License-Identifier: Apache-2.0
"""Force each pole branch and verify the full outer centre from prescribed answers."""
from pole33 import *
def sample(n,seed):
    rng=np.random.default_rng(seed)
    def draw(k=1,start=0):return rng.integers(start,4096,(k,n),dtype=np.int32)
    b=draw(3);c=draw(2,1);a=draw()[0];h=draw(4).reshape(2,2,n);t=draw(2)
    c[1,::4]=0 # infinity
    c[0,1::4]=0 # finite zero
    c[1,2::4]=c[0,2::4] # finite 1
    v=mul(c[0],iv[c[1]])
    det=b[0]^mul(b[1],v)^mul(b[2],sq[v])
    b[0,det==0]^=1
    b[2,::4]=draw(1,1)[0,::4]
    # At smaller actual degree, b[2] may vanish in the finite branch.
    assert b[2,::4].all()
    z=(b[0]^mul(b[1],v)^mul(b[2],sq[v]))
    assert z[c[1]!=0].all()
    t[:,::37]=0;h[:,:,::79]=0
    Y=[mul(b,t[k])^np.vstack((mul(c[0],h[k,0]),mul(c[0],h[k,1])^mul(c[1],h[k,0]),mul(c[1],h[k,1]))) for k in range(2)]
    # Independent degree-two convolution specifies both rows before the solve.
    frames=[]
    for i in range(7):
        r=draw(2);q=draw(2);hs=draw(4).reshape(2,2,n)
        frames.append((None,None,r,q,None,None,None,hs))
    out=[None]*7
    sig=h[:,1].copy()
    tau=t^mul(a,sig)
    for i in reversed(range(7)):
        _,_,r,q,_,_,_,hs=frames[i]
        out[i]=hs^mul(tau[:,None,:],q[None,:,:])
        sig^=out[i][:,1]
        tau^=mul(sig,r[1])
    v=L.run_gate_batch_hybrid_c(a,c,b,Y[0],Y[1],frames,h,tau,out)
    assert v['shots']==n and v['hmr_bit_lane_pairs']==n*v['total_hmr_bits'] and v['both_inner_T']==2726
    return v
if __name__=='__main__':
    quick='--fast' in sys.argv
    # Block the 7-frame data to keep peak process commitment low.
    out=[sample(256 if quick else 4096,0xc17a00+i) for i in range(1 if quick else 25)]
    assert all(r==out[0] for r in out)
    n=sum(r['shots'] for r in out)
    v=dict(rows=n,forced_infinity=n//4,forced_zero=n//4,forced_one=n//4,other_finite=n//4,
        ledger_block=out[0],hmr_bit_lanes=sum(r['hmr_bit_lane_pairs'] for r in out))
    print('VERIFIED pole stress',v)
    write_result('stress',v,scope='Uniformly prescribed branches to verify the identity. No prevalence estimate from synthetic tests.')
