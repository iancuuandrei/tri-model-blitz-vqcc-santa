# SPDX-License-Identifier: Apache-2.0
"""Check the Q35 centered representation without supplying Q11 for free.
For every legal (v, sign U), the selected Q11 must satisfy the intersection
of all residual inequalities. Forced values are independent of any rounding.
"""
from round_search import *
from itertools import combinations
def bits(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def rank(columns):
    piv={}
    for v in columns:
        while v:
            k=v.bit_length()-1
            if k not in piv:piv[k]=v;break
            v^=piv[k]
    return len(piv)
def grade(addr,z,n):
    x=[bits((addr>>i)&1)for i in range(8)]
    one=(1<<len(z))-1
    outs=[bits((z>>j)&1)for j in range(n)]
    B=[];ret=[]
    for d in range(1,8):
        for js in combinations(range(8),d-1):
            v=one
            for j in js:v&=x[j]
            B.append(v)
        r=rank(B);delta=rank(B+outs)-r
        ret.append(dict(degree=d,space=r,independent=delta,minimum=delta+d-2 if delta and d>=2 else 0))
    return ret
def test():
    db=cache()
    lo=np.zeros(256,np.int64);hi=lo+(1<<30)
    # Contradictory addresses in the endpoint if attempting to read sign U
    # directly, vs decoding just the missing high quotient from the low.
    y=np.zeros(N,np.int64);u=db['u'].astype(np.int64)^db['f'];v=db['q'].astype(np.int64)-128
    d=257+2*v
    for sl in batches():
        y[sl]=main(v[sl]+128,u[sl])[0]
    su=(u<0).astype(np.int64)
    addr=v+128*su
    coarse=((1<<27)+u)//(d<<11)
    assert np.array_equal(coarse,y>>18)
    np.maximum.at(lo,addr,coarse);np.minimum.at(hi,addr,coarse+1)
    lo=np.maximum(lo,128);hi=np.minimum(hi,255)
    assert (hi>=lo).all() and (hi<=lo+1).all()
    forced=np.flatnonzero(lo==hi)
    vals=grade(forced,lo[forced],7)
    witness=[]
    for t in (18,17,15,10,0):
        address=((y>>t)<<7)|v
        # A conflicting key can be detected by checking all neighboring
        # values of the sign after sorting on (key, sign).
        vv=np.unique((address<<1)|su)
        a=(vv[1:]>>1)==(vv[:-1]>>1)
        ix=(vv[1:][a]>>1)[:1]
        pair=[]
        if ix.size:
            pair=[int(np.flatnonzero((address==ix[0])&(su==j))[0])+1 for j in (0,1)]
        witness.append(dict(low=t,conflicting_keys=int(a.sum()),example=pair))
    # Alternative choosing odd Q11, so s11 equals the actual Y18.
    # Measure how many bits of Y_low suffice to infer *only* Y19.
    enc=[]
    for b in range(1,15):
        ax=(v<<b)|((y>>(19-b))&((1<<b)-1))
        z=((y>>19)&1)
        flags=np.zeros(128<<b,np.uint8);np.bitwise_or.at(flags,ax,(1<<z).astype(np.uint8))
        enc.append(dict(width=b,conflicting_keys=int((flags==3).sum())))
        if enc[-1]['conflicting_keys']==0:break
    bound=max(t['minimum'] for t in vals)
    ledger=898.8125+266+113+131.5
    phase=238.884442596504
    doc=dict(N=N,states=len(lo),forced=len(forced),optional=len(lo)-len(forced),
             degree=vals,lower_bound_standalone=bound,addresses=forced.tolist(),values=lo[forced].tolist(),
             decoder_sign=witness,lowY_for_Y19=enc,ledger=ledger,phase=phase,selector_budget=58000/35-ledger-phase,
             score_if_sharing_excluded=35*(ledger+phase+bound),
             scope='Computational bits Q11 on v and sign of U only, independent fresh synthesis. No cross-use of adder products. Includes the existing END price, excludes the additional decoder and inverse cost.')
    print({k:v for k,v in doc.items()if k not in ('addresses','values')},flush=True)
    save('centre_bound.json',doc)
if __name__=='__main__':test()
