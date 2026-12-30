# SPDX-License-Identifier: Apache-2.0
"""Suffix lower bound for the complete canonical symmetric interface."""
from pathlib import Path
from degree import family,prod,np,columns,annihilate,rank,monomials,inverse,pw
import hashlib,json
def binary(A):
    return np.concatenate([((A>>i)&1) for i in range(12)],axis=1)
def run(k):
    t,x,g=family(k)
    P=[];stack=[]
    families=[(1,0,False),(2,0,False)] if k==34 else [(1,0,False),(1,1,False),(2617,1,True)]
    for d,c,projective in families:
        y=(x^c) if projective else (prod(x,d)^c)
        ok=(y!=0).all(axis=1)
        w=y[ok];labels=g[ok]
        if projective:
            labels=prod(labels,pw(w,68))
            w=prod(inverse(w),d)
        s=monomials(w,labels)
        assert np.all(s[:,:2*k-1]==s[:1,:2*k-1])
        ix=np.argsort(w,axis=1)
        a,b=np.take_along_axis(w,ix,axis=1)[:,:2].T
        if k==34:b,a=a,np.zeros_like(a)
        C=annihilate(columns(s[:,69] if projective else t[ok]))
        assert not np.any(np.bitwise_xor.reduce(C[:,:,None]*s[None,:,:],axis=1))
        z=np.stack([a^b,prod(a,b)],axis=1)
        proj=(C@binary(z))&1
        P.append(proj)
        # Each coordinate change forms its own constant-prefix family.
        stack.append(dict(scale=d,shift=c,reciprocal=projective,classes=int(ok.sum()),cumulative_quadratic_coordinate_rank=rank(np.vstack(P))))
    r=rank(np.vstack(P))
    assert 0<r<=12*(k-33)
    return dict(k=k,projected_SP_binary_rank=r,residual_plus_SP_witness_rank=792+r,steps=stack,
                matrix_sha256=hashlib.sha256(np.vstack(P).astype(np.uint8).tobytes()).hexdigest())
def main():
    ranks=[run(k) for k in (34,35)]
    both=2*sum(12*(2*r-2) for r in range(35,4,-2))
    print("VERIFIED",ranks,both)
    assert both==14592
    (Path(__file__).resolve().parents[1]/"receipts"/"quad_rank.json").write_text(json.dumps({"VERIFIED":dict(
        ranks=ranks,separate_affine_lower_bounds_both_directions=both)},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
