# SPDX-License-Identifier: Apache-2.0
"""A local lower bound for the lead corrections around the 28-switch core."""
from cut import *
def rank(v):return len(basis(v).p)
def delta(inputs,out):
    base=rank(inputs)
    return dict(affine_rank=base,joint_rank=rank(inputs+out),products_lower_bound=rank(inputs+out)-base)
def check():
    frozen();use(KEY)
    from core import norm_root
    s=Space(2)
    x=s.x;k=s.k
    def bits(v,limit=22):return [packed((v>>j)&1)for j in range(limit)]
    def core(raw):
        w=bits(raw)
        for lane,n in enumerate([10,9]):
            for _,a,b,terms in norm_root._butterfly_net(n,9):
                i=2*a+lane;j=2*b+lane
                c=parity(s.prefix[q] for q in terms)
                t=(w[i]^w[j])&c;w[i]^=t;w[j]^=t
        return w
    y=x<<(2*k)
    # In forward classes take only x>=4. These already witness all 4 independent changes.
    lodd=y>>21
    z=x^(lodd<<(21-2*k))
    live=packed(x>=4)
    fwd=delta([c&live for c in core(z)+[packed(lodd)]+s.C],[c&live for c in bits(y)])
    # Inverse is after small recode and before leads. The free variables are
    # the normalized word and the specified scale coordinates, plus constant.
    compressed=[s.all,s.prefix[1]^s.prefix[9],*s.prefix[2:9]]
    data=bits(y);out=core(x)
    inv=delta(data+s.C,out)
    cmp=delta(data+compressed,out)
    assert [r['products_lower_bound']for r in (fwd,inv,cmp)]==[4,5,6]
    print(fwd,inv,cmp)
    save('rank.json',dict(forward_with_odd_lead_and_any_flags=fwd,inverse_any_flags=inv,
         inverse_with_compressed_8_flags=cmp,rows=len(x),forward_rows=int((x>=4).sum()),
         samples_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
if __name__=='__main__':check()
