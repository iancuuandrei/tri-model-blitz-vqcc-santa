# SPDX-License-Identifier: Apache-2.0
"""Independent field ranks for two explicit affine families and the full residual."""
import numpy as np
from pathlib import Path
import json,itertools,hashlib
# Construct a standalone field, without consulting the test vectors or code of a member.
E=np.zeros(8191,dtype=np.int32);L=np.full(4096,8190,dtype=np.int32)
x=1
for i in range(4095):
    L[x]=i;E[i]=E[4095+i]=x
    x=(x<<1)^(0x1053 if x>=2048 else 0)
assert x==1 and len(set(E[:4095]))==4095
def prod(a,b):return E[np.minimum(8190,L[a]+L[b])]
def pw(a,i):return E[(L[a]*i)%4095]
def inverse(a):
    assert np.all(a!=0)
    return E[4095-L[a]]
def rank(A):
    a=A.copy();n,m=a.shape;q=0
    for j in range(m):
        ix=np.flatnonzero(a[q:,j])
        if not len(ix):continue
        pos=q+ix[0]
        if q!=pos:a[[q,pos]]=a[[pos,q]]
        row=prod(a[q,j:],inverse(a[q,j]))
        a[q+1:,j:]^=prod(a[q+1:,j,None],row[None,:])
        q+=1
    return q
def columns(t):
    bits=[(t>>i)&1 for i in range(12)]
    return np.stack([np.ones_like(t)]+bits+[u&v for u,v in itertools.combinations(bits,2)],axis=1)
def annihilate(A):
    # GF(2) left nullspace via elimination with an identity witness.
    n,m=A.shape
    w=np.concatenate([A,np.eye(n,dtype='int32')],axis=1);q=0
    for j in range(m):
        ix=np.flatnonzero(w[q:,j])
        if not len(ix):continue
        pos=q+ix[0];w[[pos,q]]=w[[q,pos]]
        if q+1<n:w[q+1:]^=w[q+1:,j,None]*w[q]
        q+=1
    assert not np.any(w[q:,:m])
    C=w[q:,m:]
    assert not np.any((C@A)&1) and rank(C)==n-q
    return C
def family(k):
    x=np.arange(1,4096,dtype=np.int32)
    if k==35:t=pw(x,35);g=pw(x,4095-34)
    else:
        f=prod(x,x)^x^2876;e=pw(x,32)^prod(x,x)
        ok=e!=0
        e,f,x=e[ok],f[ok],x[ok]
        t=prod(pw(f,17),inverse(e));g=inverse(prod(e,pw(f,16)))
    idx=np.lexsort((x,t));p=t[idx].reshape(-1,k)
    assert np.all(p==p[:,:1]) and len(np.unique(t))==len(p)
    return p[:,0],x[idx].reshape(-1,k),g[idx].reshape(-1,k)
def monomials(x,g):
    v=g.copy();out=[]
    for i in range(70):
        out.append(np.bitwise_xor.reduce(v,axis=1))
        v=prod(v,x)
    return np.stack(out,axis=1)
def experiment(k):
    t,x,g=family(k)
    total=monomials(x,g)
    if k==35:
        assert (total[:,34]==1).all() and (total[:,69]==t).all()
        total[:,34]=0;total[:,69]=0
    else:total[:,67]^=t;total[:,69]^=t^prod(t,t)
    assert np.all(total==total[:1,:])
    A=columns(t);C=annihilate(A);u=k-33
    assert len(t)-len(C)==rank(A)
    m=np.repeat(A,u,axis=0);a=x[:,:u].ravel()
    parts=[m]
    for j in range(u):parts.append(prod(parts[-1],a[:,None]))
    rr=rank(np.concatenate(parts,axis=1))
    assert rr==(u+1)*rank(A)
    rows=[];rrs=[]
    for factor,shift in ([(1,0),(2,0)] if k==34 else [(1,0),(1,1),(1,7),(1,55),(1,2000)]):
        y=prod(x,factor)^shift
        valid=np.all(y!=0,axis=1)
        y=y[valid]
        null=annihilate(A[valid])
        ix=np.argsort(y,axis=1)
        yy=np.take_along_axis(y,ix,axis=1)
        gg=np.take_along_axis(g[valid],ix,axis=1)
        temp=monomials(yy,gg)
        assert np.all(temp[:,:k*2-1]==temp[:1,:k*2-1])
        assert not np.any(np.bitwise_xor.reduce(null[:,:,None]*temp[None,:,:],axis=1))
        rest=monomials(yy[:,u:],gg[:,u:])[:,:66]
        quotient=np.bitwise_xor.reduce(null[:,:,None]*rest[None,:,:],axis=1)
        rows.append(quotient)
        b=np.concatenate(rows,axis=0)
        r=rank(b);rrs.append([factor,shift,int(valid.sum()),r])
        if r==66:break
    return dict(k=k,examples=len(t),degree2_columns_rank=rank(A),projective_locator_rank=rr,
            degree2_annihilator_rows=len(C),scale_shift_count_cumulative_rank=rrs,
            full_residual_field_rank=r,binary_dimension_after_12_label_scalings=12*r,
            C_sha256=hashlib.sha256(C.astype(np.uint8).tobytes()).hexdigest(),
            quotient_sha256=hashlib.sha256(b.astype('<u2').tobytes()).hexdigest())
def main():
    exp=[experiment(k) for k in (34,35)]
    info=dict(scope="rank of residual coordinates modulo arbitrary prefix-dependent binary quadratics in the suffix",
              rank_checks=exp,affine_lower_bound_each_way_by_level=[[r,12*(2*r-4)] for r in range(35,4,-2)])
    print(json.dumps(info),flush=True)
    (Path(__file__).resolve().parents[1]/"receipts"/"degree.json").write_text(json.dumps({"VERIFIED":info},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()

