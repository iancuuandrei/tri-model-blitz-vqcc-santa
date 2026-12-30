# SPDX-License-Identifier: Apache-2.0
"""Isolated algebraic falsifier. Padded ideal input to S3 and inverse S2.
No gate generator, official verifier, simulator, circuit or competitor input.
"""
from pathlib import Path
import math, os, sys, json, hashlib, collections
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'source76'))
import diagnose63 as d
d.order=tuple(json.loads((ROOT.parent/'dqi_astra76_grandfusion_q889/RESULTS.json').read_text())['extract_order'])
M,v=d.M,d.v
from chart63 import places
assert sum(M.LOG[x]==i for i,x in enumerate(M.EXP[:4095]))==4095
def weights():
    j=np.arange(36,dtype=np.float64)
    off=np.sqrt(j[1:]*(4096-j[1:]))
    diag=j * (64/math.sqrt(2016*2080))
    K=np.diag(diag)+np.diag(off,1)+np.diag(off,-1)
    _,vec=np.linalg.eigh(K)
    p=vec[:,-1]**2
    return p/p.sum()
# log(0) is a sentinel whose sums stay above the two periods.
L=np.array(M.LOG,dtype=np.int32); L[0]=8192
E=np.zeros(16385,dtype=np.int32);E[:8190]=M.EXP
I=np.array([0]+[M.inv(i) for i in range(1,4096)],dtype=np.int32)
S=np.array([M.sqrt(i) for i in range(4096)],dtype=np.int32)
XU=np.array([M.mul(i,M.peval(v.U,i)) for i in range(4096)],dtype=np.int32)
def mul(a,b):return E[L[a]+L[b]]
def pad(t):
    if t==35:return [1]
    h=[0,1] if t%2==0 else [M.inv(2048),M.inv(2048),1]
    for j in range((t+1)//2,17):
        h=M.pmul(h,v.C.q(j))
    assert len(h)==36-t
    return h

def word_sample(t,m,rng):
    # Draw ordered distinct positions, then independent uniform nonzero field labels.
    xs=E[np.stack([rng.choice(4095,size=t,replace=False) for _ in range(m)]).T]
    es=rng.integers(1,4096,(t,m),dtype=np.int32)
    w=mul(es,XU[xs])
    padding=pad(t)
    D=np.zeros((36,m),dtype=np.int32); A=np.zeros_like(D)
    D[:len(padding)]=np.array(padding,dtype=np.int32)[:,None]
    for k in range(t):
        m0=len(padding)+k
        A[:m0+1]=mul(xs[k],A[:m0+1])^mul(w[k],D[:m0+1])^np.vstack((np.zeros_like(xs[k]),A[:m0]))
        D[:m0+1]=mul(xs[k],D[:m0+1])^np.vstack((np.zeros_like(xs[k]),D[:m0]))
    assert (D[-1]==1).all() and (A[-1]==0).all()
    return D,A[:-1],xs,es

def divmod2(g,k):
    # Low coefficient first, monic x^2+x+k.
    w=g.copy()
    for i in range(len(w)-1,1,-1):
        w[i-2]^=mul(w[i],k)
        w[i-1]^=w[i]
    return w[:2],w[2:]
def ratio(y,d,k):
    # Return adjoint numerator and norm, including the zero pair.
    u,vv=y;a,b=d
    h=mul(a,a^b)^mul(k,mul(b,b))
    p=mul(u,a^b)^mul(k,mul(vv,b))
    r=mul(u,b)^mul(vv,a)
    return np.array([p,r]),h
def pencil(g,p):
    z=np.zeros_like(g[0])
    return np.vstack((mul(g,p[0]),z))^np.vstack((z,mul(g,p[1])))
def scalar_check(D,N,x,e):
    reference = d.trace({"shifted":M.syndromes(dict(zip(map(int,x),map(int,e))))[1:]}, places())
    assert reference['rt'].startswith('ret_ok') and reference['place'][0]=='ok',reference
    for key,g in [('Df',D),('Nf',N)]:
        assert M.trim(M.pscale(list(map(int,g)),reference['Df'][-1]))==M.trim(reference[key]),key
    return reference
def s3(D,st):
    a,b=S[D[1::2]],S[D[::2]]
    b=(b^mul(a,b[-1]))[:-1]  # D is monic
    fails=np.zeros(D.shape[1],dtype=bool)
    for i,k in enumerate(places()):
        for j in range(2):
            u,_=divmod2(a,k); w,_=divmod2(b,k)
            p,h=ratio(u,w,k)
            first=(h==0)&~fails
            if first.any():st[f's3_zero_{i}_{j}']+=int(first.sum())
            fails |= h==0
            P=mul(p,I[h])
            r,g=divmod2(a^pencil(b,P),k)
            assert not r[:,~fails].any()
            a,b=b,g
    assert len(b)==1
    st['s3_zero_leaf']+=int(((b[0]==0)&~fails).sum())
    return fails|(b[0]==0)
def test(t,m,rng,st,slots,witnesses,checks):
    A,D,xs,es=word_sample(t,m,rng)
    for j in range(min(checks,m)):
        scalar_check(A[:,j],D[:,j],xs[:,j],es[:,j])
        st['scalar_reference_matches']+=1
    cf=s3(A,st)
    st['S3_singular_inputs']+=int(cf.sum())
    dead=np.zeros(m,dtype=bool); lost=dead.copy(); worse=dead.copy()
    for i in range(33):
        k=M.kappa((i+1)//2)
        y,T=divmod2(A,k); d0,B=divmod2(D,k)
        adj,h=ratio(y,d0,k)
        pp=mul(adj,I[h])
        rem,Q=divmod2(A^pencil(D,pp),k)
        first_bad=rem.any(axis=0)&~worse
        worse|=first_bad
        zero=(h==0)&~worse
        disappear=zero & Q.any(axis=0)
        if disappear.any() and str(i) not in witnesses:
            at=int(np.flatnonzero(disappear)[0])
            witnesses[str(i)]=dict(weight=int(t),label_x=xs[:,at].tolist(),value=es[:,at].tolist(),
                slot=i,kappa=k,A=A[:,at].tolist(),D=D[:,at].tolist(),
                residue_A=y[:,at].tolist(),residue_D=d0[:,at].tolist(),
                quotient_at_inv0=Q[:,at].tolist(),quotient_with_raw_norm=[0]*len(Q))
        # Testing the corrected identity with the everywhere-unit factor.
        unit=h^(h==0).astype(np.int32)
        proj=mul(T,unit)^pencil(B,adj)
        proj[0]^=mul(adj[1],d0[1])
        assert np.array_equal(proj,mul(Q,unit))
        assert np.array_equal(adj,mul(pp,unit))
        st['local_unit_repaired_identities']+=m
        slots[i]['zeros']+=int(zero.sum());slots[i]['lost_tail']+=int(disappear.sum())
        slots[i]['nondivisible']+=int(first_bad.sum())
        dead|=zero;lost|=disappear
        A,D=D,Q
    st['S2_remainder_defects']+=int(worse.sum())
    st['inputs_with_zero_norm']+=int(dead.sum())
    st['inputs_with_lost_tail']+=int(lost.sum())
    st['lost_on_regular_equations']+=int((lost&~worse&~cf).sum())
    st['regular_equations']+=int((~worse&~cf).sum())
    return dict(n=m,zeros=int(dead.sum()),lost=int(lost.sum()),nondivisible=int(worse.sum()),s3_singular=int(cf.sum()))
def main():
    seed=0x76D310
    n=102400
    p=weights()
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=n,p=p),minlength=36)
    assert not hist[:17].any(), 'outside padded-model support, do not silently filter'
    stats=collections.Counter(); bywt={}; witnesses={}
    slots=[dict(slot=i,r=34-i,zeros=0,lost_tail=0,nondivisible=0) for i in range(33)]
    for t,count in enumerate(hist):
        if not count:continue
        row=collections.Counter()
        for start in range(0,int(count),4096):
            row.update(test(t,min(4096,int(count)-start),rng,stats,slots,witnesses,8 if start==0 else 0))
        bywt[t]=dict(row)
    assert sum(r['n'] for r in bywt.values())==n
    # r unrestricted coefficients of T, r-1 of B form an injective flattening.
    lower=sum(2*r-1 for r in range(2,35))
    assert lower==1155
    verified=dict(seed=seed,n=n,source="ideal monic padding on the regular word path, no circuit",
                  distribution="eq. 42, m=4095, b=12, r=2016, l=35, independent nonzero labels",
                  expected_weight=float(p@np.arange(36)),observed_weight=float(hist@np.arange(36)/n),
                  pmf=p.tolist(),totals=dict(stats),slots=slots,by_weight=bywt,
                  observations="The input pair has a common public scale fixed to monic. No residual masks sampled. The condition tested is homogeneous.",
                  conditional_lower_bound_field_products=lower)
    result={'VERIFIED':verified,
            'PROJECTED':dict(tail_only_at_42T=42*lower,reference_return_static=36102,
                    excess_before_quotients=42*lower-36102,build_eligible=False)}
    (HERE/'projective.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'zero_witnesses.json').write_text(json.dumps(witnesses,indent=2)+'\n')
    print(n,dict(stats),bywt)
if __name__=="__main__":main()
