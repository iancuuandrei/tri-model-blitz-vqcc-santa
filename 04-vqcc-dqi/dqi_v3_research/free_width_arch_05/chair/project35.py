# SPDX-License-Identifier: Apache-2.0
"""Counterfactual cheap access vs. actual affine readout at the raw cuts.
Never count the moment oracle as a physical circuit."""
from local5 import *
from middle4 import Ledger,dotpair
from tree_ranks import append
def basis(m):
    # Two-position projection of the product of two length-m vectors.
    a,b=np.indices((m,m));a=a.ravel();b=b.ravel()
    V=np.eye(m,dtype=np.int32);c=Ledger()
    if m==1:
        y=np.stack((c.times('point',V[0,a],V[0,b]),np.zeros_like(a)))
    else:y=dotpair(c,'middle',V[:,a],V[:,b])
    eq(y,np.stack((a+b==m-1,a+b==m)).astype(np.int32))
    return c.counts()['products']
def project(s,m,d,q):
    # E = [d S]_(2m), X=E/d, H=X+z² d q X².
    h=2*m;t=s[h:h+4];u=s[:h]
    a=sq(d[1:])
    w=blank(4,t.shape[1])
    for p in (0,1):
        v=u[p::2][::-1]
        w[p]=np.bitwise_xor.reduce(mul(a,v),axis=0)
        if m>1:w[p+2]=np.bitwise_xor.reduce(mul(a[1:],v[:-1]),axis=0)
    ri=sq(I[d[0]])
    delta=w.copy()
    delta[:2]=mul(w[:2],ri)
    delta[2:]=mul(w[2:]^mul(sq(d[1]),delta[:2]),ri)
    X=t^delta
    ab=prod(d[:2],q[:2])[:2]
    H=X.copy();H[2:]^=mul(ab,sq(H[0]))
    back=H.copy();back[2:]^=mul(ab,sq(back[0]))
    eq(back^delta,t)
    return X,H,delta
def populations(src):
    hits={m:0 for m in range(1,35,2)}
    hh=Hs(*[str(m) for m in hits])
    for pos,s in pieces(src,4096):
        d=homogeneous(s.shape[1]);q=d[:0];e=s
        for m in range(1,36):
            good=e[0]!=0
            if not good.any():break
            s=s[:,good]
            d,q,e=ag.forward(d[:,good],q[:,good],e[:,good],1)
            if m in hits:
                X,H,_=project(s,m,d,q)
                eq(X,ag.solve(e,d,4))
                eq(H,ag.solve(e[:4]^cut(sh(prod(q[:2],sq(e[:1])),2),4),d,4))
                hits[m]+=s.shape[1];hh[str(m)].update(canonical_bytes(H))
    return dict(rows=len(src),hits=hits,forward_errors=0,reverse_errors=0,hashes=hexes(hh))
def ranks(s):
    idx=np.arange(99000,102400);s=s[idx].T.astype(np.int32)
    d=homogeneous(len(idx));q=d[:0];e=s
    states={0:(s,d,q)}
    for m in range(1,36):
        f=e[0]!=0
        idx=idx[f];s=s[:,f]
        d,q,e=ag.forward(d[:,f],q[:,f],e[:,f],1)
        for k,r in states.items():states[k]=tuple(u[:,f] for u in r)
        if m%2 and m<35:states[m]=(s,d,q)
    assert len(idx)>=2048;out={}
    for m in range(1,35,2):
        s,d,q=[u[:,:2048] for u in states[m]]
        X,H,delta=project(s,m,d,q)
        state=ag.encode(d,q,s[2*m:])
        t=I[d[:1]];ref=np.vstack((state,t)).astype(np.uint16)
        p={};append(p,ref)
        def joint(extra):
            b=p.copy();append(b,extra.astype(np.uint16))
            return len(b)
        single=delta[:1];pair=delta[:2]
        out[m]=dict(base=len(p),raw=joint(s[:2*m]),one=joint(single),two=joint(pair),
          four=joint(delta),post=joint(H^s[2*m:2*m+4]),D1=joint(d[:2]),state_sha=sha(ref))
    return dict(sample=2048,from_regular_35=len(idx),idx_sha=sha(idx[:2048].astype('<u4')),table=out)
def main():
    fast='--fast' in sys.argv
    src=source()
    table={m:dict(correction=2*basis(m),forward_scale=6,shear=5 if m>1 else 2) for m in range(1,35,2)}
    # m=1, q is the initial one on this branch, so two scaled entries.
    totals={k:sum(r[k] for r in table.values()) for k in ('correction','forward_scale','shear')}
    assert totals==dict(correction=610,forward_scale=102,shear=82)
    witness=ranks(src)
    print('VERIFIED',totals,[(m,k['base'],k['raw'],k['four']) for m,k in witness['table'].items()],flush=True)
    stats={}
    for tag,a in [('directed',extras()),('historical',src[102400:]),('weighted',src[99000:102400] if fast else src[:102400])]:
        v=populations(a);stats[tag]=v
        print('VERIFIED',tag,v['hits'],flush=True)
    if fast:return
    taps=84*sum(totals.values())
    proxy=2*sum(max(0,x['raw']-888) for x in witness['table'].values())
    fixed=91194
    scenarios={}
    for name,cost in [('moments_free',0),('access_proxy',proxy),('access_proxy_17_controls',proxy+17*138)]:
        T=fixed+taps+cost
        scenarios[name]=dict(front_T=T,score_B=score(889,T+COST+S3),margin_290=entry_budget(889,290)['DN_exclusive_T']-T)
    print('PROJECTED',scenarios)
    done5('project35',dict(cohorts=stats,witness=witness,multiplications=table,totals=totals,scope='Word projection from original raw prefix, fully regular histories only. Bilinear maps checked on all field coefficient basis pairs.'),
     dict(terms=dict(edge_and_rows=fixed,offsets=taps,access_proxy=proxy),scenarios=scenarios,
        caveat='Classical oracle reuses the original raw prefix. Proxy is not an achievable schedule. Controls and endpoint remain conditional.',
        complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
