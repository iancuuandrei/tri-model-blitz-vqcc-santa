# SPDX-License-Identifier: Apache-2.0
"""Preserve high-cost rows in the M16 basis and alternate whole-sector
Hungarian reassignment with exact high- and low-table minimization."""
from followers import *
import shared_residue as sr
import followers as f
def schedule(q,e,g,h):
    # Reverse peeling avoids deferring a high-impact child of a cheap edge.
    T=h/(1+(h/1e-6)**.45)
    s=T[N:].sum(0)
    v=T[:N].sum(0)
    order=sr.suffix_order(e,s/s.sum()+.35*v/v.sum())
    assert np.max(abs(co.decode(q,e)-co.decode(q[:,order],e[order])))<2e-12
    return q[:,order].copy(),e[order],g[:,order],h[:,order]
def field_masks(seed,k):
    if k not in (8,10,12):return codes.masks(k,seed)
    # Pairwise complementary low-weight syndrome subspaces as in #101.
    rng=np.random.default_rng(seed)
    d=k//2
    red={4:19,5:37,6:67}[d]
    def mult(a,b):
        x=0
        while b:
            if b&1:x^=a
            a<<=1;b>>=1
            if a>>d:a^=red
        return x
    def add(span,z):
        x=z
        while x:
            t=x.bit_length()
            if t not in span:span[t]=x;return True
            x^=span[t]
        return False
    rows=[]
    for slope in rng.choice(1<<d,5,replace=False):
        span={};v=[]
        while len(v)<6:
            if len(v)<d:
                x=int(rng.integers(1,1<<d))
                z=x|(mult(x,int(slope))<<d)
            else:z=int(rng.integers(1,1<<k))
            if add(span,z):v.append(z)
        rows.append(v)
    return np.array(rows*2,'u2')
def tag_update(p,ix,low):
    n,S=p.shape
    zs=np.arange(S)
    banks=(n+15)//16
    part=np.zeros((banks,S))
    for j in range(16):
        ixj=ix[j::16]
        part[:len(ixj)]+=p[ixj[:,None],zs^low[j]]
    high=part.argmin(1)
    part=np.zeros((16,S))
    for j,v in enumerate(high):
        ixj=ix[j*16:j*16+16]
        part[:len(ixj)]+=p[ixj[:,None],zs^v]
    low=part.argmin(1)
    tags=np.repeat(high,16)[:n]^np.resize(low,n)
    return tags.astype('u2'),low
def plan(q,e,w,g,h,layout,seed):
    rng=np.random.default_rng(seed)
    r,b,c=w.shape
    n=len(q)
    blocks=[slice(0,76)]+[slice(76+i*b,76+(i+1)*b) for i in range(r)]
    plans=[]
    prices=[]
    assert all(j-1 not in layout for j in layout)
    for j,m in layout.items():
        k=30-m;sl=slice(5*j-5,5*j+5)
        P=field_masks(seed+7*j,k)
        price=codes.solve(q[:,sl],g[:,sl],h[:,sl],P,k,radius=14,floor=.08)
        price=price.astype('f4')
        price[:N]*=.12
        prices.append(price)
        plans.append((k,P,sl))
    # Keep one full low bank of difficult rows intact. Extra difficult
    # rows are distributed to distinct high banks where the shape permits.
    effort=sum(np.mean(x,axis=1) for x in prices)
    native=[p.argmin(1) for p in prices]
    best=None
    for start in range(2 if max(30-k for k in layout.values())<13 else 1):
        ix=np.arange(n)
        for sl in blocks:
            a=np.arange(n)[sl]
            order=a[np.argsort(-effort[sl])]
            if sl.start==0:
                hard=order[:16]
                other=order[16:]
                if start:hard=order[:32:2];other=np.r_[order[1:32:2],order[32:]]
                ix[:16]=hard
                seq=np.argsort(np.arange(len(other))%16,kind='stable')
                ix[16:N][seq]=other
            else:
                perm=rng.permutation(len(a))
                ix[sl][perm]=order
        low=[z[ix[:16]] for z in native]
        for it in range(8):
            tags=[]
            for j,p in enumerate(prices):
                y,low[j]=tag_update(p,ix,low[j])
                tags.append(y)
            old=ix.copy()
            score=0.
            for sl in blocks:
                M=sum(p[sl][:,y[sl]] for p,y in zip(prices,tags))
                dest=linear_sum_assignment(M.T)[1]
                ix[sl]=np.arange(n)[sl][dest]
                score+=M[dest,np.arange(len(dest))].sum()
            if best is None or score<best[0]:best=score,ix.copy(),tags
            if np.array_equal(old,ix) and it>=2:break
    score,ix,T=best
    out=q[ix].copy()
    cost=np.zeros(n)
    for (k,P,sl),y in zip(plans,T):
        out[:,sl],d=codes.solve(q[ix,sl],g[ix,sl],h[ix,sl],P,k,y,radius=14,floor=.08)
        cost+=d
    w2=w.reshape(-1,c)[ix[N:]-N].reshape(w.shape)
    ranks=audit(out)
    assert all(ranks['M16'][j]<=m for j,m in layout.items())
    log('trellis',seed=seed,layout=layout,rank=ranks['M16'],proxy1=float(cost[:N].sum()*STEP**2*1e6),proxy2=float(cost[N:].sum()*STEP**2*4e6))
    return out,w2
def main():
    os.environ['COUPLED_GPU']='1'
    p=Problem()
    f.plan=plan
    initial=f.reorder
    for arg in sys.argv[1:]:
        src,name,layout,seed,method=arg.split(',')
        f.reorder=schedule if method=='reverse' else initial
        if method=='residue':
            import residue
            residue.shared(p,src,name,int(layout))
        else:
            f.encode(p,src,name,{int(j):int(m) for j,m in (pair.split('-') for pair in layout.split('+'))},int(seed))
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
