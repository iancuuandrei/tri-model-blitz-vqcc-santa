# SPDX-License-Identifier: Apache-2.0
"""Optimize legal paired suffix schedules before exact trellis fitting."""
from smart_code import *
def rearrange(q,e,g,h,layout,seed,iters=1600):
    # A row typically pays most of its syndrome with its cheapest three
    # or four words. Penalize duplicate useful words on a common lane.
    rng=np.random.default_rng(seed)
    par=sr._requirements(e)
    T=h/(1+(h/1e-6)**.45)
    v=T[N:].sum(0)
    s=T[:N].sum(0)
    order=sr.suffix_order(e,v/v.sum()+.30*s/s.sum())
    start=5*(min(layout)-1)
    choices=np.arange(start,75)
    def legal(ix):
        z=np.argsort(ix)
        return bool(np.all(z[par[par>=0]]<z[par>=0]))
    def rank(js,m):
        x=h[:,js]
        # Smooth inverse cost of matching checks with a fractional
        # active dimension. Combine the two positions of each lane.
        a,b=x[:,:5],x[:,5:]
        z=np.minimum(a,b)+1.e-21
        t=np.maximum(a,b)+1.e-21
        k=(30-m)
        c=np.sort(z,axis=1)
        # Discount one very weak direction by at most six bits.
        if k<=8:energy=(c[:,0]*c[:,1]*c[:,2])**(1/3.)
        elif k<=11:energy=(c[:,0]*c[:,1]*c[:,2]*c[:,3])**.25
        else:energy=np.prod(c,axis=1)**.2
        y=np.sort(np.hstack([z,t]),axis=1)
        mix=np.prod(y[:,:5 if k<10 else 7],axis=1)**(1./(5 if k<10 else 7))
        price=.58*energy+.42*mix
        # The nonlinear assignment can cheaply absorb outlying rows.
        def volume(p):return np.sum(p**.61)**(1./.61)
        return (volume(price[N:])+.20*volume(price[:N]))*(2**(.4*(k-10)))
    idx={j:slice(5*j-5,5*j+5) for j in layout}
    def loss(ix):return sum(rank(ix[sl],layout[j]) for j,sl in idx.items())
    old=loss(order)
    startval=old
    best=old,order
    for i in range(iters):
        a=int(rng.choice(choices))
        b=int(rng.integers(0 if i%4==0 else max(0,start-7),75))
        if a==b:continue
        ix=order.copy()
        ix[a],ix[b]=ix[b],ix[a]
        if not legal(ix):continue
        value=loss(ix)
        temp=startval*.035*(.001**(i/iters))
        if value<old or rng.random()<np.exp((old-value)/temp):
            old,order=value,ix
            if value<best[0]:best=value,ix
    val,order=best
    assert np.max(abs(co.decode(q,e)-co.decode(q[:,order],e[order])))<2.e-12
    log('allocation',layout=layout,seed=seed,ratio=float(val/startval),order=order.tolist())
    return q[:,order].copy(),e[order].copy(),g[:,order],h[:,order]
def main():
    os.environ['COUPLED_GPU']='1'
    p=Problem()
    f.plan=plan
    for arg in sys.argv[1:]:
        src,name,spec,seed=arg.split(',')
        layout={int(j):int(m) for j,m in (pair.split('-') for pair in spec.split('+'))}
        f.reorder=lambda q,e,g,h:rearrange(q,e,g,h,layout,int(seed),1350)
        f.encode(p,src,name,layout,int(seed))
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
