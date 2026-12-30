# SPDX-License-Identifier: Apache-2.0
"""Chained L12 stress tests. Each triple shares its center batch.
First solve the pair on the left. Force the shared center in the second
coset trace, using a distinct terminal subspace for each transition."""
from fallback import *
def triple(p,n,seed):
    name=f'chain{n}'
    q,e,w,o=load_file(C98)
    q=gauge(q,e)
    g,h=costs(Grid(p,q[N:],w,e),q[:N],o)
    # Choose width-three chains using the 20-dimensional placement proxy.
    # Actual syndrome and parity enforcement below always uses m16.
    a=15-(n//2)*3-(2 if n%2 else 0)
    pairs=[]
    for j in range(a,13,3):
        pairs.extend([(j+1,False),(j+2,True)])
    if n%2:pairs.append((14,False))
    assert len(pairs)==n
    q,e,g,h=arrange(q,e,g,h,{j:20 for j,_ in pairs},seed,3300,.16,1.)
    C=cost(q,g,h)*float(4e6*STEP**2)
    C[:N]*=.18
    layout={}
    out=q.copy()
    ix=rngs(len(q));rng=np.random.default_rng(seed)
    for j,frozen in pairs:
        if frozen:
            # There is exactly one admissible center value at each address.
            col=slice(5*j-5,5*j)
            src=i32(out[:,col]&63).long()
            C[:,col].fill_(1.e14)
            C[:,col].scatter_(2,src[:,:,None],0.)
        part=Part(j-1,j+1,16,seed,C,True)
        part.seed(out,ix,rng)
        part.retag(ix,rng)
        v,_=part.trace(ix,32)
        if frozen:assert np.array_equal(v[:,:5],out[:,col])
        out[:,part.sl]=v
        layout[j]=16
        check(out,layout)
        del part
    x=re.rawmodel(e)
    record(name+'_project',x,out,w,o,layout,seed=seed)
    u=co.decode(out[N:],e).reshape(*w.shape[:2],N)
    w=covariance(u,w,w.shape[-1],p.target,8)
    y=co.tensor(u,w)
    d=density(x.base,lambda z:(y@z)@y,x.d,n=430)
    o=-(y@d).reshape(len(w),-1)
    w,o=co.gap_retract(x,y,w,o)
    w,o=rotate(w,o,120)
    record(name+'_refit',x,out,w,o,layout)
def main():
    gate()
    compiled()
    p=Problem()
    for n in (10,9,8):
        if not Path(f'checks/chain{n}_refit.json').exists():
            triple(p,n,1129+n)
            flush()
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
