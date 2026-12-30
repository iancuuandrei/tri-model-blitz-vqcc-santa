"""Price all low-word splits and test the direct, carry-free high map."""
from kernel import *
def estimate(x,m):
    k,q,p,u,*_=nu(x);t=p>>6;w0=W[t+4096]
    M=1<<m
    base=[(q,7),(np.minimum(k,7),3),(np.ones_like(k),1)]
    seq=split(t)
    low_input=(2*p*pow(3,-1,M)-sum(seq))%M
    low_output=(2*p*pow(3,-1,M)+w0)%M
    high=p>>(m-1)
    carry=(u>>m)-high
    assert np.array_equal(carry,(3*w0-(u%M)+M-1)//M)
    pre=base+[(high,20-m),(low_input,m)]
    post=base+[(high,20-m),(low_output,m)]
    lin=base+[(high,20-m),(u,m)]
    end=base+[(u,20)]
    def bound(s,e,add=[]):
        a,b,r=rank(s),rank(e),rank(s+e+add)
        return dict(start=a,end=b,span=r,fwd=r-a,rev=r-b,total=2*r-a-b)
    terms=[(carry,12-m)]
    return dict(E=bound(pre,post),lift=bound(lin,end),explicit=bound(lin,end,terms),live=rank(lin+terms)-1)
def degree():
    v=(W&1).copy()
    for i in range(13):
        b=v.reshape(-1,2,1<<i)
        b[:,1]^=b[:,0]
    witness=int(max(np.flatnonzero(v),key=lambda j:int(j).bit_count()))
    return dict(degree=witness.bit_count(),mask=witness)
def run():
    x=np.arange(1,32769,dtype=np.int64)
    x[255:]=np.random.default_rng(42).integers(256,N+1,len(x)-255)
    results=[];limit=read(HERE/'outer.json')['limit']
    for m in range(2,8):
        gates=measured(m)
        out=estimate(x,m)
        floor=gates['price']+out['E']['total']+out['lift']['total']
        floor_c=floor+out['explicit']['total']-out['lift']['total']
        data=dict(width=m,**out,gates=gates,bound=floor,explicit_bound=floor_c,
            cost_left=limit-gates['price'],gap_after_bound=limit-floor)
        results.append(data)
        print(m,gates['price'],floor,floor_c,out['live'],flush=True)
    save('sweep.json',dict(inputs=N,witnesses=len(x),limit=limit,rows=results,parity=degree()))
if __name__=='__main__':run()
