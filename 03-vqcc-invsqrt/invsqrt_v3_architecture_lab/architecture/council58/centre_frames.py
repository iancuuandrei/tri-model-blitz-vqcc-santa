# SPDX-License-Identifier: Apache-2.0
"""Gray update boundaries. Search orders of the six quotient rows.
Give each lookup all 7 divisor bits and the top k bits of the changing
residue. Independently estimate the minimum degree on each care set.
"""
from centre_stream import *
from centre_bound import bits,combinations

def deg(key,target,n):
    """Minimum degree on an incomplete truth table by GF(2) interpolation."""
    select,which=np.unique(key,return_index=True)
    rhs=bits(target[which]);cols=[bits((select>>i)&1) for i in range(n)]
    one=(1<<len(select))-1
    span={}
    def reduce(z):
        while z:
            p=z.bit_length()-1
            q=span.get(p)
            if q is None:break
            z^=q
        return z
    for degree in range(8):
        for js in combinations(range(n),degree):
            z=one
            for j in js:z&=cols[j]
            z=reduce(z)
            if z:span[z.bit_length()-1]=z
        rhs=reduce(rhs)
        if not rhs:return degree
    return 8

def run():
    from itertools import permutations
    a=cache();u=a['u'].astype(np.int64)^a['f'];v=a['q'].astype(np.int64)-128
    idx=np.unique((v<<9)+((u>>11)&511));v=idx>>9;u=((idx%512)^256)-256
    d=257+2*v;h=(32768+(u>>1))//d
    width={}
    for mask in range(64):
        r=(u-192*d-(2*(h&mask)-mask)*d)&1023
        start=[i for i in range(6) if mask>>i&1] or [6]
        end=[i for i in range(6) if not mask>>i&1] or [6]
        pending={(i,j)for i in start for j in end}
        for k in range(11):
            idx=(v<<k)+(r>>(10-k))
            # At any fixed v at most two consecutive H values are possible.
            z=np.zeros(128<<k,np.uint8)
            np.bitwise_or.at(z,idx,1<<(h&1).astype(np.uint8))
            bad=np.flatnonzero(z==3)>>k
            hmin=np.full(128,999);np.minimum.at(hmin,v,h)
            flips=np.unique((hmin[bad]^(hmin[bad]+1))&63)
            good=[(i,j)for i,j in pending if not np.any(((flips>>i)^(flips>>j))&1)]
            for i,j in good:
                width[mask,i,j]=k;pending.remove((i,j))
            if not pending:break
    hist=[0]*12;forward=[0]*12;best=100;candidates=[]
    for order in permutations(range(6)):
        mask=0;prev=6;cost=[]
        for j in order+(6,):
            k=width.get((mask,prev,j),11)
            cost.append(k)
            mask|=1<<j;prev=j
        hist[max(cost)]+=1;forward[max(cost[:-1])]+=1
        score=sum(cost) if max(cost)<11 else 1000
        if score<best:candidates=[];best=score
        if score==best:candidates.append((order,cost))
    trials=[]
    for j in range(5,-1,-1):
        m=64-(2<<j)
        r=(u-192*d-(2*(h&m)-m)*d)&1023
        delta=((h>>j)^(h>>(j+1)))&1
        results=[]
        for k in range(1,7):
            key=(v<<k)+(r>>(10-k))
            results.append(deg(key,delta,7+k))
        trials.append(results)
        print(j,results,flush=True)
    lb=[sum(max(0,x-1)for x in col)for col in zip(*trials)]
    doc=dict(orders=720,histogram_peak_k_with_erase=hist,histogram_peak_k_before_erase=forward,
        impossible_index=11,best_total_k=best,minimizers=candidates,
        order=[5,4,3,2,1,0],k_columns=list(range(1,7)),minimum_degree=trials,
        lower_bound_separate_forward=lb,lower_bound_each_way_mirrored=[2*x for x in lb])
    print(doc,flush=True)
    save('frames.json',doc)
if __name__=='__main__':run()
