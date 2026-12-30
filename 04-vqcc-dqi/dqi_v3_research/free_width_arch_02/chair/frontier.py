# SPDX-License-Identifier: Apache-2.0
"""Exhaust all fixed partitions of the 17 ordinary right-hand advances.
A concession makes a selected pair of triangular actions cost nothing in
both senses, including any associated readout. It is not a proposed circuit."""
from base import *
from blocks import tri
def table():
    # m=18 after a unit jump. Store scaled adjacent cofactor internally.
    high=sum(2*m-1 for m in range(18,35))
    edges=17+34
    rows=high+edges
    assert (high,edges,rows)==(867,51,918)
    def pair(s,t,b):
        n=2*(b-t)
        return tri(n,s)+tri(n,t)
    transitions={}
    for s in range(18,35):
        for b in range(s+1,36):
            small=tuple(pair(j,j+1,b) for j in range(s,b-1))
            long=pair(s,b,35)
            assert all(x>0 for x in small)
            transitions[s,b]=small,long
    opt={};hits=collections.Counter();best={}
    for mask in range(1<<16):
        cuts=tuple(i for i in range(19,35) if mask>>(i-19)&1)+(35,)
        start=18;small=[];large=[]
        for end in cuts:
            inner,last=transitions[start,end]
            small.extend(inner)
            if last:large.append(last)
            start=end
        costs=sorted(small+large,reverse=True)
        assert len(costs)==16 and costs[0]<=97
        # The function of a free choice is additive in this price model.
        # For a given partition the best locations are the largest terms.
        price=rows+sum(costs)
        for k in range(17):
            if k:price-=costs[k-1]
            if k not in best or price<best[k][0]:
                best[k]=(price,cuts,costs[:k]);hits[k]=1
            elif price==best[k][0]:hits[k]+=1
    cap=lambda goal:entry_budget(goal=goal)['DN_exclusive_T']-94896
    def describe(k):
        n,program,gifts=best[k]
        price=84*n
        return dict(free_pairs=k,best_products_each=n,price_T=price,cuts=program,cooptimal=hits[k],
            free_products_each=gifts,B=score(889,COST+S3+94896+price),
            margin_300_T=cap(300)-price,margin_290_T=cap(290)-price)
    data=[describe(k) for k in range(17)]
    raw=read(ROUND/'receipts'/'blocks.json')['PROJECTED']['full_normal_optimum']
    assert data[0]['price_T']==raw['profile_averaged_T']==102228
    assert data[-1]['price_T']==84*rows
    assert data[1]['price_T']>=102228-97*84>cap(300)
    first={str(goal):next(row['free_pairs'] for row in data if row['price_T']<cap(goal)) for goal in [300,290]}
    grid=[]
    for q in range(889,1151):
        a=entry_budget(q)
        fixed=a['left_T']+28392+4284
        fees=[score(q,COST+S3+fixed+v['price_T']) for v in data]
        grid.append(dict(Q=q,cap_300=a['DN_exclusive_T']-fixed,
                         cap_290=entry_budget(q,290)['DN_exclusive_T']-fixed,fees=fees))
    winners=[min(grid,key=lambda x:x['fees'][k])['Q'] for k in range(17)]
    assert winners==[889]*17
    assert all(max(grid,key=lambda x:x[key])['Q']==889 for key in ('cap_300','cap_290'))
    return dict(widths=len(grid),winning_Q=winners,partitions=1<<16,fixed_high=high,fixed_edges=edges,max_pair_products=97,chargeable_pairs=16,
        accepted_each={str(goal):math.ceil(cap(goal)/84)-1-rows for goal in (300,290)}),dict(
          scope='Separate high rows and triangular rank model on the full normal path at 889 Q. Grants both directions for free at arbitrary chosen local or bulk transfer pairs. No coherent-control, gate or global lower-bound claim.',
          rows=data,first_under_B=first,net_saving=None,new_score=None,build=False)
def main():
    a,b=table()
    print('PROJECTED thresholds',a,b['first_under_B'],[(v['free_pairs'],v['price_T'],round(v['B'],5)) for v in b['rows']])
    write('frontier',dict(scope='Exact minimum of the stated conditional tariff over all fixed partitions and allowances.',
        source_hash=sha(source()),weighted=102400,historical=14,profile_used='full normal path only, not a population test',**a),b)
if __name__=='__main__':main()
