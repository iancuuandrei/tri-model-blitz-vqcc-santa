# SPDX-License-Identifier: Apache-2.0
"""Integer-arithmetic packing, puncturing, and bounded-radius Plotkin certificates."""
import json
from pathlib import Path
from math import comb
from functools import cache
@cache
def ball(n,t):return sum(comb(n,j) for j in range(t+1))
def obstruction(r,k,d):
    # Every active cross matrix has binary rank <=2. The output masks therefore
    # form a binary linear code with the indicated distance requirement.
    if r<k:return {'reason':'dimension'}
    gr=sum((d+(1<<j)-1)>>j for j in range(k))
    if r<gr:return {'reason':'Griesmer','limit':gr}
    for drop in range(d):
        n=r-drop;D=d-drop
        if n<k or ball(n,(D-1)//2)>1<<(n-k):
            return {'reason':'Hamming','drop':drop}
        # For a ball with centre translated to zero, let its M words have
        # column weights w_i, sum w_i <= M t. Sum of ordered-pair distances
        # = 2 sum w_i(M-w_i) <= 2 M^2 t(1-t/n). Compare to D M(M-1).
        for t in range((D+1)//2,n//2+1):
            den=n*D-2*t*(n-t)
            if den<=0:break
            limit=n*D//den
            if (ball(n,t)<<k)>limit<<n:
                return {'reason':'ball-Plotkin','drop':drop,'radius':t,'limit':limit}
    return None
def bound(k,d):
    r=k
    while obstruction(r,k,d):r+=1
    return dict(k=k,d=d,lower=r,excluded_length=r-1,reason=obstruction(r-1,k,d))
if __name__=='__main__':
    b={s:bound(k,d) for s,k,d in [('4',2,1),('8',3,2),('16',4,2),('64',6,3),('wronskian',24,6),
                                   ('convolution2',72,12),('hankel2',48,24),('convolution3',120,12),('hankel3',72,36)]}
    print(json.dumps(b,indent=2))
    (Path(__file__).parent/'results/bounds.json').write_text(json.dumps(b,indent=2)+'\n')
