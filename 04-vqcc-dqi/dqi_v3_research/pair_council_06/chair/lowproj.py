# SPDX-License-Identifier: Apache-2.0
"""Check subset collisions for a straight projection of local coefficients, and characterize pivots."""
from fixtures import mul,save
from itertools import combinations
def coeff(labels,mul=mul):
    p=[1]
    for x in labels:
        p=[mul(x,a)^b for a,b in zip(p+[0],[0]+p)]
    return p[:-1]
def main():
    out=[]
    for width in (1,2,3,4):
        n=1<<width
        seen={};bad=0;z=0;ex=None;lead=[]
        for d in range(n):
            seen_high=set()
            for xs in combinations(range(1,n),d):
                vals=coeff(xs)
                key=tuple(y&(n-1) for y in vals)
                old=seen.get(key)
                if old is not None:
                    if not ex:ex=[old,xs,key]
                    bad+=1
                seen[key]=xs
                if d:seen_high.add(key[0]);z+=key[0]==0
            lead.append(len(seen_high))
        print("VERIFIED",width,bad,z,ex,lead)
        out.append(dict(width=width,nonempty_positive_polys=len(seen)+bad-1,collisions_with_length=bad,first=ex,zero_projected_constant=z,distinct_low_per_size=lead))
    save('lowproj.json',dict(scope="restricted to direct projection in the original power basis, positive distinct nonzero suffixes",rows=out))
if __name__=="__main__":main()
