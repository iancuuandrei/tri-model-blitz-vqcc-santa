# SPDX-License-Identifier: Apache-2.0
"""Do the two extra, non-ordered pairs actually share a product space?"""
import csv,json,collections
from pathlib import Path
from fanout import inv,inc,plus,scale
from ir import reduce,K
from equations import rep
from bind import dump
def parse(x):return tuple(int(w,16) for w in x.split('.'))
def main():
    calls=list(csv.DictReader(open('algebra.csv')))
    pairs=collections.defaultdict(list);out=[]
    for r in calls:pairs[r['product']].append(r)
    for v in pairs.values():
        if len(v)<2:continue
        i,j=v
        same=sorted([i['ordered_A'],i['ordered_B']])==sorted([j['ordered_A'],j['ordered_B']])
        u=dict(stage=i['stage'],first=int(i['id']),last=int(j['id']),kind=i['kind'],ordered=same,intersection=None,output_scale=None)
        if not same:
            assert i['kind']==j['kind']=='K12'
            X,Y=[inv([a for a,b,w in K],parse(i['ordered_'+s])) for s in 'AB']
            Z,W=[inv([a for a,b,w in K],parse(j['ordered_'+s])) for s in 'AB']
            assert X==Z
            p,solve=rep(Y)
            a=tuple(solve(x) for x in W)
            # If scaled by c, the first column of the linear transform equals c.
            c=sum((m&1)<<h for h,m in enumerate(a))
            assert scale(c,Y)==W and c!=0
            u['output_scale']=c
            # Reconstruct the two bilinear tensors in common factor coordinates.
            def matrix(left,right):
                _,f=rep(X);_,g=rep(Y);z=[0]*12
                for l,r,(_,_,v)in zip(left,right,K,strict=True):
                    x=f(l);y=g(r)
                    m=sum(y<<(t*12)for t in range(12) if (x>>t)&1)
                    for t in range(12):
                        if (v>>t)&1:z[t]^=m
                return z
            m,n=[matrix(*(parse(k['ordered_'+s])for s in 'AB'))for k in (i,j)]
            assert scale(c,m)==tuple(n) and len(reduce(m+n))==12
            u['intersection']=12
        out.append(u)
    assert len(out)==17
    dump('cross.csv',out)
    print([x for x in out if not x['ordered']])
if __name__=='__main__':main()

