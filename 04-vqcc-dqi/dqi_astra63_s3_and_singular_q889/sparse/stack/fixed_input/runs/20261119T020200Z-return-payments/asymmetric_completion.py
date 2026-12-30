# SPDX-License-Identifier: Apache-2.0
"""Enumerate every binary rank-one outer product in the augmented asymmetric GF8 leaf span."""
from pathlib import Path
from functools import cache
import argparse,hashlib,json,random,time
from paired_field_tensor import P,F,forms,coords
from field_basis_exchange import outer
from free_potential_rank import basis
def rr(x,values):
    for j,v in values:
        if x>>j&1:x^=v
    return x
def span(xs):return [(j,x)for j,(x,_)in sorted(basis(xs).items(),reverse=True)]
@cache
def physical():
    return [sum(((F.mul(1<<i,1<<j)|(F.mul(1<<i,F.square(1<<j))<<12))>>k&1)<<(12*i+j)for i in range(12)for j in range(12))for k in range(24)]
def complete(input_):
    q=span(physical()+[outer(a,b)for a,b in input_]);rank=len(q)
    col=[[rr(outer(1<<i,1<<j),q)for j in range(12)]for i in range(12)]
    v=[0]*12;prev=0;found=[]
    for st in range(1,4096):
        a=st^(st>>1);ix=(a^prev).bit_length()-1;v=[x^y for x,y in zip(v,col[ix])];prev=a
        b={};ker=[0]
        for j,x in enumerate(v):
            c=1<<j
            while x:
                k=x.bit_length()-1
                if k not in b:b[k]=x,c;break
                y,z=b[k];x^=y;c^=z
            if not x:ker+= [z^c for z in ker]
        found.extend((a,k)for k in ker[1:])
    f=span([outer(a,b)for a,b in found]);return dict(union_rank=rank,rank_one_terms=len(found),rank_one_span=len(f),missing_target=len(span([rr(y,f)for y in physical()])),new_directions=sorted(set(found)-set(input_)))
def main(o):
    import paired_field_tensor as m
    m.TOWER_STEP=o.tower
    rng=random.Random(o.seed);pts=tuple([*range(8),8]);sizes=[]
    for i in range(o.count):
        common=tuple(sorted(rng.sample(pts,7)))if i else (0,1,2,3,4,5,8)
        twists={p:(rng.randrange(1,8),rng.randrange(1,8))for p in common}if i else {}
        fs=forms(tuple(set(pts)-set(common)),0,common,twists)[:49]
        if o.extra:
            ext=json.loads((P/'pairex_21990.json').read_text())['terms'];cand=[(a,b)for a,b,_ in ext if (a,b)not in fs];rng.shuffle(cand);fs+=cand[:o.extra]
        ans=complete(fs);ans.update(points=common,twists=twists);sizes.append(ans)
    out=dict(args=vars(o),results=sizes);(P/f'asymmetric_completion_{o.seed}.json').write_text(json.dumps(out,indent=1)+'\n');print([(e['union_rank'],e['rank_one_terms'],e['rank_one_span'],e['missing_target'])for e in sizes])
if __name__=='__main__':
    t=argparse.ArgumentParser();t.add_argument('count',type=int);t.add_argument('tower',type=int);t.add_argument('extra',type=int);t.add_argument('seed',type=int);main(t.parse_args())
