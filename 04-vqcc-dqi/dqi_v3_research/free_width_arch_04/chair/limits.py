# SPDX-License-Identifier: Apache-2.0
"""Flatten the simultaneous numerator problem. Different right denominators
are treated as independent, the left residual is shared in the same cut.
No claim for relation-aware or non-bilinear circuits."""
from local4 import *
from pricepath import unit,leaf
from functools import lru_cache
def count(k,h,n,correction):
    # Rows (output index r,input word j) and columns A coefficients l.
    # A nonzero row is a coordinate vector e_l with l=h+r-j.
    valid={}
    for r in range(n):
        for j in range(h if correction else h+n):
            l=h+r-j
            if 0<=l<=k:valid.setdefault(l,[r,j])
    assert len(valid)==min(k,h+n-1) if correction else len(valid)==min(k+1,h+n)
    return valid
def screen(T):
    return dict(variable_T=T,score_B=whole3(T),room_290=budget3(889,290)-T,room_300=budget3()-T)
def family(nmax,shared18,minlong=4):
    @lru_cache(None)
    def visit(i,b):
        if i+1==b:return 2*leaf(i)-(6 if i==34 else 12),[],1
        opts=[];ways=0
        for k in range(i+1,b):
            n=2*(b-k)
            if k-i==1:
                if n>i:continue
                tleft,pl,w1=0,[],1
                cost=sum(unit(i,b))-(6 if i==18 else 12)
            else:
                if k-i<minlong or n>nmax or (shared18 and i!=18):continue
                l=visit(i,k)
                if not l:continue
                tleft,pl,w1=l
                cost=84*len(count(k,2*(k-i),n,False))
            r=visit(k,b)
            if not r:continue
            tright,pr,w2=r
            opts.append((tleft+tright+cost,pl+[[i,k,b,cost]]+pr))
            ways+=w1*w2
        if not opts:return None
        return (*min(opts),ways)
    t,path,ways=visit(18,35)
    return dict(forms=ways,tree=path,**screen(t+6084))
def main():
    joins=rec4('offsets')['VERIFIED']['joins'];n1=n2=extra=0
    hit={};rank=0
    for j in joins:
        i,k,b=j['start'],j['at'],j['end']
        assert i==18 and str(k) not in hit
        h=2*(k-i);n=2*(b-k)
        w=count(k,h,n,True);u=count(k,h,n,False)
        n1+=len(w);n2+=len(u);extra+=j['rank']['with_early_prefix_and_den']-888
        # The 26 derivative outputs refer to disjoint coordinates.
        hit[str(k)]=dict(length_h=h,n=n,correction_positions=list(w.values()),numerator_positions=list(u.values()))
        rank+=n
    assert (rank,n1,n2,extra)==(26,158,166,1704)
    base=67512
    rows={'corrections_only':screen(base+84*n1),'numerators_only':screen(base+84*n2),
       'separate_with_triangles':screen(base+84*n1+7752),
       'separate_with_triangles_and_access_proxy':screen(base+84*n1+7752+2*extra)}
    variants={str(n)+'_'+str(left):family(n,left) for left in [False,True] for n in (2,4,6,34)}
    assert variants['34_False']['forms']==72725
    print('VERIFIED',rank,n1,n2,extra,flush=True)
    print('PROJECTED',rows,[(k,v['forms'],v['variable_T'],round(v['score_B'],4)) for k,v in variants.items()])
    done4('limits',dict(witness=hit,correction_rank=n1,numerator_rank=n2,access_proxy_each=extra,
        scope='Independent variable polynomials in a GF-bilinear family. Proof by distinct coefficient pivots for the joint map. Does not bound the actual correlated states.'),
        dict(fixed_T=base,models=rows,numerator_tariff_by_family=variants,
            caveat='Tariffs use 42 T/M. Future inputs, division, accumulator, control and cleanup are free in the numerator-only screen. Leaf prices are extrapolations away from measured sites.',
            build=False,new_score=None,net_saving=None))
if __name__=='__main__':main()
