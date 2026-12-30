# SPDX-License-Identifier: Apache-2.0
"""Folded Sylvester solve. Word references only. No degree or branch is supplied by the oracle."""
from pathlib import Path
import sys
ROOT11=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT11.parent/'free_width_arch_10'/'chair'))
from no_projection import *
from dataclasses import dataclass

def finish11(k,v,p):
    assert not p['build'] and p['net_saving'] is None and p['new_score'] is None
    if '--fast' in sys.argv:return
    q=ROOT11/'receipts'/(k+'.json')
    doc=dict(VERIFIED=v,PROJECTED=p)
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',k,digest(q),flush=True)

@dataclass
class Op:
    name:str
    source:list
    dest:list
    multiplier:object
    first:int=0

def sectors(a,b):
    # The leading A term can be dropped because Bez(B,A+cB) = Bez(B,A).
    def descend(r,q,c,ix):
        if not len(c):
            yield ix,r,q
            return
        for k,g in groups(degree(c)):
            rr=[v[:,g] for v in r];qq=[u[:,g] for u in q]
            if k<0:
                assert not rr[-1][:-1].any()
                yield ix[g],rr,qq
            else:
                d=c[:k+1,g]
                f,y=divide_one(rr[-1],d)
                yield from descend(rr+[d],qq+[f],y,ix[g])
    yield from descend([b],[],rem(a,b),np.arange(b.shape[1]))

def interval(a,b):return list(range(a,b))

def program(r,q,split=None):
    n=len(r[0])-1
    d=[n]+[len(v)-1 for v in r]+[0,0]
    m=len(r)
    if split is None:
        split=min(range(m),key=lambda i:abs(d[i+1]+d[i+2]-n))
    assert 0<=split<m
    # T^-1. Each row is a whole multiply-add of the current remainder and a digit block.
    ops=[];digits=[]
    for i,R in enumerate(r):
        a,b,c=d[i:i+3]
        assert a>=b>=c and a>c
        w=interval(b+c,b+a);digits.append(w)
        for h in range(a-c-1,-1,-1):
            t=w[h]
            ops.append(Op('scale',[],[t],R[-1]))
            # Adjust only the upper triangle of the current digit group.
            for l in range(max(0,h-b),h):
                ops.append(Op('head',[t],[w[l]],R[b-h+l:b-h+l+1]))
        if b:
            ops.append(Op('sweep',w,interval(c,c+b),R[:b]))
    # No operation on the low s words, which map to the missing remainder 0.
    digits.append(interval(0,d[-3]))
    assert sorted(sum(digits,[]))==list(range(2*n))
    cut=len(ops)
    left=[];right=[]
    for i in range(split+1):
        a,b,c=d[i:i+3]
        target=digits[i]+right
        if i and left:
            ops.append(Op('upper',left,target[b-c:],q[i-1]))
        left,right=target,left
        assert (len(left),len(right))==(n-c,n-b)
    lo=[];hi=[]
    for i in range(m,split,-1):
        a,b,c=d[i:i+3]
        t=hi+digits[i]
        if i<m and lo:ops.append(Op('lower',lo,t,q[i-1]))
        lo,hi=t,lo
        assert (len(lo),len(hi))==(a,b)
    # Coordinates on the central two remainders. J exchanges and reverses the halves.
    upper=hi+left;lower=lo+right
    assert len(upper)==len(lower)==n
    assert sorted(upper+lower)==list(range(2*n))
    return ops,upper,lower,split,cut

def count_ops(ops):
    cc=Counter()
    for x in ops:
        if x.name in ('head','scale'):cc[x.name]+=1
        else:
            assert x.first==0 and set(x.source).isdisjoint(x.dest)
            k=min(len(x.source),len(x.dest));r=min(len(x.multiplier),len(x.dest))
            cc[x.name]+=min(k*r,k+r-1)
    return cc

def apply_ops(w,ops,transpose=False,invert=False):
    for o in (reversed(ops) if transpose!=invert else ops):
        if o.name=='scale':
            i=o.dest[0];w[i]=mul(w[i],o.multiplier if invert else I[o.multiplier]);continue
        for k,v in enumerate(o.multiplier):
            count=min(len(o.source),len(o.dest)-k)
            if count<=0:break
            x,y=o.source[:count],o.dest[k:k+count]
            if transpose:x,y=y,x
            w[y]^=mul(w[x],v)

def mix(words,ops,x,y,reverse=False):
    w=words.copy()
    apply_ops(w,ops,reverse,reverse)
    # transpose when reverse selects L^{-T} followed by L^{-1}.
    w[x+y]=w[y[::-1]+x[::-1]]
    apply_ops(w,ops,not reverse,reverse)
    return w

def execute(D,P,stats,patterns,cover_cuts=False):
    # The physical order of RHSs is U,V. S J S^T = offdiag(H,H).
    # Our answer before swapping is Yv,Yu.
    x=ref.sqrt_table[D];a=x[::2];b=x[1::2]
    p=ref.sqrt_table[P];T=mul(p[-1],I[b[-1]]);U=p[:34:2]^mul(b[:17],T);V=p[1:34:2]
    L=blank(35,len(T));L[-1]=T
    for ix,r,q in sectors(a,b):
        W=np.vstack((U[:,ix],V[:,ix]))
        ops,alpha,beta,split,cut=program(r,q)
        n=W.shape[1];key=','.join(str(len(v)-1) for v in r)
        patterns[key]+=n
        t=mix(W,ops,alpha,beta)
        V1,U1=t[:17],t[17:]
        eq(apply_pair(a[:,ix],b[:,ix],U1,V1)[0],W[:17])
        eq(nf.bezout_apply_words(b[:,ix],a[:,ix],V1),W[17:])
        back=mix(t,ops,alpha,beta,True)
        eq(back,W)
        L[:34:2,ix]=V1;L[1:34:2,ix]=U1
        if cover_cuts:
            for i in range(len(r)):
                u,z,f,_,k=program(r,q,i)
                eq(mix(W,u,z,f),t)
                stats['cut_checks']+=n
        stats['rows']+=n;stats['singular']+=n*(len(r[-1])>1)
        stats['gaps_above_one']+=n*sum(len(j)>2 for j in q)
        stats['max_gap']=max(stats['max_gap'],max((len(j)-1 for j in q),default=0))
        stats['zero_or_monomial']+=n*(len(r)==1)
    K=dw.apply(D,L)
    P2,L2=reverse_raw(D,K);eq(P,P2);eq(L,L2)
    return K,L

def comparisons():
    # Nominal operation counts at full degree with ordinary pivots. The
    # upper polynomials are truncated before entering the convolution.
    r=[np.ones((k+1,1),np.int32) for k in range(17,-1,-1)]
    q=[np.ones((2,1),np.int32) for _ in range(17)]
    costs=[]
    for i in range(18):
        ops,x,y,cut,g=program(r,q,i);prices=count_ops(ops)
        costs.append(dict(cut=i,products=sum(prices.values()),by_kind=dict(prices)))
    return costs

def main():
    check7();quick='--fast' in sys.argv
    rows,p=dw.data()
    start=0;report={}
    for name,length in (('historical',14),('directed',664),('weighted',102400)):
        take=512 if quick and name=='weighted' else length
        stat=Counter();hh=Hs('folded','L','canonical');patterns=Counter()
        for pos in range(start,start+take,4096):
            sl=slice(pos,min(pos+4096,start+take))
            d=rows[sl,:36].T.astype(np.int32);P=p[sl].T.astype(np.int32)
            want=rows[sl,71:].T.astype(np.int32)
            K,L=execute(d,P,stat,patterns,name!='weighted')
            stat['different_representative']+=pop((K!=want).any(axis=0))
            for h,idx in groups(first(d)):
                eq(rem(K[:,idx]^want[:,idx],d[h:,idx]),blank(35-h,len(d[0,idx])))
            for t,z in zip(hh.values(),(np.vstack((d,K)),L,np.vstack((d,want)))):t.update(canonical_bytes(z))
        start+=length;hs=hexes(hh)
        report[name]=dict(counts=dict(stat),hashes=hs,patterns=dict(patterns),failed=0)
        if not quick:assert hs['canonical']==read(R9/'receipts'/'dual35.json')['VERIFIED']['cohorts'][name]['hashes']['all_D_K']
        print('VERIFIED',name,dict(stat),'shapes',len(patterns),flush=True)
    costs=comparisons();print('COST MODEL',min(costs,key=lambda r:r['products']),flush=True)
    finish11('fold',dict(cohorts=report,scope='Folded Sylvester solve and exact inverse on words. All remainder drops and all stops.'),
          dict(build=False,new_score=None,net_saving=None,full_Q=None,full_T=None,
               ordinary_products_per_triangular_leg=costs,
               missing=['denominator updates, field inversions, controllers, width and HMR','all integration']))
if __name__=='__main__':main()
