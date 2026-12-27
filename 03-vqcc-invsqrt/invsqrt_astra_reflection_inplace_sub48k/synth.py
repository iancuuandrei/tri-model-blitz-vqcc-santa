# SPDX-License-Identifier: Apache-2.0
"""Generate care-set Boolean networks for recovering redundant prefix bits."""
import itertools,math,json,sys
from pathlib import Path
from functools import reduce
from operator import xor
def qterms(cols):
    yield from ((x,1<<i) for i,x in enumerate(cols))
    for k,(i,j) in enumerate(itertools.combinations(range(1,len(cols)),2)):
        yield cols[i]&cols[j],1<<(len(cols)+k)
def makebasis(data):
    q={}
    for v,m in data:
        while v:
            p=v.bit_length()
            if p not in q:q[p]=(v,m);break
            x,d=q[p]
            v^=x;m^=d
    return q
def solve(basis,v):
    ans=0
    while v:
        key=v.bit_length()
        if key not in basis:return None
        a,m=basis[key]
        ans^=m;v^=a
    return ans
def factor(mask,n):
    gain=mask&((1<<n)-1)
    pairs={(i,j) for k,(i,j) in enumerate(itertools.combinations(range(1,n),2)) if mask>>(n+k)&1}
    ops=[]
    while pairs:
        i,j=min(pairs)
        L=[a+b-i for a,b in pairs if i in (a,b)]
        R=[a+b-j for a,b in pairs if j in (a,b)]
        for a,b in itertools.product(L,R):
            if a==b:gain^=1<<a
            else:pairs.symmetric_difference_update([tuple(sorted((a,b)))])
        ops.append((sum(1<<x for x in L),sum(1<<x for x in R)))
    return gain,ops
def run(rows,inputs,budget=2):
    vals={}
    for bits,bit in rows:
        if bits in vals and vals[bits]!=bit:return
        vals[bits]=bit
    n=len(inputs)+1
    cols=[(1<<len(vals))-1]+[sum((v>>j&1)<<i for i,v in enumerate(vals)) for j in range(n-1)]
    y=sum(t<<i for i,t in enumerate(vals.values()))
    def affine(c,m):return reduce(xor,(v for j,v in enumerate(c) if m>>j&1),0)
    def test(C,prep):
        m=solve(makebasis(qterms(C)),y)
        if m is None:return
        g,ops=factor(m,len(C))
        out=affine(C,g)
        for a,b in ops:out^=affine(C,a)&affine(C,b)
        assert out==y
        return dict(inputs=inputs,linear=g,prep=prep,ops=ops,rows=len(vals),price=len(prep)+len(ops))
    a=test(cols,[])
    if a or budget==0:return a
    masks=[m<<1 for m in range(1,1<<(n-1)) if m.bit_count()<=2]
    masks.sort(key=int.bit_count)
    candidates=[]
    for a,b in itertools.combinations(masks,2):
        if a&b:continue
        u=affine(cols,a)&affine(cols,b)
        p=test(cols+[u],[(a,b)])
        if p:candidates.append(p)
        if p and p['price']<=2:break
    if candidates:return min(candidates,key=lambda x:x['price'])
def cases(kind,i,p,w):
    # i=0 is the highest bit. d_j = n[21-j], r_j and y_j are fractional.
    H=1<<(p-2)
    if kind=='y':
        inputs=['d'+str(j) for j in range(p)]+['next']
    else:
        inputs=['d'+str(j) for j in range(i+1,p)]+[kind+str(j) for j in range(w)]
    rows=set()
    for a in range(H,4*H):
        lo=a/H;hi=(a+1)/H
        if kind=='r':
            lower=math.sqrt(lo);upper=math.sqrt(hi)
        else:
            lower=2/math.sqrt(hi);upper=2/math.sqrt(lo)
        for b in range(max(1<<w,int((lower-2e-6)*(1<<w))),min(2<<w,int((upper+2e-6)*(1<<w))+1)):
            D=[a>>(p-j-1)&1 for j in range(p)]
            S=[b>>(w-j-1)&1 for j in range(w)]
            if kind=='y':x=D+[S[i+1]];y=S[i]
            else:x=D[i+1:]+S;y=D[i]
            rows.add((sum(v<<j for j,v in enumerate(x)),y))
    return sorted(rows),inputs
def synth(kind,i):
    results=[]
    for p in (range(2,10) if kind=='y' else range(i+2,min(9,i+6))):
        for w in ([i+2] if kind=='y' else range(1,8)):
            rows,names=cases(kind,i,p,w)
            if len(names)>9:continue
            val=run(rows,names,1)
            if val:
                results.append(val)
                break
        if results:break
    if not results:return None
    return min(results,key=lambda x:x['price'])
if __name__=='__main__':
    data={}
    for i in range(5):
        for kind in ['y','r','s']:
            net=synth(kind,i)
            data[kind+str(i)]=net
            print(kind,i,net,flush=True)
            Path('net.json').write_text(json.dumps(data,indent=2))
