# SPDX-License-Identifier: Apache-2.0
"""In-place f -> f^(1+h) mod z^b by dyadic blocks.
The upper and lower halves of a block provide disjoint output and input.
The two inputs of a multiplication need not be disjoint.
"""
from series35 import *
@cache
def middle(m):
    # For p=0..m-1, sum_s A_s B_{m+p-s} in 2m-1 products.
    n=2*m-1
    V=np.ones((n,n),dtype=F.Z)
    for i in range(1,n):V[:,i]=mul(V[:,i-1],np.arange(n))
    W=F.invmat(V)
    T=V[:,:m]
    assert np.array_equal(F.lin(W,V),np.eye(n,dtype=F.Z))
    check=np.zeros((m,m,n),dtype=F.Z)
    terms=[]
    for j in range(n):
        a=T[j,::-1].copy();b=W[:,j].copy();out=T[j].copy()
        check^=mul(out[:,None,None],mul(a[None,:,None],b[None,None,:]))
        terms.append((tuple(map(int,a)),tuple(map(int,b)),tuple(map(int,out))))
    for p in range(m):
        for i in range(m):
            row=check[p,i]
            assert int(row.sum())==1 and row[m+p-i-1]==1
    return tuple(terms)
@cache
def pulled(u,w,t):
    # Scalar functional u after x -> w * x^(2^t).
    return sum(((int(x)&u).bit_count()&1)<<i for i,x in enumerate(mul(w,np.array(cols(t),dtype=F.Z))))
@cache
def pushed(w,o):return int(mul(w,o))
def joined(xs):
    return sum(int(x)<<(12*i) for i,x in enumerate(xs))
def eval_factor(t,xx,yy,zz):
    same=[];quad=[]
    for u,v,o in mulTerms[12]:
        a=joined([pulled(int(u),x,0) for x in xx])
        b=joined([pulled(int(v),y,t) for y in yy])
        c=joined([pushed(z,int(o)) for z in zz])
        if not (a and b and c):continue
        if a==b:same.append((a,c))
        else:quad.append((a,b,c))
    return tuple(quad),tuple(same)
@cache
def block_terms(t,m,offset,p):
    h=1<<t
    lo=[offset+p+h*i for i in range(m)]
    hi=[x+h*m for x in lo]
    inds=sorted(set(lo+list(range(1,2*m)))-{0})
    assert max(inds)<min(hi)
    quads=[];linear=[]
    for a,b,o in middle(m):
        left=dict(zip(lo,a));right=dict(enumerate(b,1))
        if left.get(0):
            for i,y in right.items():
                if not y:continue
                for j,z in enumerate(o):
                    if z:linear.append((i,hi[j],int(mul(z,mul(left[0],y)))))
        ex,lin=eval_factor(t,tuple(left.get(i,0) for i in inds),tuple(right.get(i,0) for i in inds),o)
        quads.extend(ex)
        assert not lin or all(a and b for a,b in lin)
        for u,w in lin:quads.append((u,u,w))
    # Combine the linear contribution first, no interaction with products.
    co=Counter()
    for i,k,a in linear:co[i,k]^=a
    return inds,hi,tuple(quads),[(i,k,a) for (i,k),a in co.items() if a]
class Grouped:
    def emit(self,s,f,back):
        n=len(f);assert not n&(n-1)
        events=[]
        def tree(t,o,l):
            h=1<<t
            if l<=h:return
            m=l//(2*h)
            tree(t,o+l//2,l//2)
            for p in range(h):events.append((t,m,o,p))
            tree(t,o,l//2)
        t=1
        while 1<<t<n:
            tree(t,0,n);t*=2
        for t,m,offset,p in reversed(events) if back else events:
            inds,hi,q,linear=block_terms(t,m,offset,p)
            h=1<<t
            direct=[(offset+p+h*i,m+j-i,o) for j,o in enumerate(hi) for i in range(m)]
            price=sum(42 if i!=k else sum(int(a!=b) for a,b,w in twisted(t)) for i,k,o in direct if i)
            if price<=sum(int(a!=b) for a,b,w in q):
                for i,k,o in direct:
                    if i:cross(s,f[i],f[k],f[o],t)
                    else:s.xor_linear_cols(f[k],f[o],cols(t))
                continue
            x=sum([f[i] for i in inds],[]);y=sum([f[i] for i in hi],[])
            assert set(x).isdisjoint(y)
            for i,k,a in linear:s.xor_linear_cols(f[i],f[k],tuple(map(int,mul(np.array(cols(t)),a))))
            for a,b,c in q:
                if a==b:
                    for i in g.bits(a):
                        for j in g.bits(c):s.cx(x[i],y[j])
                else:s.emit_mixed(x,y,[(a,b,c)])
def compare(quick):
    x,groups=gateset(quick)
    plan=Grouped()
    actual=active_test(quick,7,plan)
    bad=negative(x,7,plan)
    records=[highgate(x,t,plan=plan) for t in (10,9,8,7)]
    if not quick:
        base=read(HERE35/'receipts/series.json')['VERIFIED']
        assert groups==base['groups']
        for left,right in zip([actual]+records,[base['projected_input_gate']]+base['weighted_ports'],strict=True):
            for k in ('dot_sha','parity_sha','source_sha','peak_Q','hmr','rows','sign_lane_pairs'):
                assert left[k]==right[k]
            left['unblocked_T']=right['gate_T'];left['delta_T']=right['gate_T']-left['gate_T']
            assert left['delta_T']>=0
    return dict(groups=groups,weighted_ports=records,projected_input_gate=actual,negative=bad)
if __name__=='__main__':
    data=compare('--fast' in sys.argv)
    result('grouped',data,dict(scope='Physical high-side phase. No reversible preparation of the low projections assumed or included.'))
