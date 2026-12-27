"""Balanced ternary indicators, local ancilla bounds, and symbolic branch checks. Pure Python."""
from itertools import combinations,product
from pathlib import Path
import json
def modes(q,L):
    N=3**L; t=(q+N//2)%N
    return [(t//3**j)%3-1 for j in range(L-1,-1,-1)]
def pair(t,u):return (int(t<0)^(int(t==0)&u),int(t>0)^(int(t==0)&u))
def two_clean(q,a,b):
    x,y,z,t=[q>>i&1 for i in range(4)]
    V=y&z
    W=x&(z^V)
    z2=1^x^y^z^t^W
    # Overwrite V. The first injection does not need its original value.
    D=V^(x&(y^z))^(z2&b)
    low=(t^y^D,z^x^W^D)
    debt=D^(y&z)^(x&(y^z))^(z2&b)
    # Recreate V, inject directly on W, then erase both.
    V=y&z
    H=W^((1^y^z^V)&a)
    high=(V^H,y^z^H)
    assert [high,low]==[pair(j,u) for j,u in zip(modes(q,2),(a,b))]
    for r in range(8):
        assert ((r&1)*debt)^((r>>1&1)*(H^(x&(z^V))^((1^y^z^V)&a)))^((r>>2)*(V^(y&z)))==0
def l2(q,a,b):
    x,y,z,t=[q>>i&1 for i in range(4)]
    v=y&z
    w=x&(z^v)
    B=x&(y^v) # combined into T at emission
    e2=1^x^y^z^t^w
    T=B^(e2&b)
    low=(t^y^v^w^T,z^x^v^T)
    e1=1^y^z^v
    H=w^(e1&a)
    high=(v^H,y^z^H)
    assert [high,low]==[pair(j,u) for j,u in zip(modes(q,2),(a,b))]
    # HMR in stack order on T, then H, then v, with CZ on the retained factors.
    for o in range(8):
        sign=(o&1)*(T^(x&(y^v))^(e2&b))
        sign^=((o>>1)&1)*(H^(x&(z^v))^(e1&a))
        sign^=((o>>2)&1)*(v^(y&z))
        assert not sign
    return high,low
def basis(cols):
    D={}
    for i,w in enumerate(cols):
        t=1<<i
        while w:
            x=w.bit_length()-1
            if x not in D:D[x]=w,t;break
            v,r=D[x];w^=v;t^=r
    def solve(w):
        t=0
        while w:
            x=w.bit_length()-1
            if x not in D:return None
            v,r=D[x];w^=v;t^=r
        return t
    return solve
def quadratic(W,n,pairs):
    if W==None:return None
    aff=W&((1<<(n+1))-1);A=[0]*n
    for i,(l,r) in enumerate(pairs):
        if (W>>(n+1+i))&1:A[l]^=1<<r;A[r]^=1<<l
    factors=[]
    for i in range(n):
        while A[i]:
            j=(A[i]&-A[i]).bit_length()-1
            u,v=A[i],A[j]
            factors.append((u,v))
            aff^=(u&v)<<1
            for k in range(n):A[k]^=(v if u>>k&1 else 0)^(u if v>>k&1 else 0)
    return aff,factors
def parity(x):return x.bit_count()&1
def check(expr,z):
    a,prods=expr
    p=parity(a&((z<<1)|1))
    for u,v in prods:p^=parity(z&u)&parity(z&v)
    return p
def synth():
    mask=(1<<27)-1;X=[sum((q>>i&1)<<q for q in range(27)) for i in range(5)]
    Z=[sum(int(modes(q,3)[i]==0)<<q for q in range(27)) for i in range(3)]
    A=[sum(int(modes(q,3)[i]<0)<<q for q in range(27)) for i in range(3)]
    rows=[]
    for h in range(0,7):
        for chosen in combinations(combinations(range(5),2),h):
            Y=X+[X[i]&X[j] for i,j in chosen];N=len(Y)
            pairs=list(combinations(range(N),2))
            f=basis([mask]+Y+[Y[i]&Y[j] for i,j in pairs])
            parts=[];count=0
            for i in range(3):
                zz=quadratic(f(Z[i]),N,pairs)
                if zz is None:break
                p=[quadratic(f(U),N,pairs) for U in [A[i],mask^Z[i]^A[i]]]
                if p[0] is None:break
                j=int(len(p[1][1])<len(p[0][1]))
                count+=len(zz[1])+len(p[j][1])+1
                support=zz[0]>>1 | p[j][0]>>1
                for l,r in zz[1]+p[j][1]:support|=l|r
                parts.append(dict(zero=zz,which=j,indicator=p[j],need=[k for k in range(h) if support>>(5+k)&1]))
            if len(parts)==3:
                # Any pair products can be measured and later remade. Optimize order with cache of bases.
                from itertools import permutations
                uses=set(j for s in parts for j in s['need'])
                for order in permutations(range(3)):
                    active=set();live=0;emit=0;plan=[]
                    for step,i in enumerate(order):
                        need=set(parts[i]['need'])
                        later={j for k in order[step+1:] for j in parts[k]['need']}
                        emit+=len(need-active)
                        live=max(live,len(need|active)+1+int(bool(parts[i]['zero'][1])))
                        plan.append(sorted(active|need))
                        active=(active|need)&later
                    rows.append((emit+count,live,order,chosen,parts,plan))
    return rows
def audit():
    # exp16b emits unsigned digits. Give it the best sign orientation (+1 for ONE).
    bad=0;errbin=0
    for q,a,b in product(range(9),range(2),range(2)):
        ours=l2(q,a,b)
        two_clean(q,a,b)
        their=tuple(pair((0,1,-1)[j],u) for j,u in zip(divmod(q,3),(a,b)))
        bad+=int(ours!=their);errbin+=int((3*(their[0][1]-their[0][0])+their[1][1]-their[1][0])%9!=q)
    rows=synth()
    r=min(rows,key=lambda a:a[:2])
    c,live,order,chosen,parts,plan=r
    print('different L2 pairs',bad,'wrong bin',errbin,'L3',r)
    for q,subs in product(range(27),range(8)):
        z=q+sum((((q>>i)&(q>>j))&1)<<(k+5) for k,(i,j) in enumerate(chosen))
        for i in order:
            d=parts[i];u=subs>>(2-i)&1
            Z=check(d['zero'],z);A=check(d['indicator'],z)
            T=A^(u&Z);other=T^1^Z
            assert (T,other)[::(-1 if d['which'] else 1)]==pair(modes(q,3)[i],u)
            # HMR phase coefficient vanishes for each fresh target, hence for every joint assignment.
            assert T^check(d['indicator'],z)^(Z&u)==0
            assert Z^check(d['zero'],z)==0
        for k,(i,j) in enumerate(chosen):assert ((z>>(5+k))&1)==((q>>i)&(q>>j)&1)
    info={'l2wrong':bad,'l2bin':errbin,'l2products':5,'l2clean':3,'l2products_two_clean':6,'l2branches':36*8,
          'l3products':c,'l3clean':live,'order':order,'chosen':chosen,'parts':parts,'plan':plan,
          'l3states':216,'cost_by_bank':{b:min([row[0] for row in rows if row[1]<=b],default=None) for b in range(2,9)}}
    Path('r2_encoder.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':audit()
