# SPDX-License-Identifier: Apache-2.0
"""Regenerate coefficients for the exact published input bases by binary elimination.

The independent SAT and flip-graph solver may return other representatives of
the same rank. This check is tied to the exact kernels consumed by the emitter.
"""
import ast,json
from pathlib import Path
from sat_prove_polarized_gf16_r5 import mul_gf
here=Path(__file__).resolve().parent
def solve(rows,n):
    piv={}
    for v,y in rows:
        while v:
            i=(v&-v).bit_length()-1
            if i not in piv:piv[i]=(v,y);break
            r,t=piv[i];v^=r;y^=t
        else:
            if y:raise ArithmeticError('inconsistent constraints')
    assert len(piv)==n,(len(piv),n)
    out=[0]*n
    for i in reversed(range(n)):
        v,y=piv[i]
        for j in range(i+1,n):
            if (v>>j)&1:y^=out[j]
        out[i]=y
    return out
def mul(x,y,n=12):return mul_gf(x,y,n,{2:7,3:11,4:19,12:0x1053}[n])
def table(key):
    for t in ast.parse((here/'polarized_gf16_kernels.py').read_text()).body:
        if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name) and t.targets[0].id==key:
            return ast.literal_eval(t.value)
    raise ValueError(key)
def polar():
    # Fix only the five left planes with oriented bases and their output directions.
    scheme=[(15,11,13),(3,9,3),(1,12,11),(5,2,2),(8,14,7)]
    rows=[]
    for i in range(4):
        for k in range(4):
            lhs=sum(((((a>>i)&1)|(((c>>i)&1)<<1)) if w>>k&1 else 0)<<(2*j) for j,(a,c,w) in enumerate(scheme))
            rhs=sum(((mul(1<<i,1<<j,4)>>k)&1)<<j for j in range(4))
            rows.append((lhs,rhs))
    sol=solve(rows,10)
    terms=tuple((a,sol[2*j+1],c,sol[2*j],w) for j,(a,c,w) in enumerate(scheme))
    assert terms==table('CROSS_GF16_5')
    return terms
def bilinear(uv,n,fn):
    cols=solve([(sum(((a>>i)&(b>>j)&1)<<k for k,(a,b) in enumerate(uv)),fn(1<<i,1<<j)) for i in range(n) for j in range(n)],len(uv))
    return [(u,v,w) for (u,v),w in zip(uv,cols)]
def outer():
    uv=[(12,4),(7,1),(4,8),(10,14),(8,12),(5,9),(9,2),(15,7),(14,3),(2,13),(3,6)]
    terms=bilinear(uv,4,lambda x,y:sum(mul((x>>(2*i))&3,(y>>(2*j))&3,2)<<(4*i+2*j) for i in range(2) for j in range(2)))
    assert tuple(terms)==table('OUTER2X2_GF4_11')
    return terms
def square_pair():
    p=here/'stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json'
    known=json.loads(p.read_text())['terms']
    terms=bilinear([(a,b) for a,b,w in known],12,lambda x,y:mul(x,y)|(mul(x,mul(y,y))<<12))
    assert [list(t) for t in terms]==known
    return terms
def parity(x):return x.bit_count()&1
def transform(cols,x):
    out=0
    for i,c in enumerate(cols):
        if (x>>i)&1:out^=c
    return out
def inv6():
    # Boolean coordinate map, starting only with the published gate inputs
    # and coordinate choices for the GF(8) chart.
    data=json.loads((here/'gf64_layout.json').read_text())
    m=lambda x,y:mul(x,y,3)
    def inv(x):return next((i for i in range(1,8) if m(i,x)==1),0)
    def proj(mask,x):
        return sum(parity(mask&m(x,1<<j))<<j for j in range(3))
    def row(x,k):
        a,b=x&7,x>>3
        u=sum((parity(proj(mask,6)&a)&parity(proj(mask,inv(6))&b))<<i for i,mask in enumerate([1,7,4,5,6,3]))
        r=transform(data['raw_columns'],u)
        w=inv(m(a,a)^m(a,b)^m(k,m(b,b)))
        inp=(x|((r&15)<<6)|(w<<10))<<1
        val=inp|sum((parity(l&inp)&parity(t&inp))<<(16+j) for j,(l,t) in enumerate(data['gates']))
        y=m(a^b,w)|(m(b,w)<<3)
        return (val>>1&8191)|((val>>16)<<13),transform(data['output_columns'],y)^(r>>4)
    for k in range(8):
        if any(m(t,t)^t==k for t in range(8)):continue
        try:coeff=solve([row(x,k) for x in range(64)],23)
        except ArithmeticError:continue
        out=[sum((v>>j&1)<<(i+1 if i<13 else i+3) for i,v in enumerate(coeff)) for j in range(6)]
        assert out==data['outputs'],(k,out,data['outputs'])
        return dict(delta=k,outputs=out)
    raise ValueError('incompatible chart')
if __name__=='__main__':
    data={}
    for fn in (polar,outer,square_pair,inv6):
        data[fn.__name__]=fn()
        print(fn.__name__,'matched',len(data[fn.__name__]))
    (here/'receipts').mkdir(exist_ok=True)
    (here/'receipts/exact_coefficients.json').write_text(json.dumps(data,indent=2))
