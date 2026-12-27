# SPDX-License-Identifier: Apache-2.0
"""Two scaled additions using fresh GF(4) CRT coordinates and a common correction.
Conceptual credit to Tony Li D16 and Jake Damico's pair70 notes.
No extracted circuit or tensor table is read.
"""
from functools import cache
from functools import reduce
from operator import xor
from pathlib import Path
import json

def total(values):
    return reduce(xor,values,0)

@cache
def decompose():
    from field_tensor import invert_binary_columns, invert_field_matrix, apply_linear
    import kickmix as km
    K=km.GF2Field(12)
    G=km.GF2Field(2)
    assert G.modulus==7
    omega=next(w for w in range(2,4096) if K.mul(w,w)==w^1)
    def lift(x):return (x&1)^(omega if x&2 else 0)
    # Choose a degree-six basis over F4. The product has eleven coefficients.
    for theta in range(2,4096):
        cols=[K.mul(K.pow(theta,i),lift(t)) for i in range(6) for t in (1,2)]
        try:
            rows=invert_binary_columns(cols)
            break
        except ValueError:continue
    values=[apply_linear(rows,1<<i) for i in range(12)]
    def dot(u,v):return total(G.mul(i,j) for i,j in zip(u,v))
    def matrix(degree):
        a=[[G.pow(x,j) for j in range(degree+1)] for x in range(4)]
        a.append([0]*degree+[1])
        for lam,delta in [(1,2),(1,3),(2,1)]:
            # T^2 = lam*T + delta in each extension.
            lo,hi=[1],[0]
            for _ in range(degree):
                lo.append(G.mul(hi[-1],delta))
                hi.append(lo[-2]^G.mul(hi[-1],lam))
            a.extend([lo,hi])
        return a
    ev=matrix(5)
    inv=invert_field_matrix(matrix(10),G)
    coeff=[total(K.mul(K.pow(theta,j),lift(inv[j][i])) for j in range(11)) for i in range(11)]
    parts=list(zip(ev[:5],coeff[:5]))
    for k,(lam,delta) in enumerate([(1,2),(1,3),(2,1)]):
        a,b=ev[5+2*k:7+2*k]
        x,y=coeff[5+2*k:7+2*k]
        parts.extend([(a,x^y),(b,K.mul(x,lift(delta))^K.mul(y,lift(1^lam))),
                      ([r^s for r,s in zip(a,b)],y)])
    terms=[]
    for row,w in parts:
        z=[dot(row,[(t>>(2*j))&3 for j in range(6)]) for t in values]
        a,b=(sum((v>>j&1)<<i for i,v in enumerate(z)) for j in range(2))
        terms.append((a,b,w,K.mul(w,omega)))
    assert len(terms)==14 and all(all(row) for row in terms)
    # Exhaustive verification on the binary basis determines the bilinear map.
    for i in range(12):
        for j in range(12):
            def v(a,b,i):return (a>>i&1)|((b>>i&1)<<1)
            assert total(K.mul(c,lift(G.mul(v(a,b,i),v(a,b,j)))) for a,b,c,d in terms)==K.mul(1<<i,1<<j)
    for x in range(4):
        for y in range(4):
            u,v=x&1,x>>1
            r,s=y&1,y>>1
            q=(u&v)^(r&s)
            lo=((u^s)&(v^r))^q
            hi=((u^r^s)&(v^s))^q^s
            assert lo^(hi<<1)==G.mul(x,y)
    return terms

def bits(w,m):
    return [q for i,q in enumerate(w) if m>>i&1]

def add_product(b,u,v,targets):
    """XOR two independently pivoted linear forms' product over every target."""
    # The first pivot may be shared. Remove it from the second form, then
    # add the exposed first parity back to the second pivot when needed.
    a=u[0]
    shared=a in v
    w=list(v) if not shared else [q for q in u+v if (q in u)!=(q in v)]
    c=w[0]
    prep=[(q,a) for q in u[1:]]+[(q,c) for q in w[1:]]
    if shared:prep.append((a,c))
    p=targets[0]
    prep.extend((p,q) for q in targets[1:])
    for x,y in prep:b.cx(x,y)
    b.ccx(a,c,p)
    for x,y in reversed(prep):b.cx(x,y)

def pair(b,A,H,Q,U,S):
    assert len(A)==len(U)+1==len(S)+1==18
    table=decompose()
    for a,d,c,e in table:
        for x,t,j in zip(A,U,S):
            x0,x1=bits(x,a),bits(x,d)
            add_product(b,x0,x1,bits(t,c^e)+bits(j,c^e))
            for y,z in ((H,t),(Q,j)):
                add_product(b,x0+bits(y,d),x1+bits(y,a),bits(z,c))
                add_product(b,x0+bits(y,d^a),x1+bits(y,d),bits(z,e))
                for i in bits(y,d):
                    for q in bits(z,e):b.cx(i,q)
        for y,dst in ((H,U),(Q,S)):
            add_product(b,bits(y,a),bits(y,d),[p for word in dst for p in bits(word,c^e)])
    print('paired border',len(U),'words',len(table)*(5*len(U)+2),'CCX',flush=True)

def apply(path):
    txt=path.read_text()
    if 'from coupled import pair as _border' in txt:return
    q='for coef,dst in zip(A,src):xor_product(b,coef,q,dst)'
    h='for coef,dst in zip(A,U):xor_product(b,coef,H,dst)'
    for x,y,sp in [(q,h,8),(h,q,4)]:
        k=x+'\n'+' '*sp+y
        assert txt.count(k)==1
        txt=txt.replace(k,'_border(b,A,H,q,U,src)')
    txt=txt.replace('def finish_map(b,D,N,reverse=False,record=None):',
        '# Hybrid revision: simultaneous 17-coefficient border multiplications.\nfrom coupled import pair as _border\n\ndef finish_map(b,D,N,reverse=False,record=None):')
    path.write_text(txt,encoding='utf-8',newline='\n')

if __name__=='__main__':
    import sys
    apply(Path(sys.argv[1])/'fixed_input/runs/20261118T033800Z-dqi-block-source/emit_finish_member.py')
