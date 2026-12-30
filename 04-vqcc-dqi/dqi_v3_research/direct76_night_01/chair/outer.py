# SPDX-License-Identifier: Apache-2.0
"""Depth-one mixed products for two simultaneous rows of two GF(4) scalars.
Test the shared leaf before attempting the larger terminal construction.
No challenge circuit is read or emitted.
"""
from pathlib import Path
from collections import Counter
import itertools,json,sys
D=Path(__file__).resolve().parents[1]
def rank(seq):
    b={}
    for v in seq:
        while v:
            k=v.bit_length()
            if k not in b:
                b[k]=v
                break
            v^=b[k]
    return len(b)
def wedge(x,y):
    v=0
    for i in range(8):
        if x>>i&1:v^=y<<(8*i)
        if y>>i&1:v^=x<<(8*i)
    return v
def field(x,y):
    v=(x if y&1 else 0)^((x<<1) if y&2 else 0)
    return v^(7 if v&4 else 0)
def target():
    base=[]
    for a,b in itertools.product((0,2),(4,6)):
        v=[0,0]
        for i,j in itertools.product(range(2),repeat=2):
            w=field(1<<i,1<<j)
            for k in (0,1):
                if w>>k&1:v[k]^=wedge(1<<(i+a),1<<(j+b))
        base.extend(v)
    return base
def decompose(forms):
    base={}
    def red(v,c=0):
        for pivot in sorted(base,reverse=True):
            if v>>pivot&1:
                a,b=base[pivot];v^=a;c^=b
        return v,c
    for i,v in enumerate(forms):
        v,c=red(v,1<<i)
        assert v
        base[v.bit_length()-1]=v,c
    return red
def inventory():
    forms=target()
    assert rank(forms)==8
    red=decompose(forms)
    gates={};reference=set()
    axes=0b00110011
    for i in range(1,256):
        for j in range(i+1,256):
            if j>=(i^j):continue
            u,v=red(wedge(i,j))
            assert u
            g=gates.setdefault(u,{})
            assert v not in g
            g[v]=(i,j)
            if (i|j)&~axes==0:reference.add(u)
    assert sum(map(len,gates.values()))==10795
    heavy={x for x,v in gates.items() if len(v)>1}
    reps=reference.intersection(heavy)
    print('VERIFIED',len(gates),dict(Counter(map(len,gates.values()))),len(heavy),len(reps),flush=True)
    return forms,red,gates,heavy,reps
def linear_basis(values,goals):
    tab={};choice=[]
    for i,w in enumerate(values):
        v=w;label=1<<i
        while v:
            k=v.bit_length()
            if k not in tab:
                tab[k]=(v,label);choice.append(i);break
            q,p=tab[k];v^=q;label^=p
    output=[]
    for w in goals:
        c=0
        while w:
            q,p=tab[w.bit_length()]
            w^=q;c^=p
        output.append(c)
    return choice,output
def precise():
    forms,red,gates,heavy,reps=inventory()
    # With d independent products spanning 8 outputs, the quotient has
    # dimension d-8 and at most 2**(d-8)-1 occupied nonzero cosets.
    maximum=max(map(len,gates.values()))
    assert maximum==3
    assert all(maximum*(2**(d-8)-1)<d for d in (8,9,10))
    seed=[(1,16),(2,32),(3,48),(4,64),(8,128),(12,192),
          (5,224),(10,112),(15,144),(7,160),(9,240),(14,80)]
    choice,out=linear_basis([wedge(*xy) for xy in seed],forms)
    terms=[(seed[i][0],seed[i][1]>>4,sum(((mask>>i)&1)<<j for j,mask in enumerate(out))) for i in choice]
    assert len(terms)==11
    import ast
    path=D.parent/'source76'/'polarized_gf16_kernels.py'
    old=ast.literal_eval(next(q.value for q in ast.parse(path.read_text(encoding="utf-8")).body
              if isinstance(q,ast.Assign) and getattr(q.targets[0],'id',None)=='OUTER2X2_GF4_11'))
    assert len(old)==11
    def check(group):
        for x in range(16):
            for y in range(16):
                value=0
                for l,r,w in group:
                    if ((x&l).bit_count()&1) and ((y&r).bit_count()&1):value^=w
                expected=sum(field((x>>(2*i))&3,(y>>(2*j))&3)<<(4*i+2*j)
                             for i in (0,1) for j in (0,1))
                assert value==expected
    check(terms);check(old)
    return dict(model='Quadratic layer with arbitrary mixed binary forms and free affine corrections',
        dimension=len(forms),test_inputs=256,independent_witness=terms,
        wedge_planes=sum(map(len,gates.values())),quotient_classes=len(gates),
        multiplicities=dict(Counter(map(len,gates.values()))),max_coset=maximum,
        leaf_minimum=11,leaf_source76=11,places_in_old_outer=14,
        previous_outer_cost=154,drop_in_fixed_independent_leaf_model=0)
if __name__=='__main__':
    data=precise()
    doc={'VERIFIED':data,'PROJECTED':dict(scope='GF(4) outer leaf only. No full GF(4096) mixed lower bound claimed.',net_saving=None,build=False)}
    path=D/'receipts'/'outer.json'
    if '--replay' in sys.argv:assert json.loads(path.read_text())==json.loads(json.dumps(doc))
    else:path.write_text(json.dumps(doc,indent=2)+'\n',encoding='utf-8')
    print('VERIFIED',data['leaf_minimum'],data['drop_in_fixed_independent_leaf_model'],flush=True)
