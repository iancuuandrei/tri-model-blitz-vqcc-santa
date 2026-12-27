# SPDX-License-Identifier: Apache-2.0
"""Field operations with explicit domain contracts. No precompiled inputs.

The projection identities follow the Arena DQI bilinear ranks study.
The default norm lowering already combines a product with linear squares.
"""
from functools import cache,reduce
from operator import xor
from pathlib import Path
import json
import kickmix as km
from field_tensor import apply_linear,accumulate_product
from tower_inverse import norm_columns,quadratic_basis,kernel
from quantum_reciprocal import xor_linear

F=km.GF2Field(12)

def dual(mask,columns):
    return sum(((mask&v).bit_count()%2)<<j for j,v in enumerate(columns))

def trace(x):
    return reduce(xor,(F.pow(x,1<<j) for j in range(12)))

def project(x):
    return x^(2048 if trace(x) else 0)

def calc(t,x,y):
    return reduce(xor,(w for a,b,w in t if (x&a).bit_count()%2 and (y&b).bit_count()%2),0)

@cache
def reltrace():
    # In the quadratic basis, the high half of the product is the relative trace.
    info=quadratic_basis(12)
    high=[apply_linear(info['from_tower'],1<<j) for j in range(6)]
    vec=[apply_linear(info['to_tower'],1<<j) for j in range(12)]
    out=[]
    for both in (False,True):
        cols=[(x&63)^((x>>6) if both else 0) for x in vec]
        for a,b,w in kernel(6):
            image=reduce(xor,(h for j,h in enumerate(high) if w>>j&1),0)
            out.append((dual(a,cols),dual(b,cols),image))
    assert len(out)==30
    return tuple(out)

@cache
def projected():
    table=kernel(12)
    assert all(trace(1<<j)==(j==11) for j in range(12))
    def align(r):
        return next(x for x in range(1,4096) if dual(r,[F.mul(x,1<<j) for j in range(12)])==2048)
    a,c=align(table[0][0]),align(table[1][1])
    v,t=([F.mul(m,project(1<<j)) for j in range(12)]for m in (a,c))
    factor=F.invert(F.mul(a,c))
    out=[(dual(l,v),dual(r,t),F.mul(w,factor))for l,r,w in table]
    useful=tuple((a,b,c) for a,b,c in out if a and b and c)
    assert len(useful)==40
    return useful

def trace_product(b,x,y,z):
    return accumulate_product(b,x,y,z,reltrace())

def dot(b,x,y,u,v,z,*,domains):
    assert len(domains)==4
    for i,(l,r) in enumerate(((x,y),(u,v))):
        terms=projected() if tuple(domains[2*i:2*i+2])==('absolute_trace_zero',)*2 else kernel(12)
        accumulate_product(b,l,r,z,terms)

def square_product(b,x,y,z,square_output):
    accumulate_product(b,x,y,z,kernel(12))
    xor_linear(b,x,square_output,norm_columns(12,2048)[0])

def audit():
    for t,fn in [(reltrace(),lambda x,y:F.mul(x,y)^F.pow(F.mul(x,y),64)),(projected(),lambda x,y:F.mul(project(x),project(y))),(kernel(12),F.mul)]:
        assert all(calc(t,1<<i,1<<j)==fn(1<<i,1<<j) for i in range(12) for j in range(12))
    results={}
    for mode,cost in [('relative_trace',30),('trace_zero_dot',80),('unrestricted_dot',84),('product_and_square',42)]:
        b=km.CircuitBuilder()
        x,y,u,v,z=[b.create_quantum_register(12,name) for name in ('x','y','u','v','z')]
        if mode=='relative_trace':trace_product(b,x,y,z)
        elif mode=='product_and_square':square_product(b,x,y,z,u)
        else:dot(b,x,y,u,v,z,domains=(('absolute_trace_zero' if cost==80 else 'unknown'),)*4)
        actual=b.finish_circuit().operation_statistics().num_toffoli_like
        assert actual==cost
        results[mode]=actual
    # Sufficient counterexamples to unrestricted replacement on arbitrary operands.
    assert calc(reltrace(),1,1)==0 and F.mul(1,1)==1
    assert calc(projected(),2048,1)==0 and F.mul(2048,1)==2048
    results.update(basis_pairs_per_tensor=144,negative_controls={'relative_trace':[1,1,0,1],'projected_product':[2048,1,0,2048]},
        admission='Full norms and top_trace consume all 12 output bits. Neither restricted map replaces those products. Norm squaring is already linear in the native generator.')
    print(results,flush=True)
    (Path(__file__).parent/'receipts/structured.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':audit()
