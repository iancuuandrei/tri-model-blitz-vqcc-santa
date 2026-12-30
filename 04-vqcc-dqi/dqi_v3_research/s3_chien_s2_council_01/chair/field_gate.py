# SPDX-License-Identifier: Apache-2.0
"""Generate bilinear masks locally. Exact transvections on disjoint dirty targets.
Use the archived 12-bit tensor and outer 154 witness, and a fresh GF16 lift for 24-bit words."""
from fixtures76 import *
from functools import cache
from itertools import chain
def xor(it):
    v=0
    for x in it:v^=x
    return v
def bits(v):
    while v:
        a=v&-v;yield a.bit_length()-1;v^=a
def lin(v,k):return xor(v[i] for i in bits(k))
def prod24(a,b,d):
    x,y=a&4095,a>>12;u,v=b&4095,b>>12
    z=M.mul(x,u)
    return z^M.mul(d,M.mul(y,v))^((M.mul(x^y,u^v)^z)<<12)
def masks():
    src=SRC/'polarized_gf16_kernels.py'
    astroot=ast.parse(src.read_text(encoding="utf-8-sig"))
    helpers={'_mul4','_mul16','_pow16','_bits','_invert_gf2_cols','_solve_gf2_system','outer2x2_gf12_terms','gf16_subfield_embedding','_gf16_leaf_tables','gf16_polarized_lift_data'}
    fns=[t for t in astroot.body if isinstance(t,ast.FunctionDef) and t.name in helpers]
    constants=[t for t in astroot.body if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name) and t.targets[0].id in {'OUTER2X2_GF4_11','CROSS_GF16_5'}]
    assert len(fns)==len(helpers) and len(constants)==2
    scope={'cache':cache,'F12':M}
    exec(compile(ast.Module(body=constants+fns,type_ignores=[]),str(src),'exec'),scope)
    return scope
GEN=masks()
GF16=GEN['_mul16']
def columns_inverse(cols):
    piv={}
    for i,c in enumerate(cols):
        t=1<<i
        while c:
            j=c.bit_length()-1
            if j not in piv:piv[j]=c,t;break
            x,y=piv[j];c^=x;t^=y
        else:raise ValueError('dependent')
    out=[]
    for i in range(len(cols)):
        c=1<<i;t=0
        while c:
            x,y=piv[c.bit_length()-1];c^=x;t^=y
        out.append(t)
    return out
def powers(a,f,n):
    x=1;out=[]
    for _ in range(n):out.append(x);x=f(a,x)
    return out
def source_forms(cols,n):
    return [sum((c>>j&1)<<i for i,c in enumerate(cols)) for j in range(n)]
def kar4():
    # Build nine rank-one terms on two GF(4) halves with the chosen GF(16) embedding.
    w=next(i for i in range(2,16) if GF16(i,i)==(i^1))
    v=next(i for i in range(2,16) if GF16(i,i)==(i^w))
    cols=[1,w,v,GF16(v,w)]
    a,b,c,d=source_forms(columns_inverse(cols),4)
    for x,y,z in [(a,b,1^v),(c,d,w),(a^c,b^d,v)]:
        for i,j in [(x,1^w),(y,1),(x^y,w)]:yield (i,i,GF16(j,z))
@cache
def tensor24(d):
    # Evaluate a degree-five polynomial at eleven GF(16) points.
    phi=GEN['gf16_subfield_embedding']()[1]
    field=lambda a,b:prod24(a,b,d)
    for t in range(4096,4128):
        p=powers(t,field,11)
        try:
            conv=columns_inverse([field(r,phi[1<<i]) for r in p[:6] for i in range(4)])
            break
        except ValueError:pass
    else:raise AssertionError
    grid=list(range(11))
    ev=[powers(z,GF16,11) for z in grid]
    # Output vectors W_j = L_j(t), where L_j is the public Lagrange basis.
    terms=[]
    for point,row in zip(grid,ev):
        q=1
        for other in grid:
            if point!=other:
                den=M.inv(phi[point^other])
                q=field(q,field(t^phi[other],den))
        val=[xor(GF16(w,(u>>(4*j))&15) for j,w in enumerate(row[:6])) for u in conv]
        forms=source_forms(val,4)
        for a,b,w in kar4():terms.append((lin(forms,a),lin(forms,b),field(q,phi[w])))
    assert len(terms)==99
    verify(terms,24,24,field)
    return tuple(terms)
def verify(terms,n,m,f):
    for i in range(n):
        for j in range(m):
            got=xor(w for a,b,w in terms if a>>i&1 and b>>j&1)
            assert got==f(1<<i,1<<j),(i,j,got,f(1<<i,1<<j))
def basic(a,b):
    x,y=a&4095,a>>12;z,t=b&4095,b>>12
    return M.mul(x,z)^(M.mul(x,t)<<12)^(M.mul(y,z)<<24)^(M.mul(y,t)<<36)
base=tuple(map(tuple,read(SRC/'tower_terms.json')['terms']))
verify(base,12,12,M.mul)
outer=GEN['outer2x2_gf12_terms']()
verify(outer,24,24,basic)
def triple():
    # ac, bd, (a+b)(c+d) in three registers.
    for a,b,t in base:
        yield a,b,t
        yield a<<12,b<<12,t<<12
        yield a^(a<<12),b^(b<<12),t<<24
triple=tuple(triple())
assert len(base)==42 and len(outer)==154 and len(triple)==126
def bits12(x):
    return [int.from_bytes(np.packbits((x>>k)&1,bitorder="little").tobytes(),"little") for k in range(12)]
def planes(a):return sum([bits12(v) for v in a],[])
def accum(a,b,dest,terms,ops=None):
    """Each charged gate uses two distinct control registers. Restore parity pivots by reversing CX.
    An output mask is implemented by conjugating a single CCX with CX fanout. For bit simulation
    the paired CX conjugations are fused, all input-output parities and costs are exact."""
    for u,v,w in terms:
        if not w:continue
        assert u and v
        bit=lin(a,u)&lin(b,v)
        for i in bits(w):dest[i]^=bit
        if ops is not None:
            ops['CCX']+=1
            ops['CX']+=2*(u.bit_count()+v.bit_count()+w.bit_count()-3)
def phase(a,b,held,terms,ops):
    # Pay each HMR coefficient independently, using only classical masks and CZ on the two parities.
    rem=held.copy()
    for u,v,w in terms:
        if not w:continue
        bit=lin(a,u)&lin(b,v)
        for i in bits(w):rem[i]^=bit
        ops['CZ_IF']+=w.bit_count()
        ops['CX']+=2*(u.bit_count()+v.bit_count()-2)
    assert not any(rem)
if __name__=="__main__":
    for d in places():assert len(tensor24(d))==99
    print('VERIFIED GF12 x42, outer154, GF24 x99 on all eight places')
