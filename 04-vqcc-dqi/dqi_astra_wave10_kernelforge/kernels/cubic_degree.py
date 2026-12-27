# SPDX-License-Identifier: Apache-2.0
"""Check Boolean degrees and reconstruct the exhibited adjugate independently."""
def mul(a,b):
    v=0
    while b:
        if b&1:v^=a
        a*=2
        if a>=64:a^=0x43
        b>>=1
    return v
def power(x,n):
    y=1
    for _ in range(n):y=mul(x,y)
    return y
def anf(t):
    v=t[:]
    for j in range(6):
        for x in range(64):
            if x>>j&1:v[x]^=v[x^(1<<j)]
    return v
def parity(x):return x.bit_count()&1
def degrees(t):
    y=anf(t)
    return sorted(max([0]+[k.bit_count() for k,v in enumerate(y) if parity(v&m)]) for m in range(1,64))
C=[power(x,20) for x in range(64)]
N=[mul(x,C[x]) for x in range(64)]
Y=[mul(c,mul(n,n)) for c,n in zip(C,N)]
assert all(mul(y,x)==int(x!=0) for x,y in enumerate(Y))
assert degrees(C)==[2]*63
assert degrees(N)==[0]*15+[3]*48
assert degrees(Y)==[5]*63
gates=[(1,2),(29,46),(30,47),(4,10),(22,34),(24,38),(5,32),(8,55)]
def word(x):
    return x|sum((parity(l&x)&parity(r&x))<<(j+6) for j,(l,r) in enumerate(gates))
B={}
for x,c in enumerate(C):
    k=word(x)
    while k:
        i=k.bit_length()-1
        if i not in B:B[i]=(k,c);break
        u,w=B[i];k^=u;c^=w
    else:assert c==0
assert len(B)==14
cols=[]
for i in range(14):
    k,c=B[i]
    for j in range(i):
        if k>>j&1:c^=cols[j]
    cols.append(c)
for x in range(64):
    value=0
    for j,k in enumerate(cols):
        if word(x)>>j&1:value^=k
    assert value==C[x]
print('all_inputs=64 degrees_adjugate=2 norm_nonzero=3 reciprocal=5')
print('linear_columns',cols[:6])
print('product_columns',cols[6:])