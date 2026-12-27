# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
"""Derived GF64 phase contraction. Use as the callee in quotient_phase62."""
TABLE = {'raw': [(62, 60), (8, 28), (47, 38), (17, 26), (54, 32), (39, 58), (2733, 3152), (2733, 3486), (3152, 3486)], 'leaf': [(28, 26320, 17), (8441, 25284, 6), (8348, 3732, 28), (22366, 29126, 38), (30427, 11129, 47), (30403, 10203, 27), (9413, 2307, 39), (6871, 23712, 25)], 'cz': [(16867, 32), (12042, 28), (8827, 58), (19519, 49), (18501, 42), (26299, 50)]}

def pivot(builder,wires,mask):
    i=(mask&-mask).bit_length()-1
    assert i>=0
    for j in range(i+1,len(wires)):
        if mask>>j&1:builder.cx(wires[j],wires[i])
    return wires[i]

def pair(builder,wires,u,v):
    a=pivot(builder,wires,u)
    if v&(u&-u):v^=u
    c=pivot(builder,wires,v)
    # If v used the first pivot, undo the unwanted shear in the second wire.
    return a,c,v

def emit17(builder,denominator,numerator,table):
    assert len(denominator)==len(numerator)==6 and len(set([*denominator,*numerator]))==12
    before=builder.num_allocated_qubits
    aux=builder.alloc_qubits(9);q=[*denominator,*aux]
    def gate(u,v,target,repay=False):
        a,b,r=pair(builder,q,u,v)
        if r!=v:builder.cx(a,b)
        if repay:
            m=builder.alloc_bits(1);builder.hmr(target,m[0]);builder.ccz(m[0],a,b);builder.free(m)
        else:builder.ccx(a,b,target)
        if r!=v:builder.cx(a,b)
        pivot(builder,q,r);pivot(builder,q,u)
    for i,(l,r) in enumerate(table['raw']):gate(l,r,aux[i])
    for u,v in table['cz']:
        a=pivot(builder,q,u);b=pivot(builder,numerator,v)
        builder.cz(a,b)
        pivot(builder,numerator,v);pivot(builder,q,u)
    for u,v,w in table['leaf']:
        a,b,r=pair(builder,q,u,v)
        if r!=v:builder.cx(a,b)
        c=pivot(builder,numerator,w)
        builder.ccz(a,b,c)
        pivot(builder,numerator,w)
        if r!=v:builder.cx(a,b)
        pivot(builder,q,r);pivot(builder,q,u)
    for i,(l,r) in reversed(list(enumerate(table['raw']))):gate(l,r,aux[i],True)
    builder.free(aux)
    assert builder.num_allocated_qubits==before

calls=0
STATIC_T=17
HELPERS=9
def phase_trace_quotient_six(builder,denominator,numerator):
    global calls
    calls+=1
    return emit17(builder,denominator,numerator,TABLE)
