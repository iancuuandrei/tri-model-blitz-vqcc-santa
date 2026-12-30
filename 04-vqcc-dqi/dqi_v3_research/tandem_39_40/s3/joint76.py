# SPDX-License-Identifier: Apache-2.0
"""Three swept prefixes in the same 24 clean qubits as one prefix.

Consumes the Apache-2.0 #76 rank-five GF(16) data. The new schedule uses
projective interpolation and applies the shared G correction *after*
retiring the old Q, H0 and H1. No sign reads a partially corrected word.
"""
from functools import lru_cache


@lru_cache(None)
def infinity(wave):
    """Reuse the 80 unit ANDs at (0:1). Solve all linear + quadratic ANF
    columns; no assumption about the behavior of a projective chart.
    """
    import itertools
    ld = wave.gf16_polarized_lift_data()
    pairs = ld['u_cancel']
    terms = ld['cross_terms']
    def mixed_at_zero(z):
        u = z >> 12
        val = 0
        for a,b,w in terms:
            if (a&u).bit_count()%2 and (b&u).bit_count()%2:
                val ^= w
        return val
    def raw(z):
        return sum((((a&z).bit_count()%2) & ((b&z).bit_count()%2)) << j
                   for j,(a,b,_) in enumerate(pairs))
    vec = [1<<j for j in range(24)]
    rows, rhs = [], []
    for x,y in itertools.combinations(vec,2):
        rows.append(raw(x^y)^raw(x)^raw(y))
        rhs.append(mixed_at_zero(x^y)^mixed_at_zero(x)^mixed_at_zero(y))
    assert len(pairs)==80
    weights = wave._solve_gf2_system(rows,rhs,len(pairs))
    def weighted(z):
        r = 0
        for i in wave._bits(z):
            r ^= weights[i]
        return r
    linear = [mixed_at_zero(x)^weighted(raw(x)) for x in vec]
    assert all(weighted(a)==b for a,b in zip(rows,rhs))
    return tuple(linear),tuple(weights)


def geometry(f, wave, m, d):
    from source_maps import inverse,transpose,mv
    F = f['M']
    assert m in (7,9,11,13,15)
    pts = wave.gf16_polarized_lift_data()['pts']
    n = m+2
    evals = list(f['ev'](n))
    if n==17:
        evals[-1] = (0,)*(n-1)+(1,)
    assert all(evals[j][1]==pts[j] for j in range(min(16,n)))
    # In the new coordinates the first two registers contain the additional
    # evaluations. Every existing tail remains at its original finite node.
    out_basis = f['change63'](f['chart'](n,d), tuple(evals[m:]+evals[:m]))
    # Keep C in the first m+1 evaluations. Only the last query needs a
    # temporary, reversible change of a source coordinate.
    c_basis = f['change63'](f['chart'](m+1,d), f['ev'](m+1))
    row = evals[-1][:-1] if n<17 else (0,)*m+(1,)
    final = mv(transpose(inverse(f['ev'](m+1))),row)
    den = [F.mul(x,x)^x^d for x in pts[:m]]
    assert all(den)
    return out_basis,c_basis,final,den


def emit(f, wave, b, tails, units, other, d):
    """In chart coordinates on entry and exit. Units in order [q,h0,h1]."""
    from quantum_reciprocal import xor_linear
    assert b.num_allocated_qubits==865
    m = len(tails[0])
    assert len(tails)==len(units)==3 and len(other)==m+1 and all(len(r)==m for r in tails)
    wires = [q for row in [other, *units, *tails] for word in row for q in word]
    assert len(wires)==len(set(wires))
    F,ax,scale = f['M'],f['axpy'],f['scaleview']
    fan = wave._emit_same_reg_fanout
    data = wave.gf16_polarized_lift_data()
    ws,labels = data['pts'], data['p_labels']
    assert [len(data[k]) for k in ('u_cancel','g_cancel','cross_terms')]==[80,20,25]
    n = m+2
    out_basis,c_basis,final,den = geometry(f,wave,m,d)
    f['transform'](b,other,c_basis)
    k = next(i for i,v in enumerate(final) if v)
    def shear():
        for i,x in enumerate(final):
            if k!=i and x:
                ax(b,other[i],other[k],F.div(x,final[k]))
    def all_sources():
        for i,x in enumerate(other):
            yield i,x
        shear()
        scale(b,other[k],final[k])
        yield m+1,other[k]
        scale(b,other[k],F.inv(final[k]))
        shear()
    u_linear = [data['u_lin_cols_by_p'][lab] for lab in labels[:n]]
    u_weights = [[w[lab] for lab in labels[:n]] for _,_,w in data['u_cancel']]
    if n==17:
        lin,extra = infinity(wave)
        u_linear.append(lin)
        for out,w in zip(u_weights,extra,strict=True):
            out.append(w)
    records = []
    for unit,tail in zip(units,tails,strict=True):
        t = b.alloc_qubits(24)
        extra = [t[:12],t[12:]]
        for x,v in zip(tail,den,strict=True):
            scale(b,x,v)
        f['transform'](b,[*extra,*tail],out_basis)
        targets = [*tail,*extra]
        uw = f['flat'](unit)
        for coeff,dst in zip(u_linear,targets,strict=True):
            xor_linear(b,uw,dst,coeff)
        for (u,v,_),w in zip(data['u_cancel'],u_weights,strict=True):
            fan(b,uw,u,v,targets,w)
        for j,x in all_sources():
            if j<16:
                ax(b,unit[1],unit[0],ws[j])
            ux = [*unit[int(j==16)],*x]
            for u,v,w in data['cross_terms']:
                fan(b,ux,u,v,[targets[j]],[w])
            if j<16:
                ax(b,unit[1],unit[0],ws[j])
        # Only the OLD input is measured. The new extra evaluations require
        # their shared source-only term, which has no dependency on that input.
        f['native_place'](b,[unit],d)
        b.swap(uw,t)
        mask = b.alloc_bits(24)
        b.hmr(t,mask)
        b.free(t)
        records.append(f['O'].A.make_record(b,mask,None,2048,False))
    all_rows = [[*tail,*unit] for tail,unit in zip(tails,units)]
    for j,x in all_sources():
        targets = [row[j] for row in all_rows]
        for dst in targets:
            xor_linear(b,x,dst,data['g_lin_cols'])
        for u,v,w in data['g_cancel']:
            fan(b,x,u,v,targets,[w]*3)
    f['transform'](b,other,c_basis,True)
    for unit,tail in zip(units,tails):
        f['transform'](b,[*unit,*tail],out_basis,True)
    assert b.num_allocated_qubits==865
    return records
