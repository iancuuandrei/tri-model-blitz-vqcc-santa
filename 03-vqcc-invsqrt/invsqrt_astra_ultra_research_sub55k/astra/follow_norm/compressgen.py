from env_local import *
from make_p3 import gen
from controlspace import cheap
from sparseproof import *
def operations():
    d=json.load(open('pair4x.json'))
    nets=[cheap(n,1020)for n in d['nets']]
    base=[682,204,240,768,682&204,682&240,204&240]
    keys={sum([]):[]}
    for i,b in enumerate(base):
        keys.update({v^b:g+[i] for v,g in keys.items()})
    assert len(keys)==128
    # CNOT factorization of the invertible table converting U to Q.
    rows=[sum(1<<j for j in keys[bitflag(i)^(P[1] if i==9 else 0)]) for i in [2,4,5,6,7,8,9]]
    change=[]
    for j in range(7):
        def eliminate(u,v):
            rows[v]^=rows[u]
            change.append((u,v))
        if not (rows[j]>>j&1):
            eliminate(next(i for i in range(j+1,7)if rows[i]>>j&1),j)
        for k in range(7):
            if k!=j and (rows[k]>>j)&1:eliminate(j,k)
    assert rows==[1<<i for i in range(7)]
    route=[[(a,b,keys[v]) for a,b,v in n]for n in nets]
    taps=[{i:[('ab'[p]+str(t))for t,_,pair in d['spec']if i in pair[p][0]] for i in range(17)}for p in (0,1)]
    ops=[[(a,b,qs,taps[p][i])for i,(a,b,qs) in enumerate(r)]for p,r in enumerate(route)]
    phases=score(Search(d),True)
    assert [a for a,r in phases.items() if any('3*' in v for v in r)]==['a8','b7']
    return dict(ops=ops,change=change[::-1],phases=phases)
def source(d):
    txt=(HERE/'clean/vendor/norm_root.py').read_text()
    txt=txt[:txt.index('def _recreate_excess_P')] + txt[txt.index('def st_norm'):]
    txt=txt.replace('    # Reverse both lanes with the same 17-switch network.', '    # Independent inverse networks also record selected switch differences.')
    start=txt.index('    P_u = _recreate_excess_P')
    end=txt.index('    c.blocks[bid] = c.ops',start)
    main='''    # Change the three small inputs to inverse shift class 9.
    c.cx(p10, f0)
    c.x(X[20]); c.x(X[21])
    c.and_erase(X[20], X[21], p10)
    c.x(X[21]); c.x(X[20])
    # The seven nonconstant scale monomials of degree <=2 that we use.
    # Their span contains the control of each switch on its live classes.
    U = [f0, f1, f2, f3, c.and_compute(f0, f1), c.and_compute(f0, f2), c.and_compute(f1, f2)]
    c.fold_e_phase = c.bit()
    c.z(f3, c.fold_e_phase)
    c.cz(f0, U[6], c.fold_e_phase)

    # Per-lane switches in forward order. The last two columns give
    # U indices for a parity control and records to receive the change.
    routes = (
'''
    for ops in d['ops']:
        main+='        (\n'
        for row in ops:main+='            '+repr(row)+',\n'
        main+='        ),\n'
    main+='''    )
    aux = {k:c.alloc()[0] for k in ('a6','a7','a8','b2','b6','b7','b8')}

    def switch(lane, a, b, q, records):
        y = X[2*a+lane]
        for k in records:
            c.cx(y, aux[k])
        c.cswap(q, y, X[2*b+lane])
        for k in records:
            c.cx(y, aux[k])

    for lane, route in enumerate(routes):
        for i in range(16, -1, -1):
            if lane == 0 and i == 4:
                continue
            a, b, indices, records = route[i]
            q = U[indices[0]]
            for j in indices[1:]:
                c.cx(U[j], q)
            switch(lane, a, b, q, records)
            for j in indices[1:]:
                c.cx(U[j], q)
    c.cx(X[7], aux['b8'])

    # P_i = [inverse class >= i]. Q_i = P_i XOR P3 for odd i >=5,
    # Q_i = P_i for even i. The last row initially gives Q9 XOR P1.
    for u,v in '''+repr(d['change'])+''':
        c.cx(U[u], U[v])
    q = dict(zip(('2','4','5','6','7','8','9'), U))
    c.xor(q['9'], "1", X[20], X[21])
    # Each expression is the sign bit of the indicated measured value,
    # as a polynomial of degree at most two on reachable states.
    repairs = {
'''
    for k,v in d['phases'].items():
        main+='        '+repr(k)+': '+repr(' '.join(v))+',\n'
    main+='''    }
    debt = []
    def erase(name):
        wire = q[name[1:]] if name[0]=='p' else aux[name]
        m = c.hmr(wire)
        def loc(k):
            if k[0] == 'x': return X[int(k[1:])]
            return aux[k] if k[0] in 'ab' else q[k]
        todo = []
        for term in repairs[name].split():
            if term.startswith('3*'):
                todo.append(loc(term[2:]))
            elif '*' in term:
                a,b = term.split('*')
                c.cz(loc(a),loc(b),m)
            else:
                c.z(loc(term),m)
        if todo:
            debt.append((m,todo))
        c.free_([wire])

    erase('p9')
    q['1'] = c.alloc()[0]
    c.xor(q['1'], "1", X[20], X[21])
    erase('a8')
    erase('b8')
    aux['a2'] = c.alloc()[0]
    c.cx(q['2'], q['1'])
    switch(0,8,9,q['1'],('a2','a6'))
    c.cx(q['2'], q['1'])
    c.cx(X[16], aux['a2'])
    c.cx(X[18], aux['a2'])
    c.cx(X[16], aux['a6'])
    for name in ('p8','a7','b7','p7','a6','b6'):
        erase(name)

    # After adding P2 to the two remaining records their product is P3.
    a,b = aux['a2'],aux['b2']
    c.cx(q['2'],a)
    c.cx(q['2'],b)
    z = q['6']
    m6 = c.hmr(z)
    c.cand_compute(a,b,z,m6)
    c.cx(z,q['5'])
    c.x(X[10]); c.x(X[11])
    c.ccz(q['5'],X[10],X[11],m6)
    c.x(X[10]); c.x(X[11])
    c.cx(z,q['5'])

    m5 = c.hmr(q['5'])
    c.cz(a,b,m5)
    c.x(X[12]); c.x(X[13])
    c.ccz(q['4'],X[12],X[13],m5)
    c.x(X[12]); c.x(X[13])
    m4 = c.hmr(q['4'])
    c.x(X[14]); c.x(X[15])
    c.push_cond(m6)
    c.ccz(z,X[14],X[15],m4)
    c.pop_cond()
    c.bit_store0(m4,m6)
    c.push_cond(m4)
    c.ccx(a,b,z)
    c.ccz(z,X[14],X[15])
    c.pop_cond()
    c.x(X[14]); c.x(X[15])

    # The mutually exclusive surviving outcomes name the first use of
    # P3. If all four are zero, no extra control ever needs to be built.
    prior = [m6,m4]
    for m, wires in debt:
        for x in wires:
            c.cz(z,x,m)
        for old in prior:
            c.bit_store0(m,old)
        c.push_cond(m)
        c.ccx(a,b,z)
        for x in wires:
            c.cz(z,x)
        c.pop_cond()
        prior.append(m)
    tag = c.hmr(z)
    for m in prior:
        c.push_cond(m)
        c.cz(a,b,tag)
        c.pop_cond()
    c.free_([z,q['4'],q['5']])
    c.cx(q['2'],a)
    c.cx(q['2'],b)
    h = c.hmr(a)
    for x in (X[16],X[18]):
        c.z(x,h)
        c.cz(q['1'],x,h)
    c.cz(q['2'],X[16],h)
    h = c.hmr(b)
    c.cz(q['1'],X[1],h)
    c.cz(q['2'],X[1],h)
    c.cz(q['2'],X[17],h)
    c.free_([a,b])
    h = c.hmr(q['2'])
    c.x(X[18]); c.x(X[19])
    c.ccz(q['1'],X[18],X[19],h)
    c.x(X[18]); c.x(X[19])
    c.xor(q['1'], "1", X[20], X[21])
    c.free_([q['1'],q['2']])
'''
    return (txt[:start]+main+txt[end:]).replace('# Derived from the normalization primitives credited in NOTICE.', '# Derived from the normalization primitives credited in NOTICE.\n# Modified for compressed inverse controls and measured cleanup, December 2026.')
if __name__=='__main__':
    d=operations()
    print(d['phases'])
    save('compressed_spec.json',d)
    gen(sys.argv[1]if len(sys.argv)>1 else 'cond',source(d))
