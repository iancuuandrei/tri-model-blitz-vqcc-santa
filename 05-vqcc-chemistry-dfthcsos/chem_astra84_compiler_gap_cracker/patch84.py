from pathlib import Path
p=Path('banks84.py');s=p.read_text('utf8')
def replace(needle,body):
    global s
    assert needle in s,needle
    s=s.replace(needle,body,1)
replace('    def alloc():','''    # For the masked-syndrome experiment, reserve one clean wire, d=u.D.
    # It collects only linear fanout when u annihilates each mixed output mask.
    if special:
        u,target,low_piece,high_piece=special
        assert not checks and not ((target&u).bit_count()&1)
        assert not any((p[0]&u).bit_count()%2 for z in groups for p in z['pairs'])
        assert all(m.bit_count()<=2 for m in bits(low_piece))
    def alloc():''')
replace('range(46,128) if v','range(46,127 if special else 128) if v')
replace('for z,cap in zip(groups,capacity(groups,ns)):','for z,cap in zip(groups,capacity(groups,ns-int(bool(special)))):')
replace('if len(q)==ns+82:release(free)','if len(q)==ns+82-int(bool(special)):release(free)')
replace('    def fan(w,s):\n        for j in bits(s):','''    def fan(w,s):
        if special and (s&u).bit_count()%2:
            if w==128:bld.add('X',127)
            else:bld.add('CX',w,127)
        for j in bits(s):''')
replace('    for ev in events+terminal:', '''    if special:
        # q contains the terminal high functions. Express g(h) using their
        # linear and quadratic products, then handle the degree <= 2 low ANF.
        tmp=dict(q);tmp[127]=high_piece
        repair=_measure_185(tmp,127,93)[2]
        for mon in bits(low_piece):repair.append(tuple(bits(mon)) or (128,))
        events.append(('masked',repair))
    for ev in events+terminal:''')
replace("        elif typ=='C':bld.add('CX',*op)","""        elif typ=='masked':
            # Conjugate the parity into an actual pivot which is disjoint from target.
            # u.target=0 implies a pivot outside target need not exist in this
            # representation. Use CNOTs to move fanout to the parity basis too.
            j=next(bits(u));p=wire(j)
            for i in bits(u^(1<<j)):bld.add('CX',wire(i),p)
            bld.emit_product_fanout_inplace([p],0,[127],1,[wire(i) for i in bits(target&~(1<<j))])
            for i in bits(u^(1<<j)):bld.add('CX',wire(i),p)
            bld.emit_hmr_and_repair(127,op[0])
        elif typ=='C':bld.add('CX',*op)""")
replace("writes=sum(len(z['pairs']) for z in groups)","writes=sum(len(z['pairs']) for z in groups)+int(bool(special))")
p.write_text(s,'utf8')
