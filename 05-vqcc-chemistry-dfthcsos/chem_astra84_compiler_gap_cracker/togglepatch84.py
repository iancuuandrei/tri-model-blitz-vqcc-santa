from pathlib import Path
p=Path('banks84.py');s=p.read_text('utf8')
def rp(a,b):
    global s
    assert a in s,a
    s=s.replace(a,b,1)
rp('    if use_gauge:\n        assert np.array_equal(gd(x),gd(x[::16])[a])',"""    if use_gauge:
        bank=8 if use_gauge=='toggle' else 16
        assert np.array_equal(gd(x),gd(x[::bank])[np.arange(len(x))//bank])""")
rp('    hist=list(q.values());Lmask=0',"""    hist=list(q.values());Lmask=0
    toggle=use_gauge=='toggle'
    frozen=[];given={w:v for w,v in base.items() if w==128 or w<11}
    gw=[17+7*j for j in range(5)]
    if toggle:
        assert not checks and not special
        frozen=[pack(gd(x[0:1472:16,j])^gd(x[8::16,j])) for j in range(5)]
        assert len(_span(free+frozen))==18
        q=given.copy()""")
rp('phi=_choose_phi_184([v&MA for v in q.values()],keep,free,92)','phi=_choose_phi_184([v&MA for v in q.values()],keep,free+frozen,92)')
rp('assert len(_span(want+free))<=cap','assert len(_span(want+(free+frozen if len(q)>=ns and not (toggle and gw[0] not in q) else [])))<=cap')
rp('    # Track product residues',"""    def toggle_wires():
        z={w:v for w,v in q.items() if w not in gw}
        B=_lookup(z,MA);controls=[_solve(B,v) for v in frozen]
        assert all(w is not None for w in controls)
        events.append(('toggle',controls))
    if toggle:
        # Construct the 87-dim complement of the five low-half gauge words.
        # It contains all five differences. Their value on the tail is immaterial as b=0 there.
        T=_span(free+frozen);complement=frozen.copy()
        for i in rng.permutation(92):
            if _add(T,1<<int(i)) is None:complement.append(1<<int(i))
        assert len(complement)==79
        steer(complement,87);assert len(q)==87
        toggle_wires();q.update({w:base[w] for w in gw})
        assert len(_lookup(q,MA))==92
    # Track product residues""")
rp('blocks=chunks(ps,free,cap,rng)','blocks=chunks(ps,free+frozen,cap,rng)')
rp('    terminal=_terminal_185(base,q,93);assert terminal is not None',"""    if toggle:
        toggle_wires()
        for w in gw:del q[w]
    terminal=_terminal_185(given if toggle else base,q,93);assert terminal is not None""")
rp('    for i,w in enumerate(base):fan(w,hfan[i])',"""    for i,w in enumerate(base):
        if not toggle or w not in gw:fan(w,hfan[i])
    first_toggle=True""")
rp("        elif typ=='masked':","""        elif typ=='toggle':
            for j,g in enumerate(op[0]):
                assert bld.emit_product_to_target([3],0,list(bits(g&((1<<128)-1))),g>>128,gw[j])==1
            if first_toggle:
                for i,w in enumerate(base):
                    if w in gw:fan(w,hfan[i])
            first_toggle=False
        elif typ=='masked':""")
rp('W=writes,hi=len(hist)-ns,lo=11','W=writes,hi=len(hist)-ns+10*toggle,lo=11,conjugation_ccx=10*toggle')
rp('assert bld.ccx_count==writes+len(hist)-ns+11','assert bld.ccx_count==writes+len(hist)-ns+11+10*toggle')
p.write_text(s,'utf8')
