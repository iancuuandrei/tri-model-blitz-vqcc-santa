"""Independent proof-only revision for NORM with HMR controls born inside one repair interval.
The emitter diff never touches branches.py. This produces a separate optional proof patch."""
from env_local import *
import difflib
def extended(src):
    assert hashlib.sha256(src.encode()).hexdigest()=='48ed3abcbe2ca8282c7ae8f65ccf5e33bb83c6a326391d11dc2f2d192474a229'
    def replace(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    replace('        assert all(p in pending and created[p]<begin for p in parents)\n        local={o.bit for o in ops[begin:end] if o.code==B.C_HMR}', '''        # NORM can first measure a control within a merged repair interval.
        # Enumerate it too. Inject its outcome at the actual HMR, including
        # its intrinsic sign, without treating it as an earlier sign debt.
        draw_order=[o.bit for o in ops[begin:end] if o.code==B.C_HMR]
        born=set(draw_order) & set(parents)
        assert not born or not partial
        assert all(begin<=created[p]<end for p in born)
        assert all(p in pending and created[p]<begin for p in parents if p not in born)
        local=set(draw_order)-born
        if born:
            stats['nested_controls']+=len(born)
            stats['nested_assignments']+=1<<len(parents)''')
    replace('            for i,par in enumerate(parents):\n                yes=mask>>i&1', '''            assigned={par:(mask>>i)&1 for i,par in enumerate(parents)}
            if born:
                # The engine actually measures each selected bit at its site.
                # Phase-only local outcomes stay symbolic via inner below.
                draws=iter(draw_order)
                s._outcome=lambda: s.valid.copy() if assigned.get(next(draws),0) else np.zeros_like(s.valid)
            for i,par in enumerate(parents):
                if par in born:continue
                yes=mask>>i&1''')
    replace('                    inner[o.bit]=z.q[o.q[0]].copy()', '''                    if o.bit in born:
                        assert i==created[o.bit] and o.bit not in z.bits
                        return
                    inner[o.bit]=z.q[o.q[0]].copy()''')
    replace('                    else:\n                        assert o.cond in parents', '''                    elif o.cond<0:
                        # Its PUSH mask participates in the enumerated sign.
                        assert z.stack and z.act is not None
                    else:
                        assert o.cond in parents''')
    replace('            assert not s.stack and not inner', '''            assert not s.stack and not inner
            if born:assert next(draws,None) is None''')
    replace('            for par in parents:del pending[par]', '''            for par in parents:
                if par not in born:del pending[par]''')
    replace('        stats["local_measurements"]+=len(local)', '        stats["local_measurements"]+=len(local)+len(born)')
    return src
def make():
    old=(HERE/'clean/branches.py').read_text()
    new=extended(old)
    (HERE/'branches_nested.py').write_text(new,newline='\n')
    (HERE/'branches_nested.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
        fromfile='a/branches.py',tofile='b/branches.py')),newline='\n')
    return new
if __name__=='__main__':
    new=make()
    name=sys.argv[1]
    root=use_src(name)
    os.chdir(root)
    if 'make' in sys.argv:sys.exit(0)
    import runpy
    data=runpy.run_path(str(HERE/'branches_nested.py'))
    path=root/'output/invsqrt.kmx'
    if 'quick' in sys.argv:
        B=data['B']
        ops,*_=B.parse_kmx(path)
        keys=sorted({o.bit for o in ops if o.code==B.C_BINV})
        print(data['proof_batch'](path,data['np'].arange(1,65536),{k:0 for k in keys}))
    else:
        data['proof'](path)
    print('peak',peak());assert peak()<500000000

