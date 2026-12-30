# SPDX-License-Identifier: Apache-2.0
"""Assemble the new six-product carry and Neon's reviewed END patch."""
from foldkey import *
def patchsix(z):
    shutil.copyfile(BASE/'research/carry6.py',z/'residue.py')
    f=z/'verify_logic.py';s=f.read_text()
    s=gap(s,"    a,b=run(carry_pair","    assert p[keep",'''    ref0,refd=[run(prog,dict(zip(prog['inputs'],xs)))[0] for prog in (F.res_f0,F.res_d)]
    s=(u>>7)&1
    xs[3]=xs[3]^s
    a,b=run(carry_pair,dict(zip(carry_pair['inputs'],xs)))
    got=a^((s^1)&b)
    assert np.array_equal(got[keep],(ref0^(s&refd))[keep])
    delta=got^(k>>1&1)
''')
    f.write_text(s,encoding='utf8',newline='\n')
    f=z/'domain.py';s=f.read_text()
    s=s.replace("        base,delta=run(carry_pair","        z[3]=z[3]^(sig&1)\n        base,delta=run(carry_pair").replace("base^((sig&1)&delta)","base^(((sig&1)^1)&delta)")
    assert 'z[3]=z[3]'in s
    f.write_text(s,encoding='utf8',newline='\n')
def endpatch(z):
    src=BASE/'neon/follow_end';E=src/'work'
    assert sha(src/'end_opt.patch')=='6f50c1b9d6b0e73d8ce5ceea548646c81dd426f4d0c0fef8887eab9dae128a34'
    def read(w):return ''.join(t for t in w.read_text(encoding='utf-8-sig').splitlines(keepends=True) if not t.startswith('# Modified for the December'))
    for k in ('endpoint.py','router.py','shear.py'):
        assert read(z/k)==read(src/'base'/k)
        (z/k).write_text(read(E/k),encoding='utf8',newline='\n')
    n=read(E/'scale.py');a=z/'scale.py';s=read(a)
    for start,stop,at in [('# Exact 3.5-T Stump','def _solve_post_q2','def _solve_post_q2'),
           ('def _z_mask','def eval_split_tree_into','def retire('),
           ('    X_post = np.column_stack','    return [tree, fi]','    return [tree, fi]')]:
        u=n.index(start);v=n.index(stop,u)
        assert s.count(at)==1
        s=s.replace(at,n[u:v]+at)
    s=gap(s,'def unscale(', 'def quadratic_min',n[n.index('def unscale('):n.index('def quadratic_min')])
    a.write_text(s,encoding='utf8',newline='\n')
    return {f:sha(E/f) for f in ('endpoint.py','router.py','shear.py','scale.py')}
def join(tag,mode='both',base='key1'):
    z=project(tag,base)
    extra={}
    if mode in ('both','six'):
        patchsix(z)
        extra.update(carry_restore=6,carry_program_sha256=sha(z/'residue.py'))
    if mode in ('both','end'):
        extra['neon_endpoint']=endpatch(z)
    k=json.loads((BASE/f'receipts/{base}_basis.json').read_text())
    k.update(extra);write(tag+'_basis',k)
    return z
if __name__=='__main__':join(*sys.argv[1:])
