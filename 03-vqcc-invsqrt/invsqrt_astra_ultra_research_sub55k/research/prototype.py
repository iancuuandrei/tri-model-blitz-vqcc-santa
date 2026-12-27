# SPDX-License-Identifier: Apache-2.0
"""Source-only, local experiments built from a hash-checked copy of #69."""
from common import *
import zipfile
PARENT=BASE.parent/'invsqrt_astra69_main_ho_cubic_q36/source.zip'
def fresh(name):
    assert name.isidentifier()
    z=BASE/'work'/name
    assert not z.exists(),z
    z.mkdir()
    assert sha(PARENT)=='211a613ea03649362c346cc0e017be4b931abb236a6c1d8d84b42a6ca457a438'
    with zipfile.ZipFile(PARENT) as archive:
        for i in archive.namelist():
            assert (z/i).resolve().is_relative_to(z)
            if i not in ('MANIFEST.sha256','expected.sha256'):archive.extract(i,z)
    return z
def replace(file,old,new,n=1):
    s=file.read_text(encoding='utf-8')
    assert s.count(old)==n,(file,old,s.count(old))
    file.write_text(s.replace(old,new),encoding='utf-8',newline='\n')
def bridge(z):
    """HMR for DIV1 carry 2 on inverse row 7. Phase identity uses inverse row 6."""
    f=z/'front.py'
    replace(f,'    history = []\n','''    history = []
    # The inverse traverses 7 before 6. Allocate this outcome before either
    # row is assembled. Its phase will be paid while carry 2 of row 6 is live.
    cross = c.bit()
''')
    replace(f,'else:plus(c,[x]+bits,[y]+tgt,a)','else:plus(c,[x]+bits,[y]+tgt,a,release=(2,cross) if j==7 else None)')
    replace(f,'        plus(c, bits, tgt, cin)\n','''        plus(c, bits, tgt, cin,settle=(cross,sig[5],sig[4]) if j==6 else None)
''')
    f=z/'core.py'
    replace(f,'def plus(c, src, tgt, cin=None, extra=()):','def plus(c, src, tgt, cin=None, extra=(), release=None, settle=None):')
    replace(f,'NW.game_add(c, src, tgt, cin, debts, C)','NW.game_add(c, src, tgt, cin, debts, C,release=release,settle=settle)')
    f=z/'vendor/invsqrt_fc_narrow.py'
    replace(f,'def game_add(c, src, tgt, cin, debts, C, top_phase=None):','def game_add(c, src, tgt, cin, debts, C, top_phase=None, release=None, settle=None):')
    replace(f,'        fresh.add(r)\n        if first:', '''        fresh.add(r)
        if settle and r == 2 and first:
            # At this boundary s=tgt[-1], a=cin, b=sig[5], d=sig[4].
            # c2(row 7) = 1 ^ maj(a,b,d) ^ s*(b ^ A1 ^ A2 ^ T2 ^ c1 ^ c2).
            # A and T are the source and still unmodified target in row 6.
            m,b,d = settle
            s=tgt[-1]
            assert n==12 and F==0
            c.neg(m)
            for u,v in ((cin,b),(cin,d),(b,d)):c.cz(u,v,m)
            for u in (b,src[1],src[2],tgt[2],carry[1][1],carry[2][1]):
                c.cz(s,u,m)
        if first:''')
    replace(f,'        g = c.hmr(t)\n        c.free_([t])','''        if release and r == release[0]:
            # None marks a sign committed to the following inverse row.
            c.ops.append(("HMR",t,release[1]))
            g=None
        else:
            g = c.hmr(t)
        c.free_([t])''')
    replace(f,'                pending[k] = b','                if b is not None:pending[k] = b')
    replace(f,'    assert got is not None and abs(got - cost) < 1e-9','    assert got is not None and abs(got + (0.5 if release else 0) - cost) < 1e-9')
if __name__=='__main__':
    dest=fresh(sys.argv[1])
    bridge(dest)
