# SPDX-License-Identifier: Apache-2.0
"""Emit a 28-CSWAP core in both directions. Count its necessary interface explicitly."""
from release import *
body='''
# Experimental common shift core. Displaced top bits are routed back after
# the core. Thresholds P1 and P9 always occur together in the controls.
NET9 = _butterfly_net(9, 9)
CORE28 = [(lane, a, b, tuple(terms)) for lane, net in enumerate((NET10, NET9))
          for _, a, b, terms in net]
LEADS = [(0, 0, 10, (1, 3, 9)), (0, 2, 10, (3,)),
         (1, 0, 9, (1, 2, 9)), (1, 1, 9, (2,)),
         (1, 0, 10, (1, 3, 9)), (1, 2, 10, (3,))]


def _switches(c, X, P, s, rows, compressed=False):
    for lane, a, b, terms in rows:
        assert (1 in terms) == (9 in terms)
        taps = [P[j] for j in terms if not (compressed and j == 9)]
        for t in taps:
            c.cx(t, s)
        c.cswap(s, X[2*a + lane], X[2*b + lane])
        for t in reversed(taps):
            c.cx(t, s)


'''
forward='''    # The previously extracted leading odd bit bypasses all switches.
    s = c.alloc(1)[0]
    _switches(c, X, P, s, CORE28)
    _switches(c, X, P, s, LEADS[:4])

'''
inverse='''    # Recover (P1 XOR P9, P2, ..., P8). Each threshold list
    # includes both of P1 and P9 or neither of them.
    p6 = c.and_compute(f2, f1)
    c.cx(p6, f2)
    p5 = c.and_compute(f2, f0)
    c.cx(p6, f2)
    c.cx(f3, p5)
    c.cx(p6, p5)
    c.cx(p6, f1)
    p3 = c.and_compute(f1, f0)
    c.cx(p6, f1)
    c.cx(f2, p3)
    c.cx(f3, p3)
    p7 = c.and_compute(p6, f0)
    c.cx(f3, p7)
    c.cx(f3, p6)
    c.cx(f3, f2)
    c.xor(f1, f2, p6, f3)
    T = [None, f0, f1, p3, f2, p5, p6, p7, f3]
    c.xor(f0, *T[2:])
    c.fold_e_phase = c.bit()
    c.z(p7, c.fold_e_phase)
    aux = c.alloc(1)[0]
    _switches(c, X, T, aux, reversed(LEADS), compressed=True)
    _switches(c, X, T, aux, reversed(CORE28), compressed=True)
    c.free_([aux])

    # The unshifted top pair makes P1 affine. Turn P1 XOR P9 into P9
    # and reuse its slot for P1 after the measurement.
    c.xor(f0, "1", X[20], X[21])
    for j in range(9, 1, -1):
        m = c.hmr(f0 if j == 9 else T[j])
        if j == 9:
            c.xor(f0, "1", X[20], X[21])
        a, b = X[22-2*j], X[23-2*j]
        c.x(a)
        c.x(b)
        c.ccz(T[j-1], a, b, m)
        c.x(b)
        c.x(a)
    c.xor(f0, "1", X[20], X[21])
    c.free_(T[1:])
'''
def emit(src,filename='core28.patch'):
    name='vendor/norm_root.py'
    old=(src/name).read_text(encoding='utf-8')
    a=old.index('    # Pruned zero-supported butterfly')
    b=old.index('    # Restore bit 21',a)
    i=old.index('    # Besides the four binary bits',b)
    j=old.index('    c.blocks[bid] = c.ops',i)
    new=old[:a]+forward+old[b:i]+inverse+old[j:]
    new=new.replace('def st_norm(',body+'def st_norm(')
    new=new.replace('    # Independent inverse networks also record selected switch differences.', '    # Reverse uses all three lead positions.')
    patch=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+name,'b/'+name))
    (HERE/filename).write_text(patch,encoding='utf-8',newline='\n')
    (src/name).write_text(new,encoding='utf-8',newline='\n')
def symbolic():
    from core import norm_root as a
    rows=[]
    for inv in (False,True):
        for lane in (0,1):
            L=11 if inv or not lane else 10
            for k in range(10):
                w=list(range(L-k))+[-1]*k
                core=[e for e in a.CORE28 if e[0]==lane]
                extra=[e for e in a.LEADS[:6 if inv else 4] if e[0]==lane]
                def play(seq):
                    for _,i,j,terms in seq:
                        if sum(k>=t for t in terms)&1:w[i],w[j]=w[j],w[i]
                play(core);cut=w.copy();play(extra)
                assert w==[-1]*k+list(range(L-k))
                play(reversed(extra));play(reversed(core))
                assert w==list(range(L-k))+[-1]*k
                rows.append(dict(direction='reverse' if inv else 'forward',lane=lane,k=k,after_core_before_leads=cut))
    return dict(core=a.CORE28,leads=a.LEADS,forward_lead_count=4,inverse_lead_count=6,states=rows)
if __name__=='__main__':
    frozen()
    with tempfile.TemporaryDirectory(dir=HERE) as name:
        src=Path(name).resolve()
        assert src.parent==HERE
        with zipfile.ZipFile(ARCHIVE) as z:
            assert all((src/p).resolve().is_relative_to(src) for p in z.namelist())
            z.extractall(src)
        (src/'tmp').mkdir(exist_ok=True)
        emit(src);use(src)
        support=symbolic()
        proof=check(0,45)
        import build,ledger,audit_cost
        out=src/'output'
        with (HERE/'core28.log').open('w',encoding='utf8') as f,contextlib.redirect_stdout(f):
            build.build()
            ledger.compute('output')
        c=audit_cost.count(out/'invsqrt.kmx')
        stage=json.loads((out/'stages.json').read_text())
        ref=json.loads((KEY/'output/stages.json').read_text())
        assert stage['stages'][1:]==ref['stages'][1:]
        assert c['expected']==stage['expected_toffolis']
        if '--native' in sys.argv:
            import subprocess
            subprocess.run(['wsl.exe','--exec','/bin/bash','./native.sh',src.name],cwd=HERE,check=True)
            native=json.loads((HERE/'core28.native.json').read_text())
            assert native['circuit_sha256']==digest(out/'invsqrt.kmb') and native['verified_shots']==N and native['failed_shots']==0
        save('core28.json',dict(norm=proof,source_sha256=digest(ARCHIVE),patch_sha256=digest('core28.patch'),
            kmb_sha256=digest(out/'invsqrt.kmb'),kmx_sha256=digest(out/'invsqrt.kmx'),stage=stage['stages'][0],
            full_expected=stage['expected_score'],removed=1426-c['expected'],exact_count=c,network=support,build_log_sha256=digest('core28.log')))



