# SPDX-License-Identifier: Apache-2.0
"""A measured cross-lane endpoint. Save one inverse CSWAP at the cost of a new predicate."""
from release import *
import core28 as local
import subprocess
def emit_joint(src):
    body=local.inverse
    begin=body.index('    p6 =')
    body='''    # Keep an explicit P9 to obtain P1 during the lead move.
    p9 = c.and_compute(f3, f0)
'''+body[begin:]
    i=body.index('    _switches(c, X, T, aux, reversed(LEADS)')
    j=body.index('    _switches(c, X, T, aux, reversed(CORE28)')
    body=body[:i]+'''    # First restore the even lane top E10. On class 0 the raw top
    # pair has parity 1. On all other classes both raw top bits are 0.
    _switches(c, X, T, aux, reversed(LEADS[:2]), compressed=True)
    c.cx(p9, f0)  # f0 now holds P1
    c.xor(X[21], "1", X[20], f0)
    # This wire is zero in class 0 and the normalized odd leader otherwise.
    # X[1] was zero for k>0. Its new value times P1 is the measured bit.
    c.cx(X[21], X[1])
    lead_m = c.hmr(X[21])
    c.cz(f0, X[1], lead_m)
    c.xor(X[21], "1", X[20], f0)
    c.cswap(p3, X[1], X[5])
    c.cx(p9, f0)  # P1 XOR P9
    _switches(c, X, T, aux, reversed(LEADS[2:4]), compressed=True)
'''+body[j:]
    i=body.index('    # The unshifted top')
    j=body.index('        a, b = X[22-2*j]')
    body=body[:i]+'''    c.cx(p9, f0)
    T.append(p9)
    for j in range(9, 1, -1):
        m = c.hmr(T[j])
'''+body[j:]
    local.inverse=body
    local.emit(src,'joint.patch')
if __name__=='__main__':
    frozen()
    with tempfile.TemporaryDirectory(dir=HERE) as name:
        src=Path(name).resolve()
        assert src.parent==HERE
        with zipfile.ZipFile(ARCHIVE) as z:
            assert all((src/p).resolve().is_relative_to(src) for p in z.namelist())
            z.extractall(src)
        (src/'tmp').mkdir(exist_ok=True)
        emit_joint(src)
        use(src)
        proof=check(0,45)
        import build,ledger,audit_cost
        out=src/'output'
        with (HERE/'joint.log').open('w',encoding='utf8') as f,contextlib.redirect_stdout(f):
            build.build()
            ledger.compute('output')
        c=audit_cost.count(out/'invsqrt.kmx')
        stage=json.loads((out/'stages.json').read_text())
        ref=json.loads((KEY/'output/stages.json').read_text())
        assert stage['stages'][1:]==ref['stages'][1:]
        assert c['expected']==stage['expected_toffolis']
        assert c['products_by_kind']['CSWAP']==83
        if '--native' in sys.argv:
            subprocess.run(['wsl.exe','--exec','/bin/bash','./native.sh',src.name,'joint'],cwd=HERE,check=True)
            native=json.loads((HERE/'joint.native.json').read_text())
            assert native['circuit_sha256']==digest(out/'invsqrt.kmb') and native['verified_shots']==N and native['failed_shots']==0
        save('joint.json',dict(norm=proof,source_sha256=digest(ARCHIVE),patch_sha256=digest('joint.patch'),
            kmb_sha256=digest(out/'invsqrt.kmb'),kmx_sha256=digest(out/'invsqrt.kmx'),stage=stage['stages'][0],
            full_expected=stage['expected_score'],removed=1426-c['expected'],exact_count=c,
            inverse_lead_products=5,inverse_switches=33,build_log_sha256=digest('joint.log')))

