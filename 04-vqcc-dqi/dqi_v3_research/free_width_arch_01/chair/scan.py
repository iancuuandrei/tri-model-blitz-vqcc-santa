# SPDX-License-Identifier: Apache-2.0
"""Connect new algebraic charts to the fixed #76 mask interface. Only the changing
public linear maps are simulated. No scan generator or official replay."""
from core import *
import trace_plan as trace
from pivot import g
from functools import cache
def parity(x):return x.bit_count()&1
@cache
def ops(c):
    assert 0<c<4096
    # Mask transform rows = columns of multiplication by the point scalar.
    return g.cx_ops_for_rows(tuple(M.mul(1<<j,c) for j in range(12)))
def apply(ms,path):
    for i,j in path:ms[j]^=ms[i]
def coeffs(v):
    # Evaluate all 12 bitmask basis vectors together. Row j stores the input mask
    # transpose action on the jth basis element of the Chien value.
    u=[1<<i for i in range(12)]
    path=ops(v);apply(u,path)
    assert u==[M.mul(1<<j,v) for j in range(12)]
    a=u[:];apply(a,path[::-1])
    assert a==[1<<i for i in range(12)]
    return u
def main():
    src=LAB/'source76';fusion=src/'stack/fixed_input/runs/20261118T033800Z-dqi-block-source/fusion_hook.py'
    part=(src/'trace_scan.py').read_text(encoding="utf-8-sig")
    assert '11*(4026-|Z|)-259+rank(H[:,Z])' in part and 'FULL[1:70]' in part
    assert 'source_multiplier' in fusion.read_text()
    with zipfile.ZipFile(src/'vendor'/'dqi_source.zip') as archive:
        name,=[k for k in archive.namelist() if k.endswith('/adaptive_gauge64.py')]
        impl=archive.read(name).decode()
        assert 'factor = F.mul(adaptive[\'values\'][index], F.invert(divisor))' in impl
        assert 'factor, inverse=True' in impl
    points=trace.SCAN
    assert len(set(points))==len(points)==4026 and set(trace.FULL[1:70]).isdisjoint(points)
    G=[0,1]
    for x in trace.FULL[1:70]:G=M.pmul(G,[x,1])
    assert all(not M.peval(G,x) for x in trace.FULL[:70])
    U=p.v.U;P=list(map(int,K76().ravel()))
    paths=collections.Counter();loaded=hashlib.sha256()
    for x in points:
        u=M.peval(U,x);v=M.peval(P,x);pp=M.mul(v,v);scale=M.mul(u,pp)
        assert scale!=0
        base=M.div(M.peval(G,x),x)
        orig=M.div(base,scale)
        for tag,f,c in [('K76',orig,scale),('raw_DK',base,1),('raw_DN_then_S3',M.div(base,pp),pp),('S3_only',M.div(base,u),u)]:
            cols=coeffs(f)
            paths[tag]+=2*len(ops(f))
            assert all(M.mul(c,col)==M.mul(base,1<<j) for j,col in enumerate(cols))
            loaded.update(b''.join(int(y).to_bytes(2,'little') for y in cols))
    assert len(trace.plan()[2])==259
    # No extra quantum scratch or classical scratch for these in-place linear circuits.
    # Exact maps imply same zero-mask set, hence same shortening decisions, for all masks.
    print('VERIFIED mask remap',len(points),paths,'CX front+restore',flush=True)
    store('scan',dict(VERIFIED=dict(scope="Changed scaling network only, full independent mask basis at every active point, plus inverse. Original classically conditioned shortening untouched.",
        weighted_reference=102400,historical_reference=14,points=len(points),omitted=69,payload_charts=4,independent_bit_test_pairs=len(points)*12*12*4,
        signature=loaded.hexdigest(),original_trace_reference=digest(src/'trace_scan.py'),adaptive_sha256=hashlib.sha256(impl.encode()).hexdigest(),
        source_hook=digest(fusion),closures=259,from_binary_elimination_classical_CX=dict(paths),linear_value_errors=0,mask_inverse_errors=0,
        extra_T=0,extra_classical_bits=0,extra_quantum_bits=0),
        PROJECTED=dict(conditional="Complete gauge compensation and same mask transport, with monic lead loaded as a public 12-qubit word for scan and unprepared afterwards.",
            unmodified_chien_charged_mean=COST,fresh_scan_Q=840+12+24,build=False,net_saving=None)))
if __name__=='__main__':main()
