# SPDX-License-Identifier: Apache-2.0
"""Repeated-place lookahead vs scalar CRT, and live cost of six cached norm bits."""
import json, random
from field import *
from hermite import npstage
from extract import order
def df(p):return [v if i%2 else 0 for i,v in enumerate(p) if i]
from functools import cache
@cache
def charts(j,n):
    t=2*order[j];alpha=4096^t
    for degree,jet in ((n+1,True),(n,False)):
        nsamples=degree+1-(4 if jet else 2)
        def pack(p):
            lo=sum(peval(p,x)<<(12*x)for x in range(nsamples))
            z=peval(p,alpha,k)
            if jet:z|=peval(df(p),alpha,k)<<24
            return lo|(z<<(12*nsamples))
        invcols([pack([0]*i+[1<<b])for i in range(degree+1)for b in range(12)])
def pair(j,n,rng):
    # First Y=q*N+P*D, then D=q*E+Q*N. Degrees Y=n+1, D=n, N=n-1, E=n-2.
    t=2*order[j];alpha=4096^t
    q=[ka(t),1,1]
    ev=lambda p:peval(p,alpha,k)
    def rpoly(n):return [rng.randrange(4096)for _ in range(n)]
    N,E,P,Q=rpoly(n),rpoly(n-1),rpoly(2),rpoly(2)
    D=padd(pmul(q,E),pmul(Q,N))
    Y=padd(pmul(q,N),pmul(P,D))
    b=ev(D)
    if not b or not ev(N):return None
    c=Check()
    p,err=npstage(c,b,ev(Y))
    assert not err and p==ev(P)
    c.pay(ev(P),p,24)
    p1=p>>12;p0=(p&4095)^f(p1,t)
    # A true early second denominator, without having reconstructed any N coefficient.
    yprime,dprime=ev(df(Y)),ev(df(D))
    rho=yprime^k(p,dprime)^ks(b,p1)
    assert rho==ev(N)
    # This order uses Y(alpha), Yprime(alpha), then n-2 base coordinates.
    # After the first closure only the 2nd pair has to change before b is replaced.
    # Audit invertibility by checking the public binary columns for each chart once.
    charts(j,n)
    qh,err=npstage(c,rho,b)
    assert not err and qh==ev(Q)
    c.pay(ev(Q),qh,24)
    # Complete both CRT interpolations from their already known quadratic residues.
    def restore(Y,D,p,deg):
        pts=list(range(deg-2))
        h=p>>12;lo=(p&4095)^f(t,h)
        vals=[f(fi(peval(q,x)),peval(Y,x)^f(lo^f(x,h),peval(D,x))) for x in pts]
        low=interp(pts,vals)
        van=[1]
        for x in pts:van=pmul(van,[x,1])
        return low,van
    lo,van=restore(Y,D,p,n)
    rem=k(rho^ev(lo),ki(ev(van)))
    def poly(a):return [(a&4095)^f(t,a>>12),a>>12]
    recovered=padd(lo,pmul(van,poly(rem)))
    assert recovered==N
    last=list(range(n-1))
    recovered_E=interp(last,[f(fi(peval(q,x)),peval(D,x)^f(peval(poly(qh),x),peval(recovered,x))) for x in last])
    assert recovered_E==E
    assert c.finish()==(676,24)
    return c.checked,int((rho^ks(b,p1))!=ev(N))
def cache_model():
    # 12 for N, six copied C, six consumed by C^-1, six for scale.
    # Preserve N until N*P has been paid. Norm entry masks use the copied C.
    n=0
    for v in range(4096):
        C=n6(v);w=gi(C)
        assert f(v,cj6(v))==enc[C]
        for x in (0,1,2,4,8,16,32,63):
            y=g(x,w)
            if C:assert g(y,C)==x
            assert gi(C)==w
            n+=1
    return dict(pairs=n,extra_live=6,Q=895,T_per_head=323,
        raw_saving=495,per_head_recovered_phase_static=4,
        comment='C copy removes only the 15 regeneration products. Keep the masked inverse trace.')
def run():
    rng=random.Random(47908);checks=bad=cases=0
    for j in range(1,17):
        for _ in range(32):
            answer=pair(j,35-2*j,rng)
            if answer is not None:
                a,b=answer;checks+=a;bad+=b;cases+=1
    assert cases==512 and bad
    return dict(pairs=cases,hmr_word_coefficients=checks,errors=0,
        negative_missing_slope=bad,baseline_scalar_evaluations_per_pair='2r-1',
        proposal_scalar_evaluations_per_pair='2r-3',
        extra_products='99+84 per pair for derivative slot',
        net_extra_even_ignoring_alias=16*(99+84-84),peak_internal_close_helpers=24,
        placement='rho occupies Yprime(alpha). The second npclose overwrites D(alpha) with Q. D(i) for i<r-2 remains for N, and E uses the original r-1 scalar entries of D. No new qubits.',
        six_bit_cache=cache_model())
if __name__=='__main__':print(json.dumps(run(),indent=2))

