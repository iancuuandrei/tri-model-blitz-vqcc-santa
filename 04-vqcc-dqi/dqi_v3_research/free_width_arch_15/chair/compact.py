# SPDX-License-Identifier: Apache-2.0
"""A single edge bit per level. Uses R12/neon_regular's reversed overflow
and fold on fixed wire slices, and R12/deferred's four-visit sign service.
No access to a stop index, an exception flag or a sampled measurement.
"""
from regression import *
import deferred as late
from collections import Counter

def stops(s,A,B,e,undo):
    # t_i = [X^i divides gcd(A,B)]. Inputs at this boundary are monomial.
    # Slots 3..17 change to single-hit indicators. No stop is stored at 2.
    t=e.copy(); t[1]=s.alloc(1)
    def pair(i):
        nr.zero(s,A[i-1]+B[i-1],t[i],t.get(i-1))
    pair(1);pair(2)
    if not undo:
        for i in range(3,18):pair(i)
        for i in range(3,17):s.cx(t[i+1],t[i])
    else:
        for i in range(16,2,-1):s.cx(t[i+1],t[i])
        for i in range(17,2,-1):pair(i)
    pair(2);pair(1);s.release(t[1])

def detect_edge(s,m,b,c,flag,edge,u,up):
    if m<=2:
        nr.detect_and_stop(s,m,b,c,flag,None,u,up)
        return
    z=s.alloc(1)
    def lower():
        nr.zero(s,c[0]+c[1],z)
        s.cx(z,edge)
        s.cx(edge,z)
    def restore():
        s.cx(edge,z)
        s.cx(z,edge)
        nr.zero(s,c[0]+c[1],z)
    def change():
        s.cx(z,flag)
        nr.cadd(s,z,b[-1],c[0])
    def hit():
        def tilt():
            nr.axpy(s,b[-1],c[0],1^nr.M.mul(2,nr.param(m)))
            nr.axpy(s,b[0],c[0],2)
        tilt();nr.zero(s,c[0],z,flag);tilt()
    if up:hit();change();restore()
    else:lower();change();hit()
    s.release(z)

def transit(s,m,down,e,u,work,inside):
    # At the outer cut the stored bit b is an up-step of r.
    # At the inner cut the same wire stores the reverse up-step f.
    tmp=s.alloc(1)
    b,f=(e[m],tmp) if down else (tmp,e[m])
    if m==2:b=None
    if m==17:f=None
    def infer(dst,other):
        if dst is None:return
        if other is None:s.cx(u[0],dst)
        else:
            s.x(other);s.ccx(u[0],other,dst);s.x(other)
    if down:
        infer(f,b)
        if not inside:work(b,f)
        if b is not None:nr.unary_inc(s,b,u,nr.r_cap(m-1))
        if f is not None:nr.unary_dec(s,f,u,nr.r_cap(m))
        if inside:work(b,f)
        infer(b,f)
    else:
        infer(b,f)
        if inside:work(b,f)
        if f is not None:nr.unary_inc(s,f,u,nr.r_cap(m))
        if b is not None:nr.unary_dec(s,b,u,nr.r_cap(m-1))
        if not inside:work(b,f)
        infer(f,b)
    s.swap([tmp],[e[m]]);s.release(tmp)

def middle(s, G, tape, e, u, rev, *, fuse=False, conv=nr.masked_x_conv, grid=False):
    """Fixed-geometry 17-word central fold handling arbitrary bad[17..3] trajectories.
    Uses the exact same 34 G wires, exact same 17 tap positions, and zero extra
    bilinear products vs quadratic.py.
    """
    # Build the exact static wire slices (R_prev, V_prev, R_next, V_next) for m=2..17
    r = []
    v = [0]
    layers = []
    taps = []
    for m in range(2, 18):
        R_prev, V_prev = list(r), list(v)
        if m <= 9:
            V_next = R_prev + [2 * m - 3, 2 * m - 2]
            R_next = list(V_prev)
        else:
            V_next = list(R_prev)
            taps.extend(V_prev[:2])
            R_next = list(V_prev[2:])
        layers.append((m, R_prev, V_prev, R_next, V_next))
        r, v = R_next, V_next
    taps.extend(v)
    assert not r and len(v) == 1 and sorted(taps) == list(range(17))

    for up in (False, True):
        if up:
            for i, j in enumerate(taps):
                s.swap(G[j], G[i + 17])

        seq = list(reversed(layers)) if up else layers
        for m, Rp_idx, Vp_idx, Rn_idx, Vn_idx in seq:
            R_prev = [G[i] for i in Rp_idx]
            V_prev = [G[i] for i in Vp_idx]
            R_next = [G[i] for i in Rn_idx]
            V_next = [G[i] for i in Vn_idx]
            def body(bad_b,nf_b):
                L_R = len(R_prev)

                def pre_swap():
                    if nf_b is not None and L_R > 0:
                        # b_(m-1) is present in e[m-1] on both passes.
                        combine=fuse and m>=4
                        if combine:s.cx(e[m-1],nf_b)
                        nr.cswap_words(s, nf_b, R_prev, V_prev[:L_R])
                        if combine:s.cx(e[m-1],nf_b)

                def post_swap():
                    if fuse and m<=15:return
                    if bad_b is not None:
                        if m <= 9:
                            nr.cswap_words(s, bad_b, V_next[:m - 1], R_next)
                        else:
                            nr.cswap_words(s, bad_b, V_next[:len(R_next)], R_next)

                if grid:
                    # In 1,X,Q,XQ,... the join and the trim become
                    # wire shifts and the tap is the symmetric matrix
                    # [[0,1],[1,1]]. Its inverse is selected by rev.
                    def tap():
                        x,y=V_prev[:2]
                        if rev:s.swap(x,y)
                        nr.add(s,y,x)
                        if not rev:s.swap(x,y)
                    if up:post_swap()
                    else:pre_swap()
                    if m<=9:
                        if not up:nr.rotate_right2(s,V_next)
                        conv(s,m,'full',tape[m],V_prev,V_next,nf_b,u,up!=rev)
                        if up:nr.rotate_right2(s,V_next,True)
                    else:
                        if up:tap()
                        conv(s,m,'high',tape[m],V_prev,V_next,nf_b,u,up!=rev)
                        if not up:tap()
                    if up:pre_swap()
                    else:post_swap()
                    return
                if not up:
                    # u currently holds r_{m-1}.
                    pre_swap()
                    if m <= 9:
                        nr.inner_join(s, m, V_next, V_prev, nf_b, u, up=False, rev=rev)
                        conv(s, m, 'full', tape[m], V_prev, V_next, nf_b, u, trans=rev)
                    else:
                        nr.outer_trim(s, m, R_prev, V_prev, nf_b, u, up=False, rev=rev)
                        conv(s, m, 'high', tape[m], V_prev, V_next, nf_b, u, trans=rev)
                        nr.outer_tap(s, m, R_prev, V_prev, bad_b, nf_b, u, up=False, rev=rev)
                    post_swap()

                else:
                    # u currently holds r_m; step back to r_{m-1} first.

                    post_swap()
                    if m <= 9:
                        conv(s, m, 'full', tape[m], V_prev, V_next, nf_b, u, trans=not rev)
                        nr.inner_join(s, m, V_next, V_prev, nf_b, u, up=True, rev=rev)
                    else:
                        nr.outer_tap(s, m, R_prev, V_prev, bad_b, nf_b, u, up=True, rev=rev)
                        conv(s, m, 'high', tape[m], V_prev, V_next, nf_b, u, trans=not rev)
                        nr.outer_trim(s, m, R_prev, V_prev, nf_b, u, up=True, rev=rev)
                    pre_swap()
            transit(s,m,up,e,u,body,True)

def compact(s,w,reverse,*,tail=nr.common_ext,fold=middle,endpoint=nr.quad.top,fuse=False):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    start=s.t_count();price=Counter()
    def task(name,fn,*args):
        t=s.t_count();fn(s,*args)
        price[name]+=s.t_count()-t
    if not reverse:
        s.by_place={m:{} for m in range(2,18)}
        s.initial_signs=frozenset(s.hmr_targets)
    A,B=w[:36:2],w[1:36:2]
    U,V=w[36:70:2],w[37:70:2]
    W=U+V
    def swap_uv():
        for a,b in zip(U,V):s.swap(a,b)
    if reverse:swap_uv()
    raw=s.alloc(16);e=dict(enumerate(raw,2))
    task('precode',stops,A,B,e,False)
    task('endpoint',endpoint,A,B,W,False,reverse)
    for x in (B,A[:-1]):nr.quad.linear(s,'grid',x,False,False)
    nr.quad.linear(s,'grid',W[:-1],False,reverse)
    steps={};G=[None]*33+[W[-1]];tape={}
    b,c,f=B,A[:-1],W[:-1]
    for m in range(17,0,-1):
        steps[m]=b,c,f
        if m>1:
            G[2*m-3:2*m-1]=f[:2];tape[m]=b[:2]
            b,c,f=c,b[2:],f[2:]
        else:G[0]=f[0]
    assert set(sum(G,[]))==set(sum(W,[]))
    flag=s.alloc(1);u=s.alloc(8)
    for up in (False,True):
        if up:task('fold',fold,G,tape,e,u,reverse)
        for m in (range(1,18) if up else range(17,0,-1)):
            b,c,f=steps[m]
            def correct():
                task('detect',detect_edge,m,b,c,flag,e.get(m),u,up)
            def row(bad,nf):
                def pre():
                    if bad is None:return
                    if fuse and m<=15:
                        # Heads were needed by detect_edge. The two tails
                        # of length m-2 have not been touched since row m+1.
                        task('routing',nr.cswap_words,bad,b[:2],c[:2])
                        s.cx(e[m+1],bad)
                        task('routing',nr.cswap_words,bad,b[2:m],c[2:m])
                        s.cx(e[m+1],bad)
                    else:task('routing',nr.cswap_words,bad,b[:m],c[:m])
                def post():
                    length=min(2,m-1) if fuse else m-1
                    if nf is not None:task('routing',nr.cswap_words,nf,b[2:2+length],c[:length])
                def digits():
                    if m<=9:
                        z=s.alloc(12);task('routing',nr.cswap,u[m-2],c[1],z)
                    task('digits',late.cross,c[:2],b[:2],f[:2],up,reverse,m,s.by_place[m])
                    if m<=9:
                        task('routing',nr.cswap,u[m-2],c[1],z);s.release(z)
                if not up:pre();digits()
                else:post()
                task('tails',tail,m,b,c,f,bad,u,up!=reverse)
                if up:digits();pre()
                else:post()
            if not up:correct()
            if m==1:
                t=s.t_count()
                v=nr.make(s,c[0],False)
                nr.scale(s,c[0],v,f[0],not reverse)
                nr.clear(s,c[0],v,False)
                price['scalar']+=s.t_count()-t
            else:
                d=s.t_count()-sum(price.values())
                transit(s,m,not up,e,u,row,False)
                price['edge']+=s.t_count()-sum(price.values())-d
            if up:correct()
            assert s.live==877
    s.release(u);s.release(flag)
    for x in (B,A[:-1]):nr.quad.linear(s,'grid',x,True,True)
    nr.quad.linear(s,'grid',W[:-1],True,reverse)
    task('endpoint',endpoint,A,B,W,True,reverse)
    task('precode',stops,A,B,e,True)
    s.release(raw)
    if not reverse:swap_uv()
    if not reverse:
        assert len(s.hmr_targets)==len(old[0])+16*102
        assert all(all(dst[k]==v for k,v in src.items()) for src,dst in zip(old,(s.hmr_targets,s.hmr_paid)))
    else:
        assert not any(s.by_place.values())
        assert set(s.hmr_targets)==set(s.hmr_paid)==s.initial_signs
        del s.by_place,s.initial_signs
    assert s.live==852 and sum(price.values())==s.t_count()-start
    return dict(price)

def gates(src,tgt,solver=compact,anc=87):
    """Exact mirror of dual_solver17.gate_test without round-03 peak cap W.
    Verifies exact forward outputs, phase probe, exact return restoration,
    every HMR sign lane, and zero unclean scratch.
    """
    n = len(src)
    w = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
    s = nr.g.ExactGateSim(nr.pack(src.T), n, anc, 852)
    before = s.v.copy()
    f = solver(s, w, False)
    assert s.live==852 and not any(s.v[i] for i in s.spare)
    pending=len(s.hmr_targets);assert pending==1632
    nr.equal(s, nr.order(w), tgt.T)
    mid = s.next_mid
    ops = s.ops.copy()
    a = s.t_count()
    phase = nr.ag.phase_probe(s, 852)
    after = s.ops.copy()
    b = solver(s, w, True)
    s.check_clean()
    assert s.v == before and s.phase == phase and s.live == 852
    assert s.hmr_checked_lanes == s.next_mid * n and not s.hmr_targets
    ret_ops = {k: s.ops[k] - after[k] for k in s.ops if s.ops[k] - after[k]}
    rec = dict(
        rows=n,pending_at_phase=pending,
        forward_T=a,
        return_T=s.t_count() - a,
        peak_Q=s.peak,
        HMR_forward=mid,
        HMR_return=s.next_mid - mid,
        sign_lane_pairs=s.hmr_checked_lanes,
        forward_ops=dict(ops),
        return_ops=ret_ops,
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
        forward_ledger=f,
        return_ledger=b,
        input_sha=nr.sha(src),
        output_sha=nr.sha(tgt),
    )
    print('VERIFIED', n, rec['peak_Q'], a, rec['return_T'], rec['sign_lane_pairs'], f, b, flush=True)
    return rec


def study(fn,quick,anc):
    x,y,v=nr.build_exceptional_suite()
    h=gates(x,y,fn,anc)
    a,b,w=nr.quad.fixture(quick)
    d=gates(a,b,fn,anc)
    for k in ('forward_T','return_T','forward_ops','return_ops','forward_ledger','return_ledger','peak_Q'):
        assert d[k]==h[k]
    if not quick:
        assert len(x)==3325 and len(a)==103078
        old=read(ROOT12/'receipts'/'quadratic.json')['VERIFIED']
        assert old['cohorts']==json.loads(json.dumps(w))
        for k in ('input_sha','output_sha'):assert d[k]==old['physical'][k]
    return dict(directed=v,directed_gates=h,reference=w,reference_gates=d)

def main():
    check7()
    q='--fast' in sys.argv
    res=study(compact,q,87)
    finish15('compact',res)

if __name__=='__main__':main()
