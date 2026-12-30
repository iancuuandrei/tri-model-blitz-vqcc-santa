# SPDX-License-Identifier: Apache-2.0
"""Fold the first two words into the neighbouring swap as well. Keep the
4-bit stop through the scan. Adapted from R15 stack + two_words and the
non-adjacency result of R15/neon_twostep.
"""
from geometry import *

def tight(s,w,reverse):
    tail=pairs;fold=partial(stack_middle,park=park_run,convolve=through)
    endpoint=nr.quad.top;park=park_run;wide=True;code=code37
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
    if reverse:
        stop=s.surviving_stop
        del s.surviving_stop
    else:
        stop=s.alloc(4)
        task('precode',code,A,B,stop)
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
    h=s.alloc(4);d=s.alloc(4);bitconst(s,d,15)
    move=move_blank if park is None else partial(park,d=d)
    if wide:tail=partial(tail,tape=tape)
    flag=None
    for up in (False,True):
        if up:task('fold',fold,G,tape,h,d,reverse)
        for m in (range(1,18) if up else range(17,0,-1)):
            b,c,f=steps[m]
            if m==2 and not up:flag=s.alloc(1)
            bad=s.alloc(1) if m>2 else None
            def boundary():
                # At m<=15 the heads from the previous clock have
                # not moved. On a preceding recovery they must move,
                # but neither a genuine stop nor an exceptional pivot
                # is possible. Test only on the complementary branch.
                if m<=2:
                    task('detect',action,m,b,c,stop,bad,flag,up)
                    return
                if m>=16:
                    if not up:task('detect',action,m,b,c,stop,bad,flag,up)
                    task('routing',nr.cswap_words,bad,b[:m],c[:m])
                    if up:task('detect',action,m,b,c,stop,bad,flag,up)
                    return
                def lift(s):
                    z=s.alloc(1);flag_eq(s,stop,m-2,z)
                    nr.cadd(s,z,b[-1],c[0])
                    flag_eq(s,stop,m-2,z);s.release(z)
                prev=s.alloc(1)
                def prev_flag(s):
                    other=s.alloc(1);pick(s,m+1,h,other)
                    toggle_f(s,m+1,d,other,prev)
                    pick(s,m+1,h,other);s.release(other)
                def combined_swap(s):
                    s.cx(prev,bad);nr.cswap_words(s,bad,b[:m],c[:m]);s.cx(prev,bad)
                def test(s):
                    s.x(prev);nr.zero(s,c[0]+c[1],bad,prev);s.x(prev)
                task('history',prev_flag)
                if up:
                    task('routing',combined_swap);task('detect',test);task('detect',lift)
                else:
                    task('detect',lift);task('detect',test);task('routing',combined_swap)
                task('history',prev_flag);s.release(prev)
            def post():
                if m==17:return
                nf=s.alloc(1)
                task('history',toggle_f,m,d,bad,nf)
                r=min(2,m-1)
                if m<=3:task('routing',nr.cswap_words,nf,b[2:2+r],c[:r])
                task('routing',move,m,tape,nf)
                task('history',toggle_f,m,d,bad,nf)
                s.release(nf)
            def path():
                if m<3:return
                if up:task('history',pick,m,h,bad)
                task('history',push,m,tape,h,d,bad,up)
                if not up:task('history',pick,m,h,bad)
            def products():
                t=s.t_count();u,clear=unary(s,m,d)
                price['history']+=s.t_count()-t
                task('tails',tail,m,b,c,f,bad,u,up!=reverse)
                t=s.t_count();clear()
                price['history']+=s.t_count()-t
            def digits():
                task('digits',digit_call,m,b,c,f,up,reverse,d,tape)
            if not up:boundary()
            if m==1:
                t=s.t_count()
                v=nr.make(s,c[0],False)
                nr.scale(s,c[0],v,f[0],not reverse)
                nr.clear(s,c[0],v,False)
                price['scalar']+=s.t_count()-t
            elif not up:
                digits();products();post();path()
            else:
                path();post();products();digits()
            if up:boundary()
            if bad is not None:s.release(bad)
            if m==2 and up:s.release(flag);flag=None
            assert s.live==864+int(flag is not None)
    bitconst(s,d,15);s.release(d);s.release(h)
    for x in (B,A[:-1]):nr.quad.linear(s,'grid',x,True,True)
    nr.quad.linear(s,'grid',W[:-1],True,reverse)
    task('endpoint',endpoint,A,B,W,True,reverse)
    if reverse:
        task('precode',code,A,B,stop)
        s.release(stop)
    else:
        s.surviving_stop=stop
        swap_uv()
    if not reverse:
        assert len(s.hmr_targets)==len(old[0])+16*102
        assert all(all(dst[k]==v for k,v in src.items()) for src,dst in zip(old,(s.hmr_targets,s.hmr_paid)))
    else:
        assert not any(s.by_place.values())
        assert set(s.hmr_targets)==set(s.hmr_paid)==s.initial_signs
        del s.by_place,s.initial_signs
    assert s.live==(852 if reverse else 856) and sum(price.values())==s.t_count()-start
    return dict(price)

def gate_run(src,tgt,solver=tight,anc=37):
    """Exact mirror of dual_solver17.gate_test without round-03 peak cap W.
    Verifies exact forward outputs, phase probe, exact return restoration,
    every HMR sign lane, and zero unclean scratch.
    """
    n = len(src)
    w = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
    s = nr.g.ExactGateSim(nr.pack(src.T), n, anc, 852)
    before = s.v.copy()
    f = solver(s, w, False)
    assert s.live==856 and not any(s.v[i] for i in s.spare)
    assert len(set(s.surviving_stop))==4 and not s.spare.intersection(s.surviving_stop)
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
        rows=n,pending_at_phase=pending,stop_bits_at_phase=4,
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


def main():
    check7()
    q='--fast' in sys.argv
    x,y,v=directed()
    proof=gate_run(x,y)
    assert proof['rows']==4181
    x,y,w=nr.build_exceptional_suite()
    directed_gates=gate_run(x,y)
    a,b,meta=nr.quad.fixture(q)
    ref=gate_run(a,b)
    for k in ('forward_T','return_T','forward_ops','return_ops','forward_ledger','return_ledger','peak_Q'):
        assert proof[k]==ref[k]==directed_gates[k]
    if q:return
    base=read(R15/'receipts'/'two_words.json')['VERIFIED']
    for k in ('input_sha','output_sha'):
        assert base['reference_gates'][k]==ref[k] and base['directed_gates'][k]==directed_gates[k]
    drop=175224-ref['forward_T']-ref['return_T']
    assert drop>2500 and ref['peak_Q']==889
    finish18('tight',dict(all_histories=proof,directed=directed_gates,reference=ref,
                          removed_vs_two_words_T=drop,paths=v))
if __name__=='__main__':main()
