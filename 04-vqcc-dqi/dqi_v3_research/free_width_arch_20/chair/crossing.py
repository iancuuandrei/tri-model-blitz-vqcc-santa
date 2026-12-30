# SPDX-License-Identifier: Apache-2.0
"""A 24-qubit envelope for a boundary crossing on the full R18 schedule.
Two adjacent high words are live only while the unary copy is absent.
The joint evaluation is from R15/neon_transport. High pairs, blank locations
and stop retention are from R15/two_words and R18/tight.
"""
from pathlib import Path
import sys,importlib.util
ROOT20=Path(__file__).resolve().parents[1]
R18=ROOT20.parent/'free_width_arch_18'
sys.path.insert(0,str(R18/'chair'))
from tight import *
from functools import cache

def member():
    path=R15/'neon_transport'/'check.py'
    tag=read(R15/'COUNCIL.json')['neon_transport']
    assert digest(path)==tag['script_sha256']=='7e99fd0a58bd50248e79351407b115734255957208e8d67ede95796a48420ffb'
    assert digest(path.with_name('receipt.json'))==tag['receipt_sha256']
    spec=importlib.util.spec_from_file_location('dqi_transport',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
tr=member()

def finish20(tag,v,extra=None):
    if '--fast' in sys.argv:return
    q=ROOT20/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=v,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,
        missing=extra or ['physical extraction from raw moments','coherent odd jumps in synthesis','full circuit, accounting and qualification']))
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)

def both_set(s,a,b,inv_b=False):
    if inv_b:s.x(b)
    z=s.alloc(1);s.ccx(a,b,z)
    if inv_b:s.x(b)
    def end():
        if inv_b:s.x(b)
        ms=s.hmr(z);s.pay_cz(ms[0],a,b);s.settle(ms)
        if inv_b:s.x(b)
    return z,end

@cache
def plan(m,extra):
    pts=tr.galois_points(m+extra)
    o0,n0,den=tr.galois_plan(m-1,1,m,pts[:m])
    o1,n1,pay=tr.galois_plan(2*m-3,1,m+extra,pts)
    assert (o0,o1,n0,n1)==(0,0,m-1,m-1+extra)
    assert len(den)==m and len(pay)==m+extra
    for i,(l,r,t) in enumerate(den):
        assert l==pay[i][0] and r==pay[i][1][:m-1]
    return den,pay

def common_fused(s,m,b,source,f,trans,extra):
    # The den input includes the high terms too. They are nonzero only
    # when b[:2] = alpha = 0. No data-based gate choice here.
    den,pay=plan(m,extra)
    dst=f[2:m+1+extra]
    assert len(dst)==m-1+extra
    for j,(dv,cv,tv) in enumerate(pay):
        value,end=nr.hold(s,source,cv)
        if j<m:
            a,close=nr.hold(s,b[:2],dv)
            nr.ag.spread(s,value,a,b[2:],den[j][2]);close()
        if trans:
            q,close=nr.hold(s,dst,tv);nr.ag.spread(s,value,q,f[:2],dv)
        else:
            q,close=nr.hold(s,f[:2],dv);nr.ag.spread(s,value,q,dst,tv)
        close();end()

def high_rest(s,m,b,f,bad,u,trans,begin):
    def use(z,uv,tv,rhs):
        if trans:
            a,end=nr.hold(s,rhs,tv);nr.ag.spread(s,z,a,f[:2],uv)
        else:
            a,end=nr.hold(s,f[:2],uv);nr.ag.spread(s,z,a,rhs,tv)
        end()
    end=nr.r_bad_cap(m)+1
    assert (m+end)%2==0 and (m+begin)%2==0
    for j in range(begin,end,2):
        lo=m+j
        rhs=f[lo:lo+3];assert len(rhs)==3
        x,cx=both_set(s,bad,u[j-1]);y,cy=both_set(s,bad,u[j])
        z,_=nr.mask(s,y,b[m-j-1])
        use(z,(0,1),(2048,0,1),rhs)
        nr.cadd(s,x,b[m-j],z)
        use(z,(1,1),(0,1,0),rhs)
        nr.cadd(s,y,b[m-j-1],z)
        use(z,(1,0),(1,1,0),rhs)
        ids=s.hmr(z)
        for mid,i in zip(ids,b[m-j]):s.pay_cz(mid,x,i)
        s.settle(ids);cy();cx()

def crossing(s,m,b,c,f,bad,d,trans,tape,price,*,decoder=unary):
    assert s.live==865
    def counted(key,func,*args):
        t=s.t_count();res=func(*args);price[key]+=s.t_count()-t
        return res
    def unary_copy():
        u,clear=counted('history',decoder,s,m,d)
        return u,lambda:counted('history',clear)
    u,clear=unary_copy()
    if m==2:
        counted('low',tr.common_ext,s,m,b,c,f,bad,u,trans)
        clear()
        return
    extra=1 if m%2 else 2
    rb=nr.r_bad_cap(m)
    mask_low=(extra==1 and len(u)>0)
    def exchange():
        for j,k in enumerate(u,1):
            if mask_low and j==1:continue
            if j>rb:ctrl,done=k,None
            else:ctrl,done=both_set(s,k,bad,True)
            nr.cswap(s,ctrl,c[m-j],tape[m+j][1])
            if done:done()
    counted('low',exchange)
    t=s.t_count()
    lo=c[1:].copy()
    if mask_low:
        if rb:ctrl,done=both_set(s,u[0],bad,True)
        else:ctrl,done=u[0],None
        s.x(ctrl);lo[-1],unused=nr.mask(s,ctrl,c[-1]);s.x(ctrl)
        if done:done()
    if extra==2:
        ctrl,done=both_set(s,u[0],bad)
        h1,unused=nr.mask(s,ctrl,b[m-1]);done()
    price['masks']+=s.t_count()-t
    if mask_low or extra==2:clear()
    t=s.t_count()
    h0,close0=nr.mask(s,bad,b[m])
    price['masks']+=s.t_count()-t
    assert s.live==(889 if m!=17 else 877)
    counted('joint',common_fused,s,m,b,lo+[h0]+([h1] if extra==2 else []),f,trans,extra)
    close0()
    if mask_low or extra==2:u,clear=unary_copy()
    t=s.t_count()
    if mask_low:
        if rb:ctrl,done=both_set(s,u[0],bad,True)
        else:ctrl,done=u[0],None
        s.x(ctrl);ids=s.hmr(lo[-1])
        for k,r in zip(ids,c[-1]):s.pay_cz(k,ctrl,r)
        s.settle(ids);s.x(ctrl)
        if done:done()
    if extra==2:
        ctrl,done=both_set(s,u[0],bad)
        ids=s.hmr(h1)
        for k,r in zip(ids,b[m-1]):s.pay_cz(k,ctrl,r)
        s.settle(ids);done()
    price['masks']+=s.t_count()-t
    counted('low',exchange)
    counted('overflow',high_rest,s,m,b,f,bad,u,trans,extra)
    clear()
    assert s.live==865

def sweep(s,w,reverse,*,tail_op=crossing,middle_op=stack_middle,park_op=park_run,
          conv_op=through,push_op=push,recovery_op=toggle_f,digit_op=digit_call,
          prior_op=None,lift_op=None,post_op=None):
    fold=partial(middle_op,park=park_op,convolve=conv_op)
    endpoint=nr.quad.top;park=park_op;code=code37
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
                    if lift_op is not None:return lift_op(s,stop,m,b,c)
                    z=s.alloc(1);flag_eq(s,stop,m-2,z)
                    nr.cadd(s,z,b[-1],c[0])
                    flag_eq(s,stop,m-2,z);s.release(z)
                prev=s.alloc(1)
                def prev_flag(s):
                    if prior_op is not None:return prior_op(s,m,h,d,prev)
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
                if post_op is not None:
                    return post_op(s,m,d,bad,b,c,tape,task,move)
                nf=s.alloc(1)
                task('history',recovery_op,m,d,bad,nf)
                r=min(2,m-1)
                if m<=3:task('routing',nr.cswap_words,nf,b[2:2+r],c[:r])
                task('routing',move,m,tape,nf)
                task('history',recovery_op,m,d,bad,nf)
                s.release(nf)
            def path():
                if m<3:return
                if up:task('history',pick,m,h,bad)
                task('history',push_op,m,tape,h,d,bad,up)
                if not up:task('history',pick,m,h,bad)
            def products():
                tail_op(s,m,b,c,f,bad,d,up!=reverse,tape,price)
            def digits():
                task('digits',digit_op,m,b,c,f,up,reverse,d,tape)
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

def study(fn,q):
    check7()
    proof=gate_run(*directed()[:2],solver=fn)
    directed_gates=gate_run(*nr.build_exceptional_suite()[:2],solver=fn)
    ref=gate_run(*nr.quad.fixture(q)[:2],solver=fn)
    for k in ('forward_T','return_T','forward_ops','return_ops','forward_ledger','return_ledger','peak_Q'):
        assert proof[k]==ref[k]==directed_gates[k]
    if q:return
    old=read(R18/'receipts'/'tight.json')['VERIFIED']
    rows=dict(all_histories=proof,directed=directed_gates,reference=ref)
    for name,r in rows.items():
        for k in ('input_sha','output_sha','rows','peak_Q'):
            assert r[k]==old[name][k],(name,k)
    delta=172376-ref['forward_T']-ref['return_T']
    assert ref['peak_Q']==889
    print('VERIFIED net local reduction',delta,flush=True)
    return dict(**rows,removed_vs_R18_T=delta)
if __name__=='__main__':finish20('crossing',study(sweep,'--fast' in sys.argv))
