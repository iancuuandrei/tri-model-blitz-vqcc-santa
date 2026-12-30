# SPDX-License-Identifier: Apache-2.0
"""Store the exceptional path inside its zero digits. No sampled state
or external branch bit is consulted by the reversible schedule.
"""
from grid import *

def bitconst(s,w,k,ctrl=None):
    assert 0<=k<(1<<len(w))
    for j,b in enumerate(w):
        if k>>j&1:
            if ctrl is None:s.x(b)
            else:s.cx(ctrl,b)

def flag_eq(s,w,k,out):
    if len(w)==1:
        s.cx(w[0],out)
        if not k:s.x(out)
        return
    bitconst(s,w,k);nr.zero(s,w,out);bitconst(s,w,k)

def less(s,w,limit,out):
    # Disjoint dyadic prefix intervals partition [0,limit).
    assert 0<=limit<=(1<<len(w))
    if limit==1<<len(w):s.x(out);return
    for i in range(len(w)):
        if limit>>i&1:flag_eq(s,w[i:],(limit>>i)^1,out)

def stop_code(s,A,B,word):
    # XOR binary max(s-2,0) into four qubits. Free 9 flags at the cut.
    t={}
    def test(i):
        nr.zero(s,A[i-1]+B[i-1],t[i],t.get(i-1))
    def create(lo,hi,add):
        for i in range(lo,hi+1):
            t[i]=s.alloc(1);test(i)
            if add and i>=3:bitconst(s,word,(i-2)^(i-3),t[i])
    def erase(lo,hi):
        for i in range(hi,lo-1,-1):
            test(i);s.release(t.pop(i))
    create(1,10,True)
    erase(1,9)
    create(11,17,True)
    erase(11,17)
    create(1,9,False)
    erase(1,10)

def action(s,m,b,c,stop,bad,flag,up):
    if m<3:
        nr.detect_and_stop(s,m,b,c,flag,None,[],up)
        return
    # Correct C=0 before testing Q | C. Lead B[-1] is then nonzero.
    if up:nr.zero(s,c[0]+c[1],bad)
    z=s.alloc(1)
    flag_eq(s,stop,m-2,z)
    nr.cadd(s,z,b[-1],c[0])
    flag_eq(s,stop,m-2,z);s.release(z)
    if not up:nr.zero(s,c[0]+c[1],bad)

def push(s,m,tape,h,d,bad,pop):
    # h = last bad clock minus two, zero when empty.
    # d = projected clock of the next return to balance minus one.
    # Initial code 15 works for m<=16; r_17 is statically zero.
    assert 3<=m<=17
    x=tape[m][0]
    def exchange():
        for i,j in zip(h+d,x[:8],strict=True):nr.cswap1(s,bad,i,j)
    if not pop:exchange()
    bitconst(s,h,m-2,bad)
    bitconst(s,d,m-3,bad)
    if 4<=m<=16:
        # If d_old < m-1 and bad: set d_new=d_old-2 instead of m-3.
        # Old d is parked in the digit. Under bad, d_old>=2.
        prev=x[4:8];small=s.alloc(1)
        less(s,prev,m-1,small)
        take,close=nr.and_bit(s,bad,small)
        bitconst(s,d,(m-3)^2,take)
        for i,j in zip(prev,d):s.ccx(take,i,j)
        a,end=nr.and_bit(s,take,prev[1],inv_b=True)
        s.cx(a,d[2]);s.x(prev[2]);s.ccx(a,prev[2],d[3]);s.x(prev[2])
        end();close()
        less(s,prev,m-1,small);s.release(small)
    if pop:exchange()

def pick(s,m,h,b):
    if m>2:flag_eq(s,h,m-2,b)

def toggle_f(s,m,d,b,f):
    # f=[r_m>0] and not bad. r_m=max(0,m-1-d) for m<=16.
    if m==17:return
    if m==2:
        less(s,d,1,f);return
    a=s.alloc(1)
    less(s,d,m-1,a);s.x(b);s.ccx(a,b,f);s.x(b)
    less(s,d,m-1,a);s.release(a)

def switch(s,m,h,d,b,left,right):
    # XOR b_m with f_(m+1). The latter is determined by the current
    # stack, which already carries b_(m+1) but does not yet carry b_m.
    assert len(left)==len(right)
    if not left:return
    if m>=16:
        nr.cswap_words(s,b,left,right);return
    last=s.alloc(1)
    pick(s,m+1,h,last)
    toggle_f(s,m+1,d,last,b)
    nr.cswap_words(s,b,left,right)
    toggle_f(s,m+1,d,last,b)
    pick(s,m+1,h,last);s.release(last)

def unary(s,m,d):
    u=[]
    for i in range(nr.r_cap(m)):
        u.append(s.alloc(1));less(s,d,m-1-i,u[-1])
    def finish():
        for i in range(len(u)-1,-1,-1):
            less(s,d,m-1-i,u[i]);s.release(u[i])
    return u,finish

def move_blank(s,m,tape,nf):
    if m<17:nr.cswap(s,nf,tape[m+1][1],tape[m][1])

def digit_call(s,m,b,c,f,up,rev,d,tape):
    def park():
        if m<=9:
            a=s.alloc(1)
            flag_eq(s,d,0,a)
            nr.cswap(s,a,c[1],tape[m+1][1])
            flag_eq(s,d,0,a);s.release(a)
    park()
    late.cross(s,c[:2],b[:2],f[:2],up,rev,m,s.by_place[m])
    park()

def tail1(s,m,b,c,f,bad,u,trans):
    # A single live mask. Never extend the live register by two words.
    def block(lo,hi,top):
        off,width,plan=nr.qtail_slice_plan(2*m-3 if top else m-1,lo,hi)
        rhs=f[2+off:2+off+width]
        den=b[2+off:2+off+width]
        assert len(rhs)==width
        if not top:assert len(den)==width
        close=None
        if top:
            j=lo-m
            if j:ctrl,close=nr.and_bit(s,bad,u[j-1])
            else:ctrl=bad
            z,finish=nr.mask(s,ctrl,b[m-j]);src=[z]
        else:
            src=list(c[lo:hi]);finish=None
            if hi>m-len(u):
                k=m-hi
                if m==2:ctrl=u[k]
                else:ctrl,close=nr.and_bit(s,u[k],bad,inv_b=True)
                s.x(ctrl);src[-1],finish=nr.mask(s,ctrl,c[hi-1]);s.x(ctrl)
        for uv,vv,tv in plan:
            p,done=nr.hold(s,src,vv)
            if not top:
                a,end=nr.hold(s,b[:2],uv)
                nr.ag.spread(s,p,a,den,tv);end()
            if trans:
                a,end=nr.hold(s,rhs,tv);nr.ag.spread(s,p,a,f[:2],uv)
            else:
                a,end=nr.hold(s,f[:2],uv);nr.ag.spread(s,p,a,rhs,tv)
            end();done()
        if finish:
            if not top:s.x(ctrl)
            finish()
            if not top:s.x(ctrl)
        if close:close()
    cut=min(m,m-len(u)+1)
    block(1,cut,False)
    for i in range(cut,m):block(i,i+1,False)
    if m>=3:
        for i in range(m,m+1+nr.r_bad_cap(m)):block(i,i+1,True)

def stack_conv(s,m,tag,q_wire,V_prev,dst,nf,d,trans,*,slots=1):
    high=tag=='high';n=len(V_prev);L=n-1
    assert len(dst)==n+1-2*int(high)
    rn=max(0,16-m) if high else nr.r_cap(m-1)
    first=max(int(high),L-rn) if nf is not None else n
    for lo,hi,off,width,plan in chunks(n,high,first,slots):
        active=list(V_prev[lo:hi]);done=[]
        for i in range(max(first,lo),hi):
            if i==L:ctrl,close=nf,None
            else:
                test=s.alloc(1)
                k=L-1-i
                less(s,d,m-2-k,test)
                ctrl,finish=nr.and_bit(s,nf,test)
                def close():
                    finish();less(s,d,m-2-k,test);s.release(test)
            if not trans:
                s.x(ctrl);reg,clear=nr.mask(s,ctrl,V_prev[i]);s.x(ctrl)
            else:
                reg=s.alloc(12);clear=None
            active[i-lo]=reg;done.append((i,ctrl,close,reg,clear))
        result=dst[off:off+width]
        for x,y,z in plan:
            a,ca=nr.hold(s,q_wire,x)
            if trans:
                b,cb=nr.hold(s,result,z)
                nr.ag.spread(s,a,b,active,y)
            else:
                b,cb=nr.hold(s,active,y)
                nr.ag.spread(s,a,b,result,z)
            cb();ca()
        for i,ctrl,close,reg,clear in reversed(done):
            s.x(ctrl)
            if trans:
                nr.cadd(s,ctrl,reg,V_prev[i])
                pay_coordinate(s,q_wire,dst,i,high,s.hmr(reg))
            else:clear()
            s.x(ctrl)
            if close is not None:close()

def stack_middle(s, G, tape, h, d, rev, *, park=None, convolve=None):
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

    move=move_blank if park is None else partial(park,d=d)
    cv=stack_conv if convolve is None else partial(convolve,tape=tape)
    other=s.alloc(4)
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
            bad=s.alloc(1)
            def second(pop):
                if m==2:return
                if pop:pick(s,m,other,bad)
                if pop:bitconst(s,other,m-2,bad)
                for x,y in zip(other,tape[m][0][:4]):
                    nr.cswap1(s,bad,x,y)
                if not pop:bitconst(s,other,m-2,bad)
                if not pop:pick(s,m,other,bad)
            if up:second(True)
            elif m>2:
                pick(s,m,h,bad)
                push(s,m,tape,h,d,bad,True)
            nf=s.alloc(1)
            toggle_f(s,m,d,bad,nf)
            if not up:move(s,m,tape,nf)
            def post():
                switch(s,m,h,d,bad,V_next[:len(R_next)],R_next)
            def tap():
                x,y=V_prev[:2]
                if rev:s.swap(x,y)
                nr.add(s,y,x)
                if not rev:s.swap(x,y)
            if up:post()
            if m<=9:
                if not up:nr.rotate_right2(s,V_next)
                cv(s,m,'full',tape[m],V_prev,V_next,nf,d,up!=rev)
                if up:nr.rotate_right2(s,V_next,True)
            else:
                if up:tap()
                cv(s,m,'high',tape[m],V_prev,V_next,nf if m<17 else None,d,up!=rev)
                if not up:tap()
            if not up:post()
            if up:move(s,m,tape,nf)
            toggle_f(s,m,d,bad,nf);s.release(nf)
            if not up:second(False)
            elif m>2:
                push(s,m,tape,h,d,bad,False)
                pick(s,m,h,bad)
            s.release(bad)
    s.release(other)

def stack(s,w,reverse,*,tail=tail1,fold=stack_middle,endpoint=nr.quad.top,park=None,wide=False,code=stop_code):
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
            def detect_now():
                task('detect',action,m,b,c,stop,bad,flag,up)
            def pre():
                if m<3:return
                task('routing',nr.cswap_words,bad,b[:2],c[:2])
                task('routing',switch,m,h,d,bad,b[2:m],c[2:m])
            def post():
                if m==17:return
                nf=s.alloc(1)
                task('history',toggle_f,m,d,bad,nf)
                r=min(2,m-1)
                task('routing',nr.cswap_words,nf,b[2:2+r],c[:r])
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
            if not up:detect_now()
            if m==1:
                t=s.t_count()
                v=nr.make(s,c[0],False)
                nr.scale(s,c[0],v,f[0],not reverse)
                nr.clear(s,c[0],v,False)
                price['scalar']+=s.t_count()-t
            elif not up:
                pre();digits();products();post();path()
            else:
                path();post();products();digits();pre()
            if up:detect_now()
            if bad is not None:s.release(bad)
            if m==2 and up:s.release(flag);flag=None
            assert s.live==864+int(flag is not None)
    bitconst(s,d,15);s.release(d);s.release(h)
    for x in (B,A[:-1]):nr.quad.linear(s,'grid',x,True,True)
    nr.quad.linear(s,'grid',W[:-1],True,reverse)
    task('endpoint',endpoint,A,B,W,True,reverse)
    task('precode',code,A,B,stop)
    s.release(stop)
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

def main():
    check7()
    q='--fast' in sys.argv
    res=study(stack,q,37)
    if q:return
    a=res['reference_gates'];b=read(ROOT15/'receipts'/'grid.json')['VERIFIED']['reference_gates']
    for k in ('rows','input_sha','output_sha'):assert a[k]==b[k]
    assert a['peak_Q']<=889
    finish15('stack',res)
if __name__=='__main__':main()
