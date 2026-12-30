# SPDX-License-Identifier: Apache-2.0
"""Lower the clock, the mask predicates and the central fold jointly.
Adapted from R15 stack + queue_fold, R18 tight. No additional surviving bit.
"""
from thresholds import *

def eq_temp(s,w,k):
    assert len(w)==4
    bitconst(s,w,15^k)
    a,a_end=both_set(s,w[0],w[1])
    b,b_end=both_set(s,w[2],w[3])
    z,z_end=both_set(s,a,b)
    bitconst(s,w,15^k)
    def end():
        z_end();bitconst(s,w,15^k)
        b_end();a_end();bitconst(s,w,15^k)
    return z,end

def lift_fast(s,stop,m,b,c):
    z,end=eq_temp(s,stop,m-2)
    nr.cadd(s,z,b[-1],c[0]);end()

def recovery(s,m,d,b):
    assert 2<=m<=16
    (a,),end=forest(s,d,[m-1])
    if m==2:return a,end
    z,close=both_set(s,a,b,True)
    def finish():close();end()
    return z,finish

def toggle_fast(s,m,d,b,f):
    if m!=17:
        a,end=recovery(s,m,d,b)
        s.cx(a,f);end()

def prev_temp(s,m,h,d):
    assert 2<=m<16
    other,end=eq_temp(s,h,m-1)
    prev,close=recovery(s,m+1,d,other)
    def finish():close();end()
    return prev,finish

def prior_fast(s,m,h,d,prev):
    z,end=prev_temp(s,m,h,d)
    s.cx(z,prev);end()

def post_fast(s,m,d,bad,b,c,tape,task,move):
    if m>3 and nr.r_cap(m)<2:return
    # Keep one computed predicate until the data moves finish.
    def begin(s):
        nonlocal nf,end
        nf,end=recovery(s,m,d,bad)
    nf=end=None
    task('history',begin)
    if m<=3:
        r=min(2,m-1)
        task('routing',nr.cswap_words,nf,b[2:2+r],c[:r])
    task('routing',move,m,tape,nf)
    task('history',lambda s:end())

def move_fast(s,m,tape,nf,*,d):
    # The interval endpoints are shared by adjacent pairs.
    idx=range(2,nr.r_cap(m)+1,2)
    u,end=forest(s,d,[m-j for j in idx])
    for i,j in enumerate(idx):
        if i+1<len(u):s.cx(u[i+1],u[i])
        act,close=both_set(s,nf,u[i])
        nr.cswap(s,act,tape[m][1],tape[m+j][1]);close()
        if i+1<len(u):s.cx(u[i+1],u[i])
    end()

def switch_fast(s,m,h,d,b,left,right):
    assert len(left)==len(right)
    if not left:return
    if m>=16:return nr.cswap_words(s,b,left,right)
    z,end=prev_temp(s,m,h,d)
    s.cx(z,b);nr.cswap_words(s,b,left,right);s.cx(z,b)
    end()

def push_fast(s,m,tape,h,d,bad,pop):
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
        prev=x[4:8]
        (small,),done=forest(s,prev,[m-1])
        take,close=both_set(s,bad,small)
        bitconst(s,d,(m-3)^2,take)
        for i,j in zip(prev,d):s.ccx(take,i,j)
        a,end=both_set(s,take,prev[1],inv_b=True)
        s.cx(a,d[2]);s.x(prev[2]);s.ccx(a,prev[2],d[3]);s.x(prev[2])
        end();close()
        done()
    if pop:exchange()

def digit_fast(s,m,b,c,f,up,rev,d,tape):
    def park():
        if m<=9:
            a,done=eq_temp(s,d,0)
            nr.cswap(s,a,c[1],tape[m+1][1])
            done()
    park()
    late.cross(s,c[:2],b[:2],f[:2],up,rev,m,s.by_place[m])
    park()

def middle_fast(s, G, tape, h, d, rev, *, park=None, convolve=None):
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
                push_fast(s,m,tape,h,d,bad,True)
            nf=s.alloc(1)
            toggle_fast(s,m,d,bad,nf)
            if not up:move(s,m,tape,nf)
            def post():
                switch_fast(s,m,h,d,bad,V_next[:len(R_next)],R_next)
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
            toggle_fast(s,m,d,bad,nf);s.release(nf)
            if not up:second(False)
            elif m>2:
                push_fast(s,m,tape,h,d,bad,False)
                pick(s,m,h,bad)
            s.release(bad)
    s.release(other)


def through_fast(s,m,tag,q_wire,V,dst,nf,d,trans,*,tape,adjoint=stack_conv):
    high=tag=='high';n=len(V);L=n-1
    rn=max(0,16-m) if high else nr.r_cap(m-1)
    first=max(int(high),L-rn) if nf is not None else n
    if trans:return adjoint(s,m,tag,q_wire,V,dst,nf,d,trans)
    if n-first<2:return stack_conv(s,m,tag,q_wire,V,dst,nf,d,False)
    u,end=forest(s,d,[m-(n-i) for i in range(first,n-1)])
    def exchange():
        for i in range(first,n):
            gap=n-i
            if gap==1:ctrl,close=nf,None
            else:ctrl,close=both_set(s,nf,u[i-first])
            nr.cswap(s,ctrl,V[i],tape[m+gap][1])
            if close:close()
    exchange()
    stack_conv(s,m,tag,q_wire,V,dst,None,d,False)
    exchange()
    end()

def controls(s,w,reverse,*,conv=through_fast,tail=partial(crossing,decoder=thresholds)):
    return sweep(s,w,reverse,tail_op=tail,middle_op=middle_fast,park_op=move_fast,
                 conv_op=conv,push_op=push_fast,recovery_op=toggle_fast,digit_op=digit_fast,
                 prior_op=prior_fast,lift_op=lift_fast,post_op=post_fast)

if __name__=='__main__':finish20('controls',study(controls,'--fast' in sys.argv))
