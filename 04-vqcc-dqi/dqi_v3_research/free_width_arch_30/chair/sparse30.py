# SPDX-License-Identifier: Apache-2.0
"""R30. Integrate the natural 1/3-block column into the gate-by-gate R29 phase.
Adapted from R29 max_sparse/check.py. Explicitly schedule each correction when
its controls are live, and emit the interpolated products via R03 spread.
No word-level nonlinear updates in this physical circuit."""
import sys
from pathlib import Path
TRIAL=Path(__file__).resolve().parents[1]
R29=TRIAL.parent/'free_width_arch_29'
sys.path.insert(0,str(R29/'chair'))
from last import *
from start4 import tensor
from first_column import split,adjustment,both
from functools import cache
def source():
    path=R29/'max_sparse'/'check.py'
    assert digest(path)=='7fd1c1579e2f2de2dc0459e83d5be37a74f9981b228f8e0f7d09ca2d0d5d9715'
    sp=importlib.util.spec_from_file_location('dqi30_sparse',path)
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
S=source()
red,bits,pm,family,padding,flat=S.red,S.bits,S.pm,S.family,S.padding,S.flat
def save30(tag,verified,scope):
    if '--fast' in sys.argv:return
    q=TRIAL/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=verified,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,scope=scope))
    if '--replay' in sys.argv:assert load(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)
def and_pay(s,m,u,v):
    assert len(m)==1
    s.pay_cz(m[0],u,v);s.settle(m)
def xor_pay(s,m,*w):
    assert len(m)==1
    for x in w:s.pay_z(m[0],x)
    s.settle(m)
def residue(s,w,c,back=False):
    for j in (range(2,len(w)) if back else range(len(w)-1,1,-1)):
        add(s,w[j],w[j-1]);axpy(s,w[j],w[j-2],c)

def conjunction(s,a,t,observe=None):
    # Bounded-scratch split (R24/neon_compat). Each internal AND erases
    # immediately with an HMR controlled-Z correction on the same pair.
    n=len(a)
    if n==1:s.cx(a[0],t);return
    if n==2:
        if observe is not None:observe(a[0])
        s.ccx(a[0],a[1],t);return
    f=len(s.spare)
    if n-2>f:
        assert f>=1,(n,f)
        k=partition(n,f)[1]
        q=s.alloc(1);conjunction(s,a[:k],q)
        conjunction(s,[q]+a[k:],t,observe)
        conjunction(s,a[:k],q);s.release([q]);return
    st=[];p=a[0]
    for x in a[1:-1]:
        v=s.alloc(1);s.ccx(p,x,v);st.append((p,x,v));p=v
    if observe is not None:observe(p)
    s.ccx(p,a[-1],t)
    for u,v,w in reversed(st):
        and_pay(s,s.hmr(w),u,v)
@cache
def partition(n,f):
    if n<=f+2:return n-1,None
    if f<1 or n>1+2**f:return 10**9,None
    # Split into a prefix, a suffix and a second evaluation of the prefix.
    # Limit large instances to a few near-even public cuts.
    cuts=range(2,n) if n<50 else sorted({(n+1)//2,(n+2)//2,max(2,f+1),max(2,n//4),max(2,n//8)})
    return min((2*partition(k,f-1)[0]+partition(n-k+1,f-1)[0],k) for k in cuts)

def zero(s,a,t,c=()):
    for q in a:s.x(q)
    conjunction(s,list(c)+a,t)
    for q in a:s.x(q)

# R11/max_pair24 reciprocal. N12 -> N6 -> N3 -> 1/N3 -> 1/N6 -> 1/N12.
# The HMR debts are paid from fresh live data on the reverse chain.

def greater(s,h,t,q):
    # q ^= h > t. Terms for first differing bit are mutually exclusive.
    for i in range(len(h)):
        if t>>i&1:continue
        zeros=[h[j] for j in range(i+1,len(h)) if not t>>j&1]
        for j in zeros:s.x(j)
        conjunction(s,h[i:],q)
        for j in zeros:s.x(j)

# R13 first_column.py: interpolation in the ordinary X basis. Rebuild the
# quotient from r points after removing the remainder. Linear gates implemented
# below have no scratch. In particular evaluation uses the constant term as
# pivot. Fanout to a column uses one nonzero entry as reversible target.

def add_idle(s,x,c):
    for w,a in zip(x,padding(len(x)-1,True),strict=True):
        for j in bits(a):s.cx(c,w[j])

def signature(s,f,g,B):
    # For B<35 we need the COMMON divisors: a single partial row can have
    # incidental quadratic factors. Unimodularity away from q makes the
    # common divisor exact even in the middle of a triple.
    e=[]
    for j in range(B.bit_length()):
        if not j:ctrl=f[0]+g[0]
        else:
            c=pm(family()[j-1][0],family()[j-1][0])
            for row in (f,g):residue(s,row,c)
            ctrl=flat(f[:2]+g[:2])
        t=s.alloc(1);zero(s,ctrl,t);e.append(t)
        if j:
            for row in (f,g):residue(s,row,c,True)
    return e

# Reversible zipper and six-clock windows. Raw grammar is N or 0 N any,
# followed by a zero suffix. With P[-2]=P[-1]=0:
# P_i = [raw_i=0] & !(P_(i-2) & !P_(i-1)).
# P_i is one on each triple start AND on the whole padding suffix.
# Idle(i) = P_i P_(i+1) for i<34 and P_34 for the last position.
CUTS=tuple(range(0,35,6))

def raw_test(s,w,p,i,erase=False):
    # z_(i-1) = P_(i-1) xor [raw_i=0] xor P_i. Expose that test
    # as the penultimate AND, before toggling P_i. Pay with three Z_IF.
    if not i or (i==1 and not erase):zero(s,w[i],p[i]);return
    c=s.alloc(1);b=p[i-1]
    if i>=2:
        a=p[i-2];s.x(b);s.ccx(a,b,c);s.x(b)
    s.x(c)
    def observe(q):
        xor_pay(s,s.deferred.pop(('later_z',35-i)),b,p[i],q)
    for q in w[i]:s.x(q)
    conjunction(s,w[i]+[c],p[i],observe if erase and i<=33 else None)
    for q in w[i]:s.x(q)
    s.x(c)
    if i>=2:
        s.x(b);and_pay(s,s.hmr(c),a,b);s.x(b)
    else:s.release([c])


def fan_and(s,controls,dests):
    if not dests:return
    q=dests[0]
    for a in dests[1:]:s.cx(q,a)
    conjunction(s,controls,q)
    for a in dests[1:]:s.cx(q,a)

def count_inc(s,k,p,i,only=None):
    r=34-i
    ctrl=[p[i],p[i+1]] if i<34 else [p[34]]
    dest=[k[b][j] for b in CUTS if b<=r<=b+6 and (only is None or only==b)
          for j in bits((r-b)^(r-b+1))]
    fan_and(s,ctrl,dest)

def hand(s,old,new,d):
    # If old=7, the current zipped word is vacant when packing (and
    # contains exactly the three hidden bits when unpacking).
    c=s.alloc(1);conjunction(s,old,c)
    cswap(s,c,new,d[:3]);conjunction(s,old,c);s.release([c])

def zip_forward(s,w):
    s.stage='parse'
    p={};k={}
    for i in range(35):
        p[i]=s.alloc(1)
        raw_test(s,w,p,i)
        if i:
            r=35-i
            for b in CUTS:
                if b<=r<=b+6 and b not in k:k[b]=s.alloc(3)
            count_inc(s,k,p,i-1)
            if i-1<=32:cswap(s,p[i-1],w[i-1],w[i])
            if r in CUTS:
                c=s.alloc(1);s.ccx(p[i-1],p[i],c)
                cswap(s,c,k[r],w[i-1][:3]);s.release(k.pop(r))
                and_pay(s,s.hmr(c),p[i-1],p[i])
        if i>=2:s.deferred['p',i-2]=s.hmr([p.pop(i-2)])
    count_inc(s,k,p,34)
    for i,c in p.items():s.deferred['p',i]=s.hmr([c])
    assert len(k)==1
    return k[0]


def new_window(s,old,d,b):
    s.stage='window'
    new=s.alloc(3);hand(s,old,new,flat(d))
    s.deferred['old',b]=s.hmr(old)
    return new


def recover(s,f,g,b,cur,d):
    # b clocks performed. W=min(h,b) from the current common factors.
    # Previous window equals max(0,W-b+6) plus [h>b] in the low bit.
    # At b=35 use the last (five-clock) interval and no successor.
    s.stage='signatures'
    e=signature(s,f,g,b)
    lo=b-6 if b<35 else 30
    prev=s.alloc(3)
    # ANF on 0..b. A mask >b can never be contained in a valid input.
    coeff=[max(0,v-lo) for v in range(b+1)]
    for j in range(len(e)):
        for v in range(b+1):
            if v>>j&1:coeff[v]^=coeff[v^(1<<j)]
    for v in range(b+1):
        assert red(coeff[t] for t in range(v+1) if t&v==t)==max(0,v-lo)
        if coeff[v]:fan_and(s,[e[j] for j in bits(v)],[prev[t] for t in bits(coeff[v])])
    s.deferred['sig',b]=s.hmr(e)
    if cur is not None:
        greater(s,cur,0,prev[0])
        df.pt.pay(s,s.deferred.pop(('old',b)),prev)
        hand(s,prev,cur,flat(d));s.release(cur)
    else:df.pt.pay(s,s.deferred.pop('last'),prev)
    return prev


def zip_back(s,w,k0):
    s.stage='unzip'
    k={0:k0}
    for b in CUTS[1:]:
        k[b]=s.alloc(3);hand(s,k[b-6],k[b],w[34-b])
    # Pay each measured min(h,b) sign by its linear expansion in the
    # idle flags. Every summand is a Z_IF or CZ_IF on two live marks.
    cuts=CUTS[1:]+(35,)
    def bill(i):
        def bill_one(mid):
            if i<34:s.pay_cz(mid,p[i],p[i+1])
            else:s.pay_z(mid,p[i])
        r=34-i
        for direction in (False,True):
            for side in (0,1):
                m=s.deferred.pop(('idle',r,direction,side));bill_one(m[0]);s.settle(m)
        for b in cuts:
            if r<b:
                for j in bits(r^(r+1)):bill_one(s.deferred['sig',b][j])
    def idle(i,t):
        r=34-i;greater(s,k[6*(r//6)],r%6,t)
    p={}
    # A bounded checkpoint leaves two frontier marks live. The first
    # block is restored again only after erasing all later marks.
    border=11
    for i in range(35):
        p[i]=s.alloc(1)
        if i<=32:
            u=s.alloc(1);idle(i+1,u);s.x(u)
            ctrl=[u]
            if i:s.x(p[i-1]);ctrl.append(p[i-1])
            zero(s,w[i+1],p[i],ctrl)
            if i:s.x(p[i-1])
            s.x(u);idle(i+1,u);s.release([u])
        idle(i,p[i])
        xor_pay(s,s.deferred.pop(('p',i)),p[i])
        if i:bill(i-1)
        if i==34:bill(34)
        for b in list(k):
            if i==min(35-b,34):
                for j in range(max(0,28-b),35-b):count_inc(s,k,p,j,b)
                s.release(k.pop(b))
        if i==border:
            for j in reversed(range(border+1)):cswap(s,p[j],w[j],w[j+1])
            for j in reversed(range(border-1)):
                raw_test(s,w,p,j);s.release([p.pop(j)])
    assert not k
    for b in cuts:s.settle(s.deferred.pop(('sig',b)))
    for j in reversed(range(border+1,33)):cswap(s,p[j],w[j],w[j+1])
    for j in reversed(range(border+1,35)):
        raw_test(s,w,p,j,True);s.release([p.pop(j)])
    for j in range(border-1):
        p[j]=s.alloc(1);raw_test(s,w,p,j)
    for j in reversed(range(border+1)):
        raw_test(s,w,p,j,True);s.release([p.pop(j)])
    assert not p


# R29 arithmetic. For z=[q|F] and M=z*d, at an ordinary base point x
# multiply F(x) by d(x)+(1+1/q(x)) M(x). Thus only d needs a masked copy.
# On separations or idle clocks d=0; the pivot need not be a unit.

def quotient(s,f,g,d,z):
    n=len(g);assert len(f)==n+1
    if z is not None:
        m=s.alloc(24)
        for t,u in zip(m,flat(d)):s.ccx(z,u,t)
    rows=S.table(n)[2]
    for i,row in enumerate(rows):
        l,recover_l=hold(s,f,powrow(i,n+1))
        cols=d;coeff=[1,i]
        if z is not None:
            v=int(S.INV[pm(i,i)^i^2048])^1
            cols=d+[m[:12],m[12:]];coeff+=[v,pm(i,v)]
        h,recover_h=hold(s,cols,coeff)
        ag.spread(s,l,h,g,row)
        recover_h();recover_l()
    if z is not None:
        signs=s.hmr(m)
        for mid,u in zip(signs,flat(d),strict=True):s.pay_cz(mid,z,u)
        s.settle(signs)
def clock(s,f,g,d,debt):
    undo=debt is not None
    r=len(g);assert 1<=r<=34
    z=None
    if r>=2:
        split(s,f);z=s.alloc(1);zero(s,flat(f[:2]),z);split(s,f,True)
        if undo:xor_pay(s,s.deferred.pop(('z',r)),z)
    if undo:split(s,d+g)
    else:quotient(s,f,g,d,z)
    def adjust():
        for (u,v),w in zip(adjustment(r),g):
            if u:axpy(s,d[0],w,u)
            if v:axpy(s,d[1],w,v)
    if undo:adjust()
    split(s,f)
    if z is not None:split(s,f[2:])
    def shear():
        if z is not None:
            for a,b in zip(flat(f[:2]),flat(f[2:4])):s.ccx(z,b,a)
    shear()
    if undo:
        marks=df.mul_digit(s,f[:2],d,True)
        df.pt.narrow(s,f[:2],[(d,(marks[:12],marks[12:]),False,True)],False)
        df.pt.pay(s,debt,flat(d))
    else:debt=df.mul_digit(s,f[:2],d,False)
    shear()
    if z is not None:split(s,f[2:],True)
    split(s,f,True)
    if undo:quotient(s,f,g,d,z)
    else:adjust();split(s,d+g,True)
    if z is not None:s.deferred['later_z' if undo else 'z',r]=s.hmr(z)
    return debt
def run_column(s,reg,win,old=None):
    if old is None:
        a=s.alloc(12);s.x(a[0])
        F,G=[a],[];book=[]
        for r in range(35):
            d=reg[68-2*r:70-2*r]
            book.append([F,G,d,None])
            F,G=d+G,F
    else:a,book,F,G=old
    for r in (range(35) if old is None else range(34,-1,-1)):
        f,g,d,debt=book[r];A=d+g
        if not old and r and r%6==0:win=new_window(s,win,d,r)
        assert s.live==855
        s.stage='stops'
        idle=s.alloc(1);greater(s,win,r%6,idle)
        add_idle(s,A if old else f,idle)
        # The idle facts are paid from the zipper marks after undo.
        s.deferred['idle',r,bool(old),0]=s.hmr([idle])
        if r:
            new=clock(s,f,g,d,debt)
            if old is None:book[r][3]=new
        s.stage='stops'
        idle=s.alloc(1);greater(s,win,r%6,idle)
        add_idle(s,f if old else A,idle)
        s.deferred['idle',r,bool(old),1]=s.hmr([idle])
        if old and r and r%6==0:win=recover(s,f,g,r,win,d)
        assert s.live==855
    if old is None:
        s.deferred['last']=s.hmr(win)
        return a,book,F,G
    s.x(a[0]);s.release(a)
    return win


def column(s,reg):
    s.deferred={}
    w=[flat(reg[j:j+2]) for j in range(0,70,2)]
    win=zip_forward(s,w);assert s.live==843
    history=run_column(s,reg,win)
    F,G=history[-2:]
    assert s.live==852 and not any(s.v[i] for i in s.spare)
    sqrt_words(s,F+G)
    return F+G,(w,history)
def uncolumn(s,reg,ticket):
    w,history=ticket;F,G=history[-2:]
    sqrt_words(s,F+G,True)
    win=recover(s,F,G,35,None,None)
    win=run_column(s,reg,win,history)
    assert s.live==843
    zip_back(s,w,win)
    assert not s.deferred and s.live==840
    del s.deferred,s.stage
def isolated(t,want,cap=880):
    n=len(t);s=g.ExactGateSim(pack(t.T),n,cap-840,840)
    before=s.v.copy();reg=[list(range(i,i+12)) for i in range(0,840,12)]
    out,ticket=column(s,reg);compare(s,out,want)
    pending=len(s.hmr_targets);mid=s.next_mid;ops=s.ops.copy();a=s.t_count()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    uncolumn(s,reg,ticket)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(input_sha=sha(t),output_sha=sha(want),pending=pending,total_T=s.t_count())
    print('VERIFIED gates',n,s.peak,a,s.t_count()-a,pending,s.hmr_checked_lanes,flush=True)
    return rec
def smoke():
    q='--fast' in sys.argv
    if q:
        raw,idx,desc=S.targeted_cases()
        t,_,_,_=S.extract(S.sqtab[raw[:,::-1].T])
        v=S.directed();t=np.concatenate([t,v[:,:,::31]],axis=2)
        _,y,pos,_=S.oracle(t)
        x=t.reshape(70,-1).T.astype(np.uint16);w=S.oracle_pad(y,pos).T.astype(np.uint16)
    else:x,w,report=S.fixture()
    r=isolated(x,w)
    assert r['forward_T']==33337 and r['return_T']==46261 and r['pending']==972
    save30('sparse30',r,'Gate-by-gate port from the natural tape, incl. all HMR and auxiliary lifetimes, probe only.')
if __name__=='__main__':smoke()
