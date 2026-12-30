# SPDX-License-Identifier: Apache-2.0
r"""Fixed DQI structured RS. Adjacent three-step scale sharing, no saved H.
Run only with python -I -B ..\guard.py check.py from the assigned folder.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import four as j
from pivot import g, add, xorprod, payprod, inv_into, bitpack
from pivot_scale import norm_on, norm_off, conjugate
from chart import axpy, hold, powrow, vdm, cross
from unit import mask, scale, schedule
from pair import cswap
from collections import Counter
import hashlib
import json
import time

np, ag = j.np, j.ag
HERE = Path(__file__).resolve().parent
C = 852
COHORTS = ('weighted', 'historical', 'directed')
HITS = {18:(102293,14,185), 28:(64708,10,145)}
N=103078

def rcpt(s,x,masked=True):
    """Output c/x incl. 0 at x=0. Only 24 bits including the output."""
    start=s.t_count()
    n=norm_on(s,x,12)
    r,drop=inv_into(s,n)
    if masked:
        w,_=mask6(s,r)
    else:
        w=s.alloc(6)
        add(s,r,w)
    drop()
    norm_off(s,x,n)
    v=conjugate(s,x,w)
    # w=c/N(x)=N(c/x). Its phases need neither x nor a recomputed r.
    norm_off(s,v,w)
    assert s.t_count()==start+(72 if masked else 66)
    return v

def mask6(s,r):
    w=s.alloc(6)
    for a,b in zip(r,w):
        s.ccx(C,a,b)
    def drop():
        ms=s.hmr(w)
        for a,b in zip(r,ms):
            s.pay_cz(b,C,a)
        s.settle(ms)
    return w,drop

def unrcpt(s,x,v,masked=True):
    """Measure v first. Its 12 slots are available to rebuild the norm."""
    start=s.t_count()
    basis=g.quad_basis(12)
    s.apply_linear(v,basis['to_ops'])
    ms=s.hmr(v)
    n=norm_on(s,x,12)
    r,drop=inv_into(s,n)
    if masked:
        w,end=mask6(s,r)
    else:
        w=r
    s.apply_linear(x,basis['to_ops'])
    lo,hi=x[:6],x[6:]
    add(s,hi,lo)
    payprod(s,lo,w,ms[:6])
    payprod(s,hi,w,ms[6:])
    add(s,hi,lo)
    s.apply_linear(x,basis['from_ops'])
    s.settle(ms)
    if masked:
        end()
    drop()
    norm_off(s,x,n)
    assert s.t_count()==start+(42 if masked else 36)

def on_bypass(s,x,y):
    s.x(C)
    cswap(s,C,x,y)
    s.x(C)

def erase_y(s,t,b,v):
    ms=s.hmr(v)
    ag.times_square(s,t,b,ms,True)
    s.settle(ms)

def pair_move(s,t,a,b,v):
    cswap(s,C,a,t)
    cswap(s,C,b,v)

def high(s,d,q,a,b,u,t,back,isolated=False):
    """Run the already-budgeted interpolation once. u,t are adjacent
    masked reciprocals. Use a for M while L lives. Never allocate a fourth
    scratch word. When u is absent use the initial two masks instead.
    """
    initial=u is None
    if initial:
        L,doneL=mask(s,C,a)
    else:
        L=s.alloc(12)
        xorprod(s,u,a,L)
        if t is not None:
            add(s,a,t)
            ms=s.hmr(a,release=False)
            payprod(s,d[0],L,ms)
            if not back:
                s.x(C)
                for bit,sign in zip(t,ms):
                    s.pay_cz(sign,C,bit)
                s.x(C)
            s.settle(ms)
    xorprod(s,L,d[1],b)
    if initial:
        M,doneM=mask(s,C,b)
    else:
        M=a if t is not None else s.alloc(12)
        xorprod(s,u,b,M)
    count=len(q)
    mat=vdm(count+1)
    for point in range(1,count+1):
        assert mat[point][0]==0
        axpy(s,M,L,point)
        y,close=hold(s,d[1:],powrow(point,count))
        ag.spread(s,L,y,q,mat[point][1:])
        close()
        axpy(s,M,L,point)
    if initial:
        doneM()
    else:
        ms=s.hmr(M,release=t is None)
        payprod(s,u,b,ms)
        s.settle(ms)
    ag.spread(s,L,d[1],[b]+q,mat[0])
    if initial:
        doneL()
    else:
        if t is not None:
            xorprod(s,d[0],L,a)
        ag.erase_product(s,u,a,L)
        if t is not None:
            add(s,a,t)
            on_bypass(s,a if back or isolated else u,t)

def cross_active(s,a,d,src,dst):
    # Effective strict coefficient is D+c(A+D). Same D as the unmasked
    # lower triangle on the bypass. The two triangular maps then cancel.
    size=len(src)+len(dst)-1
    for p,row in enumerate(vdm(size)):
        A,ca=hold(s,a[:size],row)
        D,cd=hold(s,d[:size],row)
        X,cx=hold(s,src,powrow(p,len(src))[::-1])
        def fan():
            for reg,v in zip(dst[1:],powrow(p,len(dst))[1:]):
                axpy(s,dst[0],reg,v)
        add(s,D,A)
        k,done=mask(s,C,A)
        add(s,D,k)
        fan()
        xorprod(s,k,X,dst[0])
        fan()
        add(s,D,k)
        done()
        add(s,D,A)
        cx()
        cd()
        ca()

def tri(s,coeff,tied,diag,ri,tail,times):
    if len(tail)==1:
        if diag is not None:
            scale(s,diag,ri,tail[0],not times)
        return
    _,k=schedule(len(tail))
    assert k
    first,second=tail[:k],tail[k:]
    def call(vec):
        tri(s,coeff,tied,diag,ri,vec,times)
    call(second if times else first)
    if tied is None:
        cross(s,coeff[:len(tail)-1],first,second)
    else:
        cross_active(s,coeff,tied,first,second)
    call(first if times else second)

def flip0(s,a,b):
    s.x(C)
    s.cx(C,a[0])
    s.cx(C,b[0])
    s.x(C)

def transform(s,row,tied,inv,park,tail,times):
    if inv is None:
        tri(s,row[1:],None,None,None,tail,times)
        return
    if park is None:
        diag,done=mask(s,C,row[0])
    else:
        on_bypass(s,row[0],park)
        diag=row[0]
    flip0(s,diag,inv)
    tri(s,row[1:],tied,diag,inv,tail,times)
    flip0(s,diag,inv)
    if park is None:
        done()
    else:
        on_bypass(s,row[0],park)

def step(s,d,q,e,held,initial,last,back):
    """Forward receives c/d[0] (unless initial), returns c/a (unless last).
    Reverse has the transposed lifetime. The first step at 28 has to
    materialize its own c/d[0], and the mirror must finally drop it.
    """
    a,b=e[:2]
    A=[a,b]+q
    tail=e[2:]
    ledger=Counter()
    def bill(name,fn,*args):
        old=s.t_count()
        val=fn(*args)
        ledger[name]+=s.t_count()-old
        return val
    def pivot_in(t):
        v=s.alloc(12)
        ag.times_square(s,t,b,v)
        pair_move(s,t,a,b,v)
        if initial:
            # At c=1 only, d[0]=1. Off it need not be constant.
            s.cx(C,d[0][0])
            cswap(s,C,d[0],v)
            s.release(v)
        else:
            erase_y(s,t,b,v)
    def pivot_out(t):
        v=s.alloc(12)
        if initial:
            cswap(s,C,d[0],v)
            s.cx(C,d[0][0])
        else:
            ag.times_square(s,t,b,v)
        pair_move(s,t,a,b,v)
        erase_y(s,t,b,v)
    def carry(t):
        v=s.alloc(12)
        if initial and not back:
            cswap(s,C,d[0],v)
            s.cx(C,d[0][0])
        else:
            ag.times_square(s,t,b,v)
        cross(s,A[1:len(tail)+2],[t,v],tail)
        if initial and back:
            s.cx(C,d[0][0])
            cswap(s,C,d[0],v)
            s.release(v)
        else:
            erase_y(s,t,b,v)
    def numerator(t,u):
        if initial:
            transform(s,A,d[1:],t,None,tail,not back)
        else:
            if back:
                on_bypass(s,a,u)
            flip0(s,a,t)
            tri(s,A[1:],d[1:],a,t,tail,not back)
            flip0(s,a,t)
            if back:
                on_bypass(s,u,t)
            else:
                on_bypass(s,a,u)
    if back:
        t=held
        u=None if initial else bill('make',rcpt,s,d[0])
        bill('den',transform,s,d,None,u,t,tail,True)
        if last:
            assert t is None
            t=bill('make',rcpt,s,a)
        bill('carry',carry,t)
        bill('num',numerator,t,u)
        bill('high',high,s,d,q,a,b,u,t,True)
        bill('pivot',pivot_out,t)
        bill('drop',unrcpt,s,a,t)
        return u,ledger
    u=held
    if not initial and u is None:
        u=bill('make',rcpt,s,d[0])
    t=bill('make',rcpt,s,a)
    bill('pivot',pivot_in,t)
    bill('high',high,s,d,q,a,b,u,t,False)
    bill('num',numerator,t,u)
    bill('carry',carry,t)
    if last:
        bill('drop',unrcpt,s,a,t)
        t=None
    bill('den',transform,s,d,None,u,t,tail,False)
    if not initial:
        bill('drop',unrcpt,s,d[0],u)
    return t,ledger

def layout(m):
    words=[list(range(k*12,k*12+12)) for k in range(71)]
    d,q,e=words[:m+1],words[m+1:2*m+1],words[2*m+1:2*m+9]
    stages=[]
    for i in range(4):
        stages.append((d,q,e))
        d,q,e=e[:2]+q,d,e[2:]
    return words,stages

def sections(a,b,T,m):
    """Choose one representative of the supplied right prefix. Only the
    verifier needs a lift. No prepared auxiliary registers enter the circuit.
    """
    n=a.shape[1]
    aa,bb=j.blank(m+4,n),j.blank(m+3,n)
    aa[:8]=a
    bb[:6]=b
    prev=bb
    rows=[aa]
    ratios=[]
    for _ in range(3):
        cur=rows[-1]
        f=ag.solve(cur,prev,2)
        ratios.append(f)
        rows.append(prev)
        prev=cur[2:]^ag.upper(prev,f)
    f3,f2,f1=ratios
    a,b,d1,d=rows
    u=j.prod(f3,f2)
    u[2]^=1
    w=j.blank(6,n)
    w[:3]=u
    H=ag.solve(w,a,6)
    return (d,prev,np.vstack((H,T))),dict(f1=f1,f2=f2,f3=f3,H=H,u=u,d0=d[:2],d1=d1[:4])

def one_batch(m,v,stages,hashes):
    count=len(v['active'])
    live=v['active']
    T=v['T']
    # Unconstrained filler uses only right input words. No references for
    # either the old data or the profile at entry.
    pool=np.vstack((v['a'],v['b'],T))
    z=pool[np.arange(71)%len(pool)].copy()
    z[2*m+7:2*m+9]=T
    packed=[]
    if live.any():
        state,res=sections(v['a'][:,live],v['b'][:,live],T[:,live],m)
        for k,r in res.items():
            j.eq(r,v[k][:,live])
        if m==18:
            assert (state[0][0]==1).all()
        prev_e=None
    for i,(D,Q,E) in enumerate(stages):
        physical=z.copy()
        if live.any():
            d,q,e=state
            regs=D+Q+E
            values=np.vstack(state)
            indexes=[r[0]//12 for r in regs]
            assert values.shape[0]==len(indexes)
            physical[np.ix_(indexes,live)]=values
            if i<3:
                dn,qn,en=ag.forward(*state,1)
                if i:
                    f=res['f'+str(i+1)]
                    j.eq(en,j.prod(f,e)[2:len(en)+2]^prev_e[2:len(en)+2])
                prev_e=e
                state=(dn,qn,en)
            else:
                j.eq(d[:8],v['a'][:,live])
                j.eq(q[:6],v['b'][:,live])
                j.eq(e,v['Y'][:,live])
        hashes['step'+str(i)].update(j.canonical_bytes(physical))
        planes=np.packbits((physical[:,None,:]>>np.arange(12,dtype=np.uint16)[None,:,None])&1,
                           axis=2,bitorder='little')
        packed.append([int.from_bytes(w,'little') for w in planes.reshape(852,-1)])
    Y=physical[2*m+7:2*m+9]
    j.eq(Y,v['Y'])
    j.eq(Y[:,~live],T[:,~live])
    hashes['right'].update(j.canonical_bytes(np.vstack((live,pool))))
    hashes['Y'].update(j.canonical_bytes(Y))
    hashes['T'].update(j.canonical_bytes(T))
    return packed,bitpack(live.astype(np.uint16))[0]

def inputs(m,stages):
    snaps=[[0]*852 for _ in range(4)]
    hashes={name:hashlib.sha256() for name in ('right','T','Y','step0','step1','step2','step3')}
    flag=0
    size=0
    for pos,v in j.batches4(m,cohort='all',size=4096):
        assert pos==size
        packet,bits=one_batch(m,v,stages,hashes)
        for full,part in zip(snaps,packet):
            for i,val in enumerate(part):
                full[i]|=val<<pos
        flag|=bits<<pos
        size+=len(v['active'])
    assert size==N
    totals={}
    for cohort,hits in zip(COHORTS,HITS[m]):
        sl=j.COHORTS[cohort]
        rows=sl.stop-sl.start
        c=((flag>>sl.start)&((1<<rows)-1)).bit_count()
        assert c==hits
        totals[cohort]=dict(rows=rows,active=c,bypass=rows-c)
    return snaps,flag,dict(rows=size,active=flag.bit_count(),bypass=size-flag.bit_count(),
                           cohorts=totals,sha256={k:h.hexdigest() for k,h in hashes.items()})

def lonely(s,d,q,e,last,back):
    """Single ordinary leaf between two long transfers, or final leaf.
    Include creation and removal of the external bridge words in this test.
    """
    a,b=e[:2]
    u=rcpt(s,d[0])
    def exchange(t):
        v=s.alloc(12)
        ag.times_square(s,t,b,v)
        pair_move(s,t,a,b,v)
        erase_y(s,t,b,v)
    if last:
        if back:
            high(s,d,q,a,b,u,None,False)
        v=rcpt(s,a,False)
        exchange(v)
        unrcpt(s,a,v,False)
        if not back:
            high(s,d,q,a,b,u,None,False)
    else:
        t=rcpt(s,a)
        if not back:
            exchange(t)
        high(s,d,q,a,b,u,t,False,True)
        if back:
            exchange(t)
        unrcpt(s,a,t)
    unrcpt(s,d[0],u)

def isolate_test(m,stages,snaps,flag,last):
    # Both auxiliary kernels are exercised on the second valid pivot of the
    # supplied packets. No fourth-pivot assumption, no additional cases.
    d,q,e=stages[1]
    s=g.ExactGateSim(snaps[1]+[flag],N,36,853)
    before=s.v.copy()
    lonely(s,d,q,e,last,False)
    s.check_clean()
    goal=snaps[2].copy()
    for reg in e[2:]:
        for bit in reg:
            goal[bit]=snaps[1][bit]
    assert s.v[:852]==goal and s.v[C]==flag
    fee=s.t_count()
    row=42*(m+2)
    assert fee==row+(294 if last else 360)+114,(m,last,fee)
    ops,mid=s.ops.copy(),s.next_mid
    probe=ag.phase_probe(s,853)
    after=s.ops.copy()
    lonely(s,d,q,e,last,True)
    rec=ag.measurement(s,before,probe,ops,mid,N,fee,fee,after)
    assert s.peak==889
    rec.update(active=flag.bit_count(),index=m+1,external_packet_T_each=114,
               kind='last' if last else 'interior',
               physical_sha=hashlib.sha256(b''.join(
                   int(z).to_bytes((N+7)//8,'little') for z in goal)).hexdigest())
    return rec

def simulate(m):
    _,stages=layout(m)
    snaps,flag,report=inputs(m,stages)
    print('INPUT',m,report['active'],'cpu',round(time.process_time(),2),flush=True)
    s=g.ExactGateSim(snaps[0]+[flag],N,36,853)
    before=s.v.copy()
    def compare(i):
        assert s.v[C]==flag
        for bit,(a,b) in enumerate(zip(s.v[:852],snaps[i])):
            assert a==b,(m,i,bit,(a^b).bit_count())
    def run(back):
        held=None
        records={}
        start=s.t_count()
        for index in (range(2,-1,-1) if back else range(3)):
            init=m==18 and index==0
            held,p=step(s,*stages[index],held,init,index==2,back)
            compare(index if back else index+1)
            records[str(m+index)]=dict(p)
        if held is not None:
            assert back and m==28
            u0=s.t_count()
            unrcpt(s,stages[0][0][0],held)
            records[str(m)]['drop']+=s.t_count()-u0
        s.check_clean()
        assert not s.hmr_targets
        total=s.t_count()-start
        assert total==sum(sum(r.values()) for r in records.values())
        return total,records
    charge,fwd=run(False)
    ops=s.ops.copy()
    mid=s.next_mid
    probe=ag.phase_probe(s,853)
    after=s.ops.copy()
    cost,rev=run(True)
    print('LEDGERS',m,charge,cost,fwd,rev,flush=True)
    assert cost==charge+12*(2 if m==18 else 3)
    assert s.peak==889
    stats=ag.measurement(s,before,probe,ops,mid,N,charge,cost,after)
    report.update(stats)
    report.update(ledger_forward=fwd,ledger_return=rev)
    del s
    report['leaf_probes']={('last' if last else 'interior'):isolate_test(m,stages,snaps,flag,last)
                           for last in (False,True)}
    print('GATES',m,charge,cost,stats['peak_Q'],stats['sign_lane_pairs'],
          fwd,'cpu',round(time.process_time(),2),flush=True)
    return report

def fixed_row(i):
    return 147+42*(i+1)+(66 if i==18 else 240)

def previous(i,k,b):
    # Reconstruct the stated access model for the forced tree, not a
    # lower bound on algorithms which never form H.
    n=2*(b-k)
    if k==i+1:
        r=ag.crossings(n)
        if i==18:
            return 45+42*n+108*r+42*(min(n,i+1)+1)
        return 2*(126+42*n+54*r)+42*(min(n,i+1)+2)
    raw=n+min(k,n+2*(k-i)-1)+n+min(i,n-1)-2*(i==18)
    access=max(0,852+24*(k-i)+12*(min(i+1,n)-(i==18))-889)
    return 42*raw+access

def simulated_price(i,k,b,start,end):
    n=2*(b-k)
    assert k==i+1 and n<=i
    r=ag.crossings(n)
    if i==18:
        assert start
        return previous(i,k,b)+24-12*r
    return previous(i,k,b)-243-12*r+114*start-12*end

def tree2():
    best={(i,i+1):(0,[]) for i in range(18,35)}
    for width in range(2,18):
        for i in range(18,36-width):
            b=i+width
            choices=[]
            for k in range(i+1,b):
                if k-i==2:
                    continue
                x,X=best[i,k]
                y,Y=best[k,b]
                choices.append((x+y+previous(i,k,b),X+[(i,k,b)]+Y))
            best[i,b]=min(choices)
    return best[18,35]

def bridge(tree,changes,table,T,screen):
    """Continue the one live reciprocal across long nodes. No credit for
    long-node arithmetic. Increase every separate access debit at q-12.
    """
    assert [(z['i'],z['k'],z['b']) for z in changes]==[(26,27,28)]
    sites={18,28}
    units={i for m in sites for i in range(m,m+3)}|{26}
    isolated=sorted(set(range(18,35))-units)
    assert isolated==[21,22,23,24,25,27,31,32,33,34]
    longs=[]
    for i,k,b in tree:
        if k-i<=3:
            continue
        width=2*(b-k)
        rank=852+24*(k-i)+12*(min(i+1,width)-(i==18))
        delta=max(0,rank-877)-max(0,rank-889)
        longs.append(dict(i=i,k=k,b=b,prior_each_T=previous(i,k,b),
                          access_charge_increase_each_T=delta))
    assert len(longs)==9
    for m in sites:
        probes=table[str(m)]['leaf_probes']
        for name,cost in [('interior',360),('last',294)]:
            p=probes[name]
            assert p['forward_T']==p['return_T']==cost+114+42*(m+2)
    # First two rows and the three-step replacements were priced in T.
    # An outgoing packet now survives the last division. The 28 block
    # already receives a packet. 26 was a fully closed one-step transfer.
    delta_rows={str(i):(294 if i==34 else 360)-387 for i in isolated}
    parts=dict(keep_after_denominators_20_26_30=3*12,
               use_incoming_packets_at_26_28=-2*114,
               isolated_nonunit_child_rows=sum(delta_rows.values()),
               long_access_with_one_held_word=sum(x['access_charge_increase_each_T'] for x in longs))
    both=T+2*sum(parts.values())
    # Independent accounting by summing the final expanded traversal
    # exactly once per leaf, per transfer, and per terminal normalization.
    rows=[]
    for i in range(18,35):
        if i in units:
            b=22 if i<21 else (28 if i==26 else 32)
            f=fixed_row(i)+simulated_price(i,i+1,b,i==18,False)
            r=f+12*(i!=18)
        else:
            f=r=42*(i+1)+(294 if i==34 else 360)
        rows.append(dict(i=i,forward_T=f,return_T=r))
    common=3042+sum(l['prior_each_T']+l['access_charge_increase_each_T'] for l in longs)
    direct={k:common+sum(r[k] for r in rows) for k in ('forward_T','return_T')}
    assert sum(direct.values())==85962+both
    assert both==4860
    return dict(scope='One shared ordinary-path control through all 17 leaves. '
                      'The protected reciprocal reduces every long-node allocation to 877 Q. '
                      'Those nine nodes are charged only under the prior access model.',
                isolated_row_delta_each_T=delta_rows,delta_each_T=parts,
                leaves=rows,longs=longs,terminal_each_T=3042,
                projected_totals=direct,projection=screen(both),net_saving=None,build=False)

def price(table):
    old0,tree=tree2()
    sites=[(i,k,b) for i,k,b in tree if k-i==3]
    rebuilt=2*(28725+old0)
    print('MODEL',rebuilt,sites,tree,flush=True)
    room=float(j.room4())
    def screen(T):
        return dict(both_interventions_and_any_disjoint_delta_T=T,
                    full_model_T=85962+T,full_model_B=float(j.project4(T)),
                    room_to_300_T=room-T)
    old={}
    paid={}
    for m in (18,28):
        core=sum(fixed_row(i) for i in range(m,m+3))
        base=core+sum(previous(i,i+1,m+3) for i in range(m,m+2))
        old[str(m)]=base
        compare=sum(fixed_row(i)+simulated_price(i,i+1,m+4,i==m,i==m+2)
                    for i in range(m,m+3))
        assert compare==table[str(m)]['forward_T'],(m,compare)
        assert compare+12*(2 if m==18 else 3)==table[str(m)]['return_T']
        paid[str(m)]={way:table[str(m)][way]-base for way in ('forward_T','return_T')}
    T=sum(sum(x.values()) for x in paid.values())
    assert old=={'18':5166,'28':7017}
    changes=[]
    if rebuilt==88022 and sites==[(18,21,22),(28,31,32)]:
        units={(i,b) for i,k,b in tree if k==i+1 and 2*(b-k)<=i
               and not any(m<=i<m+3 for m in (18,28))}
        for i,b in sorted(units):
            begin=(i-1,b) not in units
            last=(i+1,b) not in units
            n=2*(b-i-1)
            assert n in (2,4,6)
            delta=simulated_price(i,i+1,b,begin,last)-previous(i,i+1,b)
            changes.append(dict(i=i,k=i+1,b=b,n=n,first=begin,last=last,delta_forward_T=delta,delta_return_T=delta+12))
    extended=T+sum(x['delta_forward_T']+x['delta_return_T'] for x in changes)
    sharing=bridge(tree,changes,table,extended,screen)
    return dict(scope='889 Q, forced unroll 2. Only regular steps. No full build or score.',
                old_subtree_each_T=old,measured_increment_each_T=paid,
                grant_combined_strict_T=room,sites_only=screen(T),
                reconstructed_base_T=rebuilt,reconstructed_tree=tree,disjoint_unit_changes=changes,
                with_disjoint_units=screen(extended),carried_across_tree=sharing,
                complete_Q=None,charged_T=None,HMR=None,new_score=None,
                net_saving=None,build=False)

def write(name,obj):
    (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')

def main():
    assert (HERE/'REPORT.md').is_file()
    table={str(m):simulate(m) for m in (18,28)}
    v=dict(scope='Three consecutive regular advances with eight input residual words. '
                 'External common control. Fixed right prefixes, one zero extension of unobserved high terms.',
           sites=table,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           independent_probes_sign_lane_pairs=sum(t['sign_lane_pairs'] for r in table.values()
                                                  for t in r['leaf_probes'].values()),errors=0)
    p=price(table)
    print('PROJECTED',p['sites_only'],p['with_disjoint_units'],p['carried_across_tree']['projection'],flush=True)
    write('receipt.json',dict(VERIFIED=v,PROJECTED=p))
    handoff=dict(track='astra_pivot',input='Left physical d,q,H||T and supplied control for the entire three-step branch.',
                 output='d3,d2,Y and all other words unchanged. Identity off. Reverse included.',
                 compatible_with=['reciprocal gauge on ordinary jumps','forced unroll 2 after replacing both complete three-step subtrees'],
                 forward_T=sum(s['forward_T'] for s in table.values()),
                 return_T=sum(s['return_T'] for s in table.values()),
                 peak_Q=max(s['peak_Q'] for s in table.values()),
                 HMR=dict(sign_lane_pairs=sum(s['sign_lane_pairs'] for s in table.values()),
                          forward=sum(s['HMR_forward'] for s in table.values()),
                          reverse=sum(s['HMR_return'] for s in table.values())),
                 scope=v['scope'],verified={m:{k:r[k] for k in ('rows','active','bypass','forward_T','return_T','peak_Q','sha256')}
                                            for m,r in table.items()},
                 projected=p,missing=['coherent branch selection and cleanup','gaps and other cuts',
                                      'other unit kernels on real contexts','nine long nodes with 24 scratch bits and one packet protected',
                                      'global phase and live scale through the endpoint'],
                 net_saving=None,build=False)
    write('handoff.json',handoff)
    print('FILES',[(name,hashlib.sha256((HERE/name).read_bytes()).hexdigest()) for name in ('receipt.json','handoff.json')],
          'cpu',round(time.process_time(),2),flush=True)

if __name__=='__main__':
    main()
