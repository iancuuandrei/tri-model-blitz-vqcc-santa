# SPDX-License-Identifier: Apache-2.0
"""Two online Reed-Solomon residual carries. No calls to earlier writers or mains."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import four as j
from fusion import pivot
from unit import mask, couple, triangle
from chart import cross, pack, equal, hold, vdm, axpy, powrow
from pivot import xorprod, payprod, add, g, bitpack
from collections import Counter
import hashlib
import json
import time

ag, np, mul = j.ag, j.np, j.mul
C = 852
ROOT = Path(__file__).resolve().parent
EXPECTED = {18:[102293,14,185],28:[64708,10,145]}
SPLITS = [('weighted',0,102400),('historical',102400,102414),('directed',102414,103078)]
N = 103078

def pair(a,b):
    return j.prod(a[:2],b[:2])[:2]

def shift(f,t,last):
    r = pair(f,t)
    r[0] ^= mul(f[1],last)
    return r

def shift3(f,t,h):
    # The two middle coefficients of (L+Mz)(h+t0*z+t1*z^2).
    common = mul(f[0]^f[1],t[0])
    return np.stack((common ^ mul(f[1],h^t[0]),common ^ mul(f[0],t[1]^t[0])))

def unshift4(f,t,h):
    # No extra product to form i*M is assumed here.
    inv = j.I[f[0]]
    r = mul(inv,t[0]^mul(f[1],h))
    return np.stack((r,mul(inv,t[1]^mul(f[1],r))))

def unshift(f,t,last):
    r = t.copy()
    r[0] ^= mul(f[1],last)
    return ag.solve(r,f,2)

def completion(v,alternate):
    # The fixture specifies d1[:4],d0[:2], but not the complete left port.
    # Choose the four free coordinates b[6:8] and d1[6:8]. For any choices
    # satisfying the row recurrence, the same right port is obtained.
    a,b,H = v['a'],v['b'],v['H']
    beta = H[:2] if not alternate else v['a'][3:5]
    delta = H[2:4] if not alternate else v['b'][2:4]
    ext = np.vstack((b,beta))
    d1 = np.vstack(((a ^ j.prod(v['f3'],ext)[:8])[2:],delta))
    d0 = (ext ^ j.prod(v['f2'],d1)[:8])[2:]
    j.eq(d1[:4],v['d1'])
    j.eq(d0[:2],v['d0'])
    return d1,d0

def check_words(d1,d0,E,ref):
    # Only d1,d0,E are port inputs. No earlier f or future output is read.
    F = j.prod(d1,E)
    assert (F[0]==1).all() and not F[1].any()
    P = F[2:4].copy()
    old = pair(d1,E[4:6])
    tweak = pair(old,P)
    F[6:8] ^= tweak
    s1 = ag.solve(F[2:8],d0,6)
    X,Z,Vstar = s1[:2],s1[2:4],s1[4:]
    raw1 = ag.solve(j.prod(d1,E)[2:8],d0,6)
    V = raw1[4:]
    j.eq(s1[:4],raw1[:4])
    j.eq(Vstar,V^pair(pair(d1,X),E[4:6]))
    j.eq(P,pair(d0,X))
    b = np.vstack((j.I[X[0]],mul(j.sq(j.I[X[0]]),X[1])))
    f2 = j.ratio(b,d1)
    high = j.prod(d1,f2)[2:8] ^ d0
    b = np.vstack((b,high))
    p = pair(b,Z)
    cross2 = j.prod(b,X)[2:4]
    Q = p ^ cross2
    R = pair(b,Vstar) ^ mul(d1[:2],mul(f2[1],Z[1]))
    tweak2 = pair(p,Q)
    B = ag.solve(Q,d1,2)
    Wstar = ag.solve(R ^ tweak2,d1,2)
    raw2 = ag.solve(j.prod(b,raw1)[2:6],d1,4)
    W = raw2[2:]
    j.eq(B,raw2[:2])
    j.eq(W,shift(f2,V,Z[1]) ^ E[4:6])
    j.eq(Wstar,W ^ pair(pair(b,B),Z))
    a = np.vstack((j.I[B[0]],mul(B[1],j.sq(j.I[B[0]]))))
    f3 = j.ratio(a,b)
    a = np.vstack((a,j.prod(b,f3)[2:8] ^ d1[:6]))
    gamma = mul(B[1],j.I[B[0]]) ^ mul(b[1],j.I[b[0]])
    delta = mul(np.stack((gamma,j.sq(gamma))),B[1])
    out = ag.solve(ag.solve(Wstar ^ delta,B,2),b,2)
    j.eq(out,shift(f3,Wstar,B[1]))
    # The unimplemented tariff grants simultaneous (D1 U,P) and (Z,Q).
    packed = Vstar ^ pair(Z,Q)
    j.eq(shift3(f2,packed,Z[1]),Wstar)
    j.eq(shift3(f3,Wstar,B[1]),out)
    j.eq(unshift4(f3,out,B[1]),Wstar)
    j.eq(unshift4(f2,Wstar,Z[1]),packed)
    j.eq(out,shift(f3,W,B[1]) ^ Z)
    j.eq(out,ag.solve(j.prod(a,raw2)[2:4],b,2))
    j.eq(j.prod(d0,out)[:2],j.prod(a,E)[6:8])
    for key,val in (('a',a),('b',b[:6]),('f2',f2),('f3',f3),('Y',out)):
        j.eq(val,ref[key])
    # Inverse of the modified transfer from (B, out) and rows, without
    # reading the forward intermediate s1 or its corrections.
    wr = pair(B,pair(b,out)) ^ delta
    xr = np.stack((j.I[b[0]],mul(b[1],j.sq(j.I[b[0]]))))
    pr = pair(d1,B) ^ j.prod(b,xr)[2:4]
    zr = ag.solve(pr,b,2)
    rr = pair(d1,wr) ^ pair(pr,pair(d1,B))
    vr = ag.solve(rr ^ mul(d1[:2],mul(f2[1],zr[1])),b,2)
    prod1 = j.prod(d0,np.vstack((xr,zr,vr)))[:6]
    init = np.zeros_like(E)
    init[0] = 1
    init[2:6] = prod1[:4]
    low = ag.solve(init,d1,6)
    init[6:8] = prod1[4:6] ^ pair(pair(d1,low[4:6]),prod1[:2])
    j.eq(ag.solve(init,d1,8),E)
    j.eq(unshift(f3,out,B[1]),Wstar)
    j.eq(unshift(f2,Wstar^pair(pair(b,B),Z),Z[1]),Vstar)
    # Exact failures of the shortcuts "already paid P when U' lives" and
    # "use Z after the second tilt". No claim about other coordinates.
    p_late = pair(d1,E[4:6]) ^ j.prod(d1,E[:4])[4:6]
    bad1 = (pair(p_late,P) != tweak).any(axis=0)
    bad2 = (pair(Q,Q) != tweak2).any(axis=0)
    return dict(XZV=s1,BWY=np.vstack((B,Wstar,out)),bb=b,
                first=tweak,second=tweak2,late1=bad1,late2=bad2)

def ports(m):
    # d1 (m+2), d0 (m+1), the three residual pairs, other occupied words.
    n = m+2
    init = np.empty((71,N),np.uint16)
    mid = np.empty((6,N),np.uint16)
    obs = np.empty((6,N),np.uint16)
    end = np.empty((71,N),np.uint16)
    flags = np.empty(N,np.uint16)
    stats = {name:Counter() for name,_,_ in SPLITS}
    digests = {name:hashlib.sha256() for name in ('fixture','left','after_first','after_second','Y','return','corrections')}
    sent = 0
    for pos,v in j.batches4(m,cohort='all',size=4096):
        assert pos==sent
        k = len(v['active'])
        sl = slice(pos,pos+k)
        sent += k
        yes = v['active']
        flags[sl] = yes
        ref = {key:x[:,yes] for key,x in v.items() if key!='active'}
        E = np.vstack((ref['H'],ref['T']))
        d1,d0 = completion(ref,False)
        if m==18: assert (d0[0]==1).all()
        w = check_words(d1,d0,E,ref)
        other = check_words(*completion(ref,True),E,ref)
        for key in ('XZV','BWY','first','second'):
            j.eq(w[key],other[key])
        # Fill unconstrained higher coefficients and disabled wires only
        # from occupied fixture columns. They are never clean ancillas.
        data = np.vstack((v['a'],v['b'],v['T'],v['H'],v['d1'],v['d0']))
        start = data[np.arange(71)%len(data)].astype(np.uint16)
        start[:8,yes] = d1
        start[n:n+6,yes] = d0
        r = 2*n-1
        start[r:r+6] = np.vstack((v['H'][2:6],v['T']))
        assert not start[r+4:r+6,~yes].shape[1] or np.array_equal(start[r+4:r+6,~yes],v['T'][:,~yes])
        init[:,sl] = start
        after1 = start[r:r+6].copy()
        after1[:,yes] = w['XZV']
        mid[:,sl] = after1
        after2 = start[r:r+6].copy()
        after2[:2,yes] = w['bb'][:2]
        after2[2:,yes] = w['BWY'][:4]
        obs[:,sl] = after2
        stop = start.copy()
        stop[n:r,yes] ^= j.prod(start[:n,yes],ref['f2'])[2:n+1].astype(np.uint16)
        j.eq(stop[n:n+6,yes],w['bb'][2:8])
        stop[r:r+2,yes] = w['bb'][:2]
        stop[r+2:r+4,yes] = w['BWY'][:2]
        stop[r+4:r+6,yes] = w['BWY'][4:]
        j.eq(stop[r+4:r+6],v['Y'])
        end[:,sl] = stop
        digests['fixture'].update(j.fixture(m)[sl].tobytes())
        for key,z in [('left',start),('after_first',after1),('after_second',after2),
                      ('Y',stop[r+4:r+6]),('return',start),('corrections',np.vstack((w['first'],w['second'])))]:
            digests[key].update(j.canonical_bytes(z))
        ids = np.flatnonzero(yes)+pos
        for name,lo,hi in SPLITS:
            rows = max(0,min(pos+k,hi)-max(pos,lo))
            if not rows: continue
            sel = (ids>=lo)&(ids<hi)
            count = int(sel.sum())
            stats[name].update(rows=rows,active=count,inactive=rows-count,
                late_first_wrong=int(w['late1'][sel].sum()),late_second_wrong=int(w['late2'][sel].sum()),
                nonzero_first=int(w['first'][:,sel].any(axis=0).sum()),
                nonzero_second=int(w['second'][:,sel].any(axis=0).sum()))
    assert sent==N
    assert [stats[name]['active'] for name,_,_ in SPLITS]==EXPECTED[m]
    return (init,mid,obs,end,flags),dict(cohorts={key:dict(z) for key,z in stats.items()},
        sha256={k:d.hexdigest() for k,d in digests.items()},completions_per_active=2)

# ---------------- Controlled gates on the real port ----------------

def diag_block(sim,k,x,fn):
    d,done = mask(sim,C,k)
    def toggle():
        sim.x(C)
        sim.cx(C,d[0])
        sim.cx(C,x[0])
        sim.x(C)
    toggle()
    fn(d)
    toggle()
    done()

def first_inject(sim,a,h,u,t,x):
    # a=d1; x=c/a0; h=s (raw); u=D1 U. Only x is live in scratch.
    # Predict a single P coefficient, mask it and pay it before proceeding.
    for i in (0,1):
        p = sim.alloc(12)
        def term(pay,dest):
            op = payprod if pay else xorprod
            op(sim,a[0],h[i],dest)
            op(sim,a[i+2],x,dest)
            if i==0:
                sq = ag.square_ops()
                for w in (a[1],x): sim.apply_linear(w,sq)
                op(sim,a[1],x,dest)
                for w in (a[1],x): sim.apply_linear(w,sq[::-1])
            else:
                op(sim,a[1],h[0],dest)
                y = sim.alloc(12)
                ag.times_square(sim,x,a[1],y)
                op(sim,a[2],y,dest)
                ms = sim.hmr(y)
                ag.times_square(sim,x,a[1],ms,True)
                sim.settle(ms)
        term(False,p)
        cp,finish = mask(sim,C,p)
        xorprod(sim,cp,u[0],t[i])
        if i==0: xorprod(sim,cp,u[1],t[1])
        finish()
        ms = sim.hmr(p)
        term(True,ms)
        sim.settle(ms)

def first_num(sim,a,v,back):
    h,u,t = v[:2],v[2:4],v[4:]
    x = ag.reciprocal(sim,a[0],C)
    def upper():
        def body(d):
            def tri(dst):
                ag.triangular_nonunit(sim,C,a[1:2],d,x,dst,not back)
            tri(u if back else t)
            couple(sim,C,a[1:6],h+u,t)
            tri(t if back else u)
        diag_block(sim,a[0],x,body)
    def lower():
        def body(d):
            def tri():
                ag.triangular_nonunit(sim,C,a[1:2],d,x,h,not back)
            if back: tri()
            couple(sim,C,a[1:4],h,u)
            if not back: tri()
        diag_block(sim,a[0],x,body)
    def original_carry():
        y = sim.alloc(12)
        ag.times_square(sim,x,a[1],y)
        cross(sim,a[1:8],[x,y],v)
        ms = sim.hmr(y)
        ag.times_square(sim,x,a[1],ms,True)
        sim.settle(ms)
    if back:
        original_carry()
        lower()
    else:
        upper()
    count = sim.t_count()
    first_inject(sim,a,h,u,t,x)
    assert sim.t_count()-count==528
    if back:
        upper()
    else:
        lower()
        original_carry()
    ag.reciprocal(sim,a[0],C,x)

def high_and_shift(sim,d,q,a,b,z,t):
    # Locally replace ag.high_gate on pivot two. M is already masked.
    # Release L after the nonzero evaluations; remake it for the last.
    r = len(q)
    x = ag.reciprocal(sim,d[0],C)
    L = sim.alloc(12)
    xorprod(sim,x,a,L)
    xorprod(sim,L,d[1],b)
    M = sim.alloc(12)
    xorprod(sim,x,b,M)

    mat = vdm(r+1)
    for k in range(1,r+1):
        axpy(sim,M,L,k)
        rhs,restore = hold(sim,d[1:],powrow(k,r))
        ag.spread(sim,L,rhs,q,mat[k][1:])
        restore()
        axpy(sim,M,L,k)
    ag.erase_product(sim,x,a,L)
    tmp = sim.alloc(12)
    xorprod(sim,M,z[1],tmp)
    xorprod(sim,tmp,d[0],t[0])
    xorprod(sim,tmp,d[1],t[1])
    ag.erase_product(sim,M,z[1],tmp)
    L = sim.alloc(12)
    xorprod(sim,x,a,L)
    ag.erase_product(sim,x,b,M)
    ag.spread(sim,L,d[1],[b]+q,mat[0])
    ag.erase_product(sim,x,a,L)
    ag.reciprocal(sim,d[0],C,x)

def second_inject(sim,b,w,t,x,y):
    # p=(e,f) -> (e+c0,f+c1). Add p*new_p before losing p.
    # c0 and c1 are masked even on completely arbitrary disabled words.
    e,f = w
    c0 = sim.alloc(12)
    xorprod(sim,b[2],x,c0)
    xorprod(sim,b[1],y,c0)
    def left():
        add(sim,c0,e)
        xorprod(sim,e,f,t[1])
        add(sim,c0,e)
        xorprod(sim,e,c0,t[0])
        sq = ag.square_ops()
        sim.apply_linear(e,sq)
        for z,r in zip(e,t[0]): sim.ccx(C,z,r)
        sim.apply_linear(e,sq[::-1])
    def middle():
        xorprod(sim,b[3],x,f)
        xorprod(sim,b[2],y,f)
    def right():
        xorprod(sim,e,f,t[1])
        add(sim,c0,e)
    return c0,left,middle,right

def second_num(sim,b,w,t,back):
    x = ag.reciprocal(sim,b[0],C)
    def prod():
        diag_block(sim,b[0],x,lambda d:ag.triangular_nonunit(sim,C,b[1:2],d,x,w,not back))
    if not back: prod()
    y = sim.alloc(12)
    ag.times_square(sim,x,b[1],y)
    before = sim.t_count()
    c0,left,middle,right = second_inject(sim,b,w,t,x,y)
    if back:
        add(sim,c0,w[0])
        xorprod(sim,w[0],w[1],t[1])
        middle()
        left()
    else:
        left()
        middle()
        right()
    ms = sim.hmr(c0)
    payprod(sim,b[2],x,ms)
    payprod(sim,b[1],y,ms)
    sim.settle(ms)
    assert sim.t_count()-before==306
    ms = sim.hmr(y)
    ag.times_square(sim,x,b[1],ms,True)
    sim.settle(ms)
    if back: prod()
    ag.reciprocal(sim,b[0],C,x)

def two_denominators(sim,d,w,t,back):
    x = ag.reciprocal(sim,d[0],C)
    def body(a):
        for v in (w,t):
            ag.triangular_nonunit(sim,C,d[1:2],a,x,v,back)
    diag_block(sim,d[0],x,body)
    ag.reciprocal(sim,d[0],C,x)

def finish_pair(sim,B,b,t,back):
    # Shift by (gamma*y, gamma^2*y), then divide by B and D2.
    # The independent pieces of gamma add because squaring is linear.
    def correct(d,divide):
        x = ag.reciprocal(sim,d[0],C)
        def use():
            diag_block(sim,d[0],x,lambda a:ag.triangular_nonunit(sim,C,d[1:2],a,x,t,back))
        if divide and back: use()
        f = sim.alloc(12)
        xorprod(sim,x,d[1],f)
        xorprod(sim,f,B[1],t[0])
        ag.times_square(sim,f,B[1],t[1])
        ag.erase_product(sim,x,d[1],f)
        if divide and not back: use()
        ag.reciprocal(sim,d[0],C,x)
    if back: ag.triangular_gate(sim,C,b,t,True,False)
    if back:
        correct(B,True)
        correct(b,False)
    else:
        correct(b,False)
        correct(B,True)
    if not back: ag.triangular_gate(sim,C,b,t,False,False)

def physical(m,arrays):
    z,mid,obs,end,flag = arrays
    n = m+2
    sim = g.ExactGateSim(pack(z)+[bitpack(flag)[0]],N,36,853)
    start = sim.v.copy()
    regs = [list(range(12*i,12*(i+1))) for i in range(71)]
    d,q = regs[:n],regs[n:2*n-1]
    v = regs[2*n-1:2*n+5]
    h,w,t = v[:2],v[2:4],v[4:]
    b = h+q
    def cycle(back):
        ledger = Counter()
        def step(name,fn,*args):
            before = sim.t_count()
            fn(sim,*args)
            ledger[name] += sim.t_count()-before
            sim.check_clean()
        def first_den():
            if m==18: step('divide1',triangle,C,q[1:6],v,not back)
            else: step('divide1',ag.triangular_gate,C,q,v,back,False)
        def initial():
            if back: first_den()
            step('numerator1_with_prediction',first_num,d,v,back)
            if not back: first_den()
        def body():
            ops = [('prepare2',ag.triangular_gate,(C,h,t,back,False)),
                   ('pivot2',pivot,(C,*h)),
                   ('high2_with_shift',high_and_shift,(d,q,*h,w,t)),
                   ('numerator2_with_injection',second_num,(b,w,t,back)),
                   ('divide2_twice',two_denominators,(d,w,t,back))]
            for key,fn,args in (reversed(ops) if back else ops):
                step(key,fn,*args)
        if not back:
            initial()
            equal(sim,v,mid)
            body()
            equal(sim,v,obs)
        step('before_pivot3',finish_pair,w,b,t,back)
        if back:
            equal(sim,v,obs)
            body()
            equal(sim,v,mid)
            initial()
        return dict(ledger)
    f = cycle(False)
    equal(sim,regs,end)
    assert sim.v[C]==start[C]
    cost = sim.t_count()
    assert cost==sum(f.values())
    assert f['numerator1_with_prediction']==126+42*6+54*11+42*8+540
    assert f['high2_with_shift']==240+42*(m+2)+4*42
    assert f['numerator2_with_injection']==432+180
    assert f['divide2_twice']==264+138
    assert f['before_pivot3']==894
    ops,meas = sim.ops.copy(),sim.next_mid
    phase = ag.phase_probe(sim,853)
    phaseops = sim.ops.copy()
    bwd = cycle(True)
    assert bwd==f
    result = ag.measurement(sim,start,phase,ops,meas,N,cost,cost,phaseops)
    assert result['peak_Q']==889
    result.update(ledger_each=f,control_preserved=True,
                  end_sha256=hashlib.sha256(j.canonical_bytes(end)).hexdigest())
    return result

def put(name,obj):
    data = json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    (ROOT/name).write_text(data,encoding='utf-8')

def main():
    before = time.process_time()
    assert (ROOT/'REPORT.md').is_file()
    table = {}
    local = {}
    for m in (18,28):
        array,words = ports(m)
        print('WORDS',m,words['cohorts'],'cpu',round(time.process_time()-before,3),flush=True)
        measured = physical(m,array)
        del array
        print('GATES',m,measured['ledger_each'],measured['forward_T'],'cpu',round(time.process_time()-before,3),flush=True)
        table[str(m)] = dict(**words,gates=measured)
        base_first = 963 if m==18 else 1380
        base = base_first + 696 + 147 + 240 + 42*(m+2)
        local[str(m)] = dict(old_first=base_first,old_second=696,
              unchanged_pivot_and_high=147+240+42*(m+2),
              replaced_baseline_each=base,circuit_each=measured['forward_T'],
              incremental_each=measured['forward_T']-base)
    extra = 2*sum(v['incremental_each'] for v in local.values())
    cost = sum(w['gates']['forward_T'] for w in table.values())
    hmr = sum(w['gates']['sign_lane_pairs'] for w in table.values())
    assert extra>j.room4()
    missing = ['coherent production and cleanup of the supplied flag',
               'other branches, gaps and alignment',
               'remaining long transfers and omitted stages in the global model',
               'original high coefficients unavailable beyond the fixture, two consistent completions checked']
    verified = dict(track='astra_carry',rows_per_site=N,
        scope='Unit triples only. Two completions of the truncated fixture on words. First completion on all 71 wires and control at both sites.',
        sites=table,local_sum_each_T=cost,total_sign_lane_pairs=hmr,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    ideal = {'18':[16,3,3,3,3],'28':[18,3,3,3,3]}
    grant = sum(map(sum,ideal.values()))
    rev = {'18':[16,3,4,3,4],'28':[18,3,4,3,4]}
    undo = sum(map(sum,rev.values()))
    assert (grant,undo)==(58,62)
    rankcost = 42*(grant+undo)
    assert rankcost>j.room4()
    measured_enlarge = (1779-963)+(2280-1380)
    assert measured_enlarge==1716
    projected = dict(ledger_T=local,base_without_transfers_T=85962,incremental_both_T=extra,
        room_both_T=j.room4(),gap_T=extra-j.room4(),model_replacement_T=85962+extra,
        model_B=j.project4(extra),idealized_separate_forward=ideal,idealized_separate_reverse=rev,
        ideal_order=['first enlargement','old U injection','f2 middle product','old Z injection','f3 middle product'],
        rank_products_forward=grant,rank_products_reverse=undo,rank_both_T=rankcost,
        rank_gap_T=rankcost-j.room4(),rank_model_B=j.project4(rankcost),
        symmetric_counterfactual_T=84*grant,symmetric_counterfactual_room_T=j.room4()-84*grant,
        original_first_extension_each_T=measured_enlarge,
        with_original_first_and_only_six_three_product_blocks_both_T=2*(measured_enlarge+18*42),
        plain_cascade_incremental_both_T=2*((1779+1380+696-1659)+(2280+1380+696-2076)),
        ideal_scope='Unimplemented rank tariffs. Simultaneous values, masks, erasure and field inverses granted. No claim of a bound on general circuits.',
        complete_Q=None,charged_T=None,HMR=None,new_score=None,missing=missing,net_saving=None,build=False)
    put('receipt.json',dict(VERIFIED=verified,PROJECTED=projected))
    handoff = dict(track='astra_carry',
        input='After high1: d1, d0, H[2:6], T, occupied suffix, c. At m18 d0[0]=1 when enabled.',
        output='Before pivot3: d2, d1, B, Y, unchanged suffix and c. Reverse restores the physical input. Disabled lanes identity.',
        compatible_with=['reciprocal gauge d,q,e', 'same left subtree only as one replacement including pivot2 and high2'],
        forward_T=cost,return_T=cost,peak_Q=889,
        HMR=dict(sign_lane_pairs=hmr,forward=sum(x['gates']['HMR_forward'] for x in table.values()),
                 reverse=sum(x['gates']['HMR_return'] for x in table.values())),
        scope='Sum of two measured local windows, run sequentially. Not an isolated right-boundary transfer.',
        verified=dict(rows_per_site=N,sites={m:dict(active=sum(r['active'] for r in x['cohorts'].values()),
             local_each_T=x['gates']['forward_T'],Y_sha256=x['sha256']['Y']) for m,x in table.items()}),
        projected=projected,missing=missing,net_saving=None,build=False)
    put('handoff.json',handoff)
    print('PROJECTED',extra,j.project4(extra),'cpu',round(time.process_time()-before,3),
          'peak_WSET',j.psutil.Process().memory_info().peak_wset,flush=True)

if __name__=='__main__':
    main()



