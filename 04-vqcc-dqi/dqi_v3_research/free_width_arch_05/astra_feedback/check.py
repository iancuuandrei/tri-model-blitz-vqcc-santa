# SPDX-License-Identifier: Apache-2.0
r"""Fixed DQI [4095,4025,71], first four-word transfer, two physical cuts.
Run only as python -I -B ..\guard.py check.py from astra_feedback.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import five as j
import hashlib
import json
from pivot import add, bitpack, xorprod, zero
from chart import pack, equal
from unit import mask, scale
import nine
import mask3

pa = nine.pa
np, ag = j.np, j.ag
C, N = 852, 103078
HERE = Path(__file__).resolve().parent
WORDS, STEPS = nine.wire_layout()
D, Q, E = STEPS[18]
A, B, TAIL = STEPS[25]
T = E[14:18]
assert T == TAIL[:4]
assert [w[0]//12 for w in A[1:4]] == [50,45,46]
assert [w[0]//12 for w in T] == [51,52,53,54]
assert C == ag.CONTROL and len(WORDS) == 71
assert Path(pa.__file__).resolve() == j.OLD4/'astra_pivot'/'check.py'

def sha_words(a):
    return hashlib.sha256(j.canonical_bytes(a)).hexdigest()

def bits(a):
    return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')

def rows(indices):
    return [r[0]//12 for r in indices]

def references():
    """Expected states only. In particular P and the completed A,B do not
    go to any gate. All disabled physical words start occupied and survive.
    """
    live = j.live(18)
    raw = live.T
    assert (raw[0] == 1).all()
    target = np.array(raw,copy=True)
    mid = raw[rows(T)].copy()
    hom = mid.copy()
    real = mid.copy()
    recip = j.blank(1,N).astype(np.uint16)
    levels = j.bank()[:,0]
    guard = levels >= 21
    flag = levels >= 25
    tags = ('weighted','historical','directed')
    counts = {}
    for tag in tags:
        sl = j.COHORTS[tag]
        v = levels[sl]
        counts[tag] = dict(rows=len(v),active21=j.pop(v>=21),active25=j.pop(v>=25),
                           bypass25=j.pop(v<25),active26=j.pop(v>=26),active27=j.pop(v>=27))
        for k in (21,25,26,27):
            assert counts[tag]['active'+str(k)] == j.rec5('route')['VERIFIED']['counts'][tag][str(k)]
    check = j.Hs('W','post_bias','V','new_pair','fused_carry','unaltered_inactive_T')
    nonzero = nonempty = offchanged = 0
    total = 0
    for pos,v in j.batches5():
        assert pos == total
        n = len(v['level'])
        sl = slice(pos,pos+n)
        sel = v['level']>=25
        j.eq(sel,flag[sl])
        total += n
        # The three future physical A slots are ordinary occupied residuals
        # now. On the common bypass those slots do not change between cuts.
        d = v['d']
        tail = v['e'][14:18]
        j.eq(tail,raw[rows(T),sl])
        echo = raw[rows(A[1:4]),sl]
        j.eq(echo,v['e'][[13,8,9]])
        mix = np.vstack((d[0],np.where(sel,d[1:4],echo))).astype(np.int32)
        z = ag.solve(tail,mix,4)
        mid[:,sl] = z
        j.eq(j.prod(mix,z)[:4],tail)
        offchanged += j.pop((z[:,~sel]!=tail[:,~sel]).any(axis=0))
        nonempty += j.pop(tail[:,~sel].any(axis=0))
        check['unaltered_inactive_T'].update(j.canonical_bytes(tail[:,~sel]))
        if not sel.any():
            continue
        u = j.subset(v,sel)
        a,b,x,y = j.site(u,25)
        den = u['d'][:4]
        ix = pos+np.flatnonzero(sel)
        assert (den[0]==1).all() and a[0].all()
        j.eq(j.prod(u['f'][6],b)^j.sh(j.site(u,23)[0],2),a)
        target[np.ix_(rows(A+B),ix)] = np.vstack((a,b))
        recip[0,ix] = j.I[a[0]]
        w = j.prod(a,u['e'][:14])[14:18]
        p = ag.solve(w,den,4)
        nonzero += j.pop(p.any(axis=0))
        h = j.prod(a[:4],z[:,sel])[:4]
        j.eq(h,ag.solve(j.prod(a[:4],x)[:4],den,4))
        j.eq(h^p,y)
        j.eq(ag.solve(j.prod(den,y)[:4]^w,a,4),x)
        j.eq(j.prod(den,ag.solve(h,a,4))[:4],x)
        hom[:,ix] = h
        real[:,ix] = y
        for key,val in [('W',w),('post_bias',p)]:
            check[key].update(j.canonical_bytes(val))
        # Compose the 25->26 and 26->27 rows. This is a separate
        # algebraic factorization test, with no price or gate credit.
        assert np.array_equal(y[0]!=0,u['level']>=26)
        take = y[0]!=0
        if not take.any():
            continue
        low,high = z[:,sel][:,take].reshape(2,2,-1)
        a,b,p,y = (r[:,take] for r in (a,b,p,y))
        f = u['f'][7][:,take]
        F = j.prod(f,a)^j.sh(b,2)
        r = j.prod(a[:2],low)[:2]^p[:2]
        k = j.prod(a[:4],low)[2:4]^p[2:]
        j.eq(r,y[:2])
        j.eq(j.prod(a[:2],high)[:2]^k,y[2:])
        j.eq(j.prod(F[:2],r)[:2],
             np.vstack((j.homogeneous(r.shape[1]),j.blank(1,r.shape[1]))))
        offset = ag.solve(j.prod(F[:4],np.vstack((r,k)))[2:4],a,2)
        V = j.prod(F[:2],high)[:2]^offset
        next_F,next_A,next_V = ag.forward(a,b,y,1)
        j.eq(F,next_F)
        j.eq(a,next_A)
        j.eq(V,next_V)
        j.eq(ag.solve(V^offset,F,2),high)
        j.eq(ag.solve(r^p[:2],a,2),low)
        recovered = j.prod(a[:2],V)[:2]^j.prod(F[:4],r)[2:4]
        j.eq(ag.solve(recovered,F,2),y[2:])
        check['V'].update(j.canonical_bytes(V))
        check['fused_carry'].update(j.canonical_bytes(offset))
        go = V[0]!=0
        assert np.array_equal(go,u['level'][take]>=27)
        if go.any():
            g = u['f'][8][:,take][:,go]
            G = j.prod(g,F[:,go])^j.sh(a[:,go],2)
            gn,fn,empty = ag.forward(F[:,go],a[:,go],V[:,go],1)
            assert not len(empty)
            j.eq(G,gn)
            j.eq(F[:,go],fn)
            j.eq(ag.solve(np.vstack((j.homogeneous(G.shape[1]),j.blank(1,G.shape[1]))),G,2),V[:,go])
            check['new_pair'].update(j.canonical_bytes(np.vstack((gn,fn))))
    assert total == N
    j.eq(hom[:,~flag],raw[rows(T)][:,~flag])
    j.eq(real[:,~flag],raw[rows(T)][:,~flag])
    hashes = dict(j.hexes(check),raw=sha_words(raw),pre=sha_words(mid),hom=sha_words(hom),
                  Y=sha_words(real),carried=sha_words(recip),enabled=j.sha(flag),earlier=j.sha(guard))
    meta = dict(cohorts=counts,rows=N,active=j.pop(flag),inactive=j.pop(~flag),
                occupied_inactive=nonempty,bypass_in_temporary_basis=offchanged,
                nonzero_post_bias=nonzero,hashes=hashes,word_mismatches=0)
    return raw,guard,flag,target,mid,hom,real,recip,meta

def select_coeff(s,old,echo):
    """Temporarily put echo+c*(old+echo) on 12 clean wires."""
    add(s,echo,old)
    val,drop = mask(s,C,old)
    add(s,echo,val)
    def finish():
        add(s,echo,val)
        drop()
        add(s,echo,old)
    return val,finish

def early(s,back):
    # The outgoing denominator has unit constant term. Keep b1 through
    # both outside shears; allocate just one other coefficient at a time.
    b,release = select_coeff(s,D[1],A[1])
    x,y,z,t = T
    def outside(i):
        xorprod(s,b,T[i],T[i+1])
    outside(2 if back else 0)
    # Middle map (x,y) -> (d2*x + d1*y, d3*x + d2*y).
    # Karatsuba: p=d2*(x+y), q=(d1+d2)*y, r=(d2+d3)*x.
    w,drop = select_coeff(s,D[2],A[2])
    add(s,y,x)
    add(s,z,t)
    xorprod(s,w,x,z)
    add(s,z,t)
    add(s,y,x)
    add(s,b,w)
    xorprod(s,w,y,z)
    add(s,b,w)
    drop()
    for data in (D,A):
        add(s,data[2],data[3])
    w,drop = select_coeff(s,D[3],A[3])
    xorprod(s,w,x,t)
    drop()
    for data in (D,A):
        add(s,data[2],data[3])
    outside(0 if back else 2)
    release()

def late(s,t,back):
    # A[1:4] are read directly. Only the diagonal is masked.
    pa.transform(s,A,None,t,None,T,not back)

def unit_power(s,v,r,back):
    """v <- v^(1+2^r), v[0] implicitly 1. Descend before overwriting
    any source. All square maps are linear. No auxiliary signs survive.
    """
    jump = 1<<r
    first = ag.square_ops()
    aux = s.alloc(12)
    indices = range(jump,len(v))
    for k in (indices if back else reversed(indices)):
        for i in range(1,1+k//jump):
            q = k-jump*i
            add(s,v[i],aux)
            for _ in range(r):
                s.apply_linear(aux,first)
            if q:
                xorprod(s,aux,v[q],v[k])
            else:
                add(s,aux,v[k])
            for _ in range(r):
                s.apply_linear(aux,first[::-1])
            add(s,v[i],aux)
    s.release(aux)

def pass_series(s,index,back):
    """Save each pivot in its own occupied word. For a=0, extend with
    a temporary unit so every step is bijective even on disabled inputs.
    """
    v = E[2*index:13]
    a,tail = v[0],v[1:]
    sentinel = D[0][1]  # 0 in the reference layout, restored on return.
    zero(s,a,sentinel)
    s.cx(sentinel,a[0])
    inv = mask3.make(s,a,False)
    def initial_chart():
        def q_in():
            for x,y in zip(Q,tail[1:]):
                add(s,x,y)
        if not back:
            q_in()
        pa.tri(s,D[1:],None,None,None,[inv]+tail,back)
        if back:
            q_in()
    if back and not index:
        initial_chart()
    for x in tail:
        scale(s,a,inv,x,not back)
    # U^16=1 mod z^13 when U_0=1. Exponent 15=(1+4)(1+2).
    degrees = [2,1] if len(v)>4 else [1]
    for r in (reversed(degrees) if back else degrees):
        unit_power(s,v,r,back)
    for x in tail:
        scale(s,a,inv,x,not back)
    if not back and not index:
        initial_chart()
    mask3.clear(s,a,inv,False)
    s.cx(sentinel,a[0])
    zero(s,a,sentinel)

def refine(s,elig):
    """XOR [eligible through 21 AND four further pivots are units] into C.
    D0 is 1 over the entire input bank. Only its zero high bits are used.
    """
    for k in range(6):
        pass_series(s,k,False)
    flags = D[0][1:5]
    for u,p in zip(flags,E[6:13:2]):
        zero(s,p,u)
        s.x(u)
    stack = []
    left = elig
    for right in flags[:-1]:
        out = [s.alloc(1)]
        s.ccx(left,right,out[0])
        stack.append((left,right,out))
        left = out[0]
    s.ccx(left,flags[-1],C)
    for a,b,out in reversed(stack):
        ms = s.hmr(out)
        s.pay_cz(ms[0],a,b)
        s.settle(ms)
    for u,p in zip(flags,E[6:13:2]):
        s.x(u)
        zero(s,p,u)
    for k in reversed(range(6)):
        pass_series(s,k,True)

def control(s,back):
    # c25 implies c21. Park the old flag in the constant first bit of D0
    # on the bypass. The active D0 remains exactly 1.
    keep = [s.alloc(1)]
    if back:
        s.x(keep[0])
        s.swap(keep,D[0][:1])
    else:
        s.swap(keep,[C])
    refine(s,keep[0])
    if back:
        s.swap(keep,[C])
    else:
        s.swap(keep,D[0][:1])
        s.x(keep[0])
    s.release(keep)

def unpack_control(s,t,back):
    # Output has the original eligibility and c25/A0, with 24 clean bits.
    # c25 is nonzero(t). Reconstruct it on demand, charging the test.
    keep = [s.alloc(1)]
    if back:
        s.swap(keep,[C])
        s.x(C)
        zero(s,t,C)
    def write_marker():
        s.x(D[0][0])
        s.cx(keep[0],D[0][0])
    if back:
        write_marker()
    s.cx(C,keep[0])
    s.x(C)
    s.ccx(C,D[0][0],keep[0])
    s.x(C)
    if not back:
        write_marker()
        zero(s,t,C)
        s.x(C)
        s.swap(keep,[C])
    s.release(keep)

def walk(s,full,back,t=None):
    """Same 7 updates, with the original carried-inverse primitive.
    The short prefix never touches T. The extension computes all of Y."""
    for k in (range(24,17,-1) if back else range(18,25)):
        d,q,e = STEPS[k]
        cut = (18 if full else 14)-2*(k-18)
        if k==24 and not full:
            t = nine.edge(s,d,q,e[:cut],t,False,back)
        else:
            t,_ = pa.step(s,d,q,e[:cut],t,k==18,False,back)
        assert not s.hmr_targets
    assert (t is None)==back
    return t

def snapshot(s):
    return s.t_count(),s.next_mid,s.ops.copy()

def delta(s,snap):
    c,m,ops = snap
    assert not s.hmr_targets
    assert s.hmr_checked_lanes == N*s.next_mid
    return dict(T=s.t_count()-c,HMR=s.next_mid-m,pairs=(s.next_mid-m)*N,ops=dict(s.ops-ops))

def cost(stats,key='T'):
    return sum(v[key] for v in stats.values())

def verify(raw,guard,flag,target,mid,hom,real,recip):
    base = bits(guard)
    selected = bits(flag)
    s = pa.g.ExactGateSim(pack(raw)+[base],N,36,853)
    original = s.v.copy()
    initial_phase = s.phase
    checks = {}
    start = snapshot(s)
    control(s,False)
    checks['generate'] = delta(s,start)
    s.check_clean()
    assert s.phase==initial_phase and s.v[C]==selected
    for bit in range(C):
        assert s.v[bit] == (base if bit==0 else original[bit])
    parked = s.v.copy()
    carried = pack(recip)
    probe = ag.phase_probe(s,853)
    assert s.phase==probe
    print('CONTROL',checks['generate']['T'],flush=True)
    circuits = {}
    def segment(full,back,t):
        old_phase = s.phase
        part = {}
        def bill(name,fn,*args):
            before = snapshot(s)
            result = fn(*args)
            part[name] = delta(s,before)
            assert s.phase==old_phase
            return result
        def divide():
            # Even the optional c/D0 packet can stay parked throughout
            # the early basis change. It is the Boolean c in the field.
            packet = s.alloc(12)
            s.cx(C,packet[0])
            early(s,back)
            s.cx(C,packet[0])
            s.release(packet)
        if back:
            bill('endpoint',unpack_control,s,t,True)
            assert s.v[C]==selected
            if not full:
                bill('A',late,s,t,True)
                equal(s,[t],recip)
                equal(s,T,mid)
        elif not full:
            bill('D',divide)
            equal(s,T,mid)
        t = bill('rows',walk,s,full,back,t)
        if back:
            if not full:
                equal(s,T,mid)
                bill('D',divide)
            assert t is None and s.v==parked
            s.check_clean()
        else:
            assert s.v[C]==selected
            assert [s.v[i] for i in t]==carried
            if not full:
                equal(s,T,mid)
                bill('A',late,s,t,False)
                equal(s,[t],recip)
            bill('endpoint',unpack_control,s,t,False)
            target[rows(T)] = real if full else hom
            equal(s,WORDS,target)
            equal(s,[t],recip)
            assert s.v[C]==base
            assert not any(s.v[i] for i in range(853,len(s.v)) if i not in t)
        assert s.peak==889
        assert part['endpoint']['T']==12
        if not full:
            assert part['D']['T']==5*42+3*12
            assert part['A']['T']==9*42+12
        return t,part

    for full,name in [(False,'homogeneous'),(True,'with_offset')]:
        t,fw = segment(full,False,None)
        assert s.phase==probe
        # Include the 12 carried bits in the phase witness even if the
        # allocator permuted their physical indices.
        probe ^= ag.phase_probe(s,853)
        for i in t:
            s.z_ext(i,s.one)
            probe ^= s.v[i]
        t,rv = segment(full,True,t)
        assert s.phase==probe and s.v==parked
        circuits[name] = dict(forward=fw,reverse=rv,
                              forward_T=cost(fw),return_T=cost(rv),
                              sign_lane_pairs=cost(fw,'pairs')+cost(rv,'pairs'))
        print('CLOSED',name,cost(fw),cost(rv),s.next_mid,flush=True)
    start = snapshot(s)
    control(s,True)
    checks['clear'] = delta(s,start)
    s.check_clean()
    assert s.v==original and s.phase==probe
    assert s.peak==889 and not s.hmr_targets
    assert checks['generate']['T']==checks['clear']['T']
    assert s.hmr_checked_lanes==s.next_mid*N
    assert sum(z['pairs'] for z in checks.values()) + sum(z['sign_lane_pairs'] for z in circuits.values())==s.hmr_checked_lanes
    h = circuits['homogeneous']
    fee = {d:sum(h[d][k]['T'] for k in ('D','A')) for d in ('forward','reverse')}
    signs = sum(h[d][k]['HMR'] for k in ('D','A') for d in ('forward','reverse'))
    assert list(fee.values())==[636,636] and signs==192
    direct = circuits['with_offset']
    prefix = {d:h[d]['rows']['T'] for d in ('forward','reverse')}
    extra = {d:direct[d]['rows']['T']-prefix[d] for d in prefix}
    # L H^-1 is an exact post-translation using these actual tested paths.
    # Endpoints are included; do not sum this and a second copy of H.
    translation = dict(forward=h['return_T']+direct['forward_T'],
                       reverse=direct['return_T']+h['forward_T'])
    return dict(peak_Q=s.peak,rows=N,HMR=s.next_mid,sign_lane_pairs=s.hmr_checked_lanes,
                full_trace_T=s.t_count(),control_from_given_c21=checks,circuits=circuits,
                homogeneous_only=dict(T=fee,CCX_each=636,HMR_both=signs,sign_lane_pairs=signs*N,
                    scratch_bits=24,packet_bits=12,occupied_words=71,branch_bits=1),
                prefix_only_T=prefix,direct_extension_increment_T=extra,
                measured_path_costs_for_post_translation_T=translation,
                value_errors=0,phase_errors=0,HMR_errors=0,dirty_scratch=0,inverse_errors=0)

def save(file,thing):
    path = HERE/file
    doc = json.dumps(thing,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    path.write_text(doc,encoding='utf-8')
    assert json.loads(path.read_text(encoding='utf-8'))==thing

def main():
    data = references()
    print('INPUT',data[-1]['active'],data[-1]['inactive'],flush=True)
    # Use the archived 69/39 norm mask for both prefix lengths. Only
    # local Python bindings change, and they are restored on exit.
    old = pa.rcpt,pa.unrcpt
    try:
        pa.rcpt,pa.unrcpt = mask3.make,mask3.clear
        gate = verify(*data[:-1])
    finally:
        pa.rcpt,pa.unrcpt = old
    word = data[-1]
    scope = ('DQI fixed RS. k=25,n=4. Split homogeneous transform D^-1 at 18, A at 25. '
             'Reversible 21-to-25 branch test with c21 supplied. A separate direct 18-word '
             'extension computes the real offset. Adjacent 25->26->27 feedback is word-only.')
    plan = dict(build=False,net_saving=None,new_score=None,complete_T=None,complete_Q=None,
                nominal_homogeneous_each_T=660,measured_homogeneous_each_T=636,
                local_difference_each_T=24,nominal_join_each_T=1271,
                remaining_if_common_control_each_T=635,
                feedback=dict(T=None,Q=None,HMR=None,steps=[25,26,27]),
                scope='No projection credits the expensive control, direct extension or word-only feedback against the compact tree.')
    missing = ['The input c21 and its upstream coherent preparation and final disposal.',
               'A cheap streaming post-bias. The measured full 18-word extension is expensive.',
               'Integration with the compact segmented prefix, changing masks, other paths and joins.',
               'Gate realization of the factored two-step feedback including branch changes.']
    v = dict(scope=scope,samples=word,gates=gate,
             input_route_sha256=j.sha(j.bank()),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    assert v['input_route_sha256']==j.rec5('route')['VERIFIED']['hash']
    summary = dict(active=word['active'],bypass=word['inactive'],rows=N,peak_Q=gate['peak_Q'],
                   homogeneous=gate['homogeneous_only'],sign_lane_pairs=gate['sign_lane_pairs'],
                   generate_T=gate['control_from_given_c21']['generate']['T'],
                   clear_T=gate['control_from_given_c21']['clear']['T'],endpoint_T_each=12,
                   extension_increment_T=gate['direct_extension_increment_T'],
                   post_translation_paths_T=gate['measured_path_costs_for_post_translation_T'],
                   errors=0)
    save('receipt.json',dict(VERIFIED=v,PROJECTED=plan))
    save('handoff.json',dict(track='astra_feedback',scope=scope,verified=summary,projected=plan,
                             missing=missing,build=False,net_saving=None))
    print('VERIFIED',summary,flush=True)

if __name__=='__main__':
    main()
