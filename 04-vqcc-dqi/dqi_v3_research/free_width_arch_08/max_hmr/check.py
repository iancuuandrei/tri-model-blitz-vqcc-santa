# SPDX-License-Identifier: Apache-2.0
r"""Two consecutive regular DQI E steps. CPU replay: python -I -B ..\guard.py check.py
Same physical input as free_width_arch_06/chair/recent.py, rows_E only.
Apache-2.0 field, norm, interpolation and exact gate simulator from earlier rounds.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import eight as j
from pivot import add, xorprod, payprod, bitpack
from chart import axpy, lincols, ops, powrow, vdm
from rows35 import wire_layout, make, clear, pa, pack, equal
from unit import mask
from pivot_scale import norm_on, norm_off, conjugate

np, ag = j.np, j.ag
HERE = Path(__file__).resolve().parent
SITES = tuple(range(9,35,2))
C = 852


def inverse8(s,b):
    """Four CCX for c*inv0 in GF(8), polynomial 0xb, low bit first.
    A=x*y, B=c*(A+z), U=(B+y)*(x+c)+A, V=(B+x+c)*(y+c)+A+c.
    Output bits (V,B,U). Keep A for the measurement of B.
    """
    x,y,z = b
    A = s.alloc(1)
    out = s.alloc(3)
    V,B,U = out
    def and_gate(l,r,dst,erase):
        if erase:
            debt = s.hmr(dst,release=False)
            s.pay_cz(debt[0],l,r)
            s.settle(debt)
        else:
            s.ccx(l,r,dst)
    def base(erase):
        s.cx(A,z)
        and_gate(C,z,B,erase)
        s.cx(A,z)
    def side(x,y,dst,extra,erase):
        s.cx(y,B)
        if extra:
            s.cx(C,B)
        s.cx(C,x)
        and_gate(B,x,dst,erase)
        s.cx(C,x)
        if extra:
            s.cx(C,B)
        s.cx(y,B)
    def offset():
        s.cx(A,U)
        s.cx(A,V)
        s.cx(C,V)
    and_gate(x,y,A,False)
    base(False)
    side(x,y,U,False,False)
    side(y,x,V,True,False)
    offset()
    def finish():
        offset()
        side(y,x,V,True,True)
        side(x,y,U,False,True)
        base(True)
        and_gate(x,y,A,True)
        s.release(out)
        s.release(A)
    return out,finish


def reciprocal(s,x,old=None):
    """Commit or remove one masked packet. Norm schedule adapted from mask3.
    The harness alone still calls the original make and clear.
    """
    start = s.t_count()
    basis = pa.g.quad_basis(12)
    if old is not None:
        s.apply_linear(old,basis['to_ops'])
        debt = s.hmr(old)
    n = norm_on(s,x,12)
    b = norm_on(s,n,6)
    t,finish = inverse8(s,b)
    w = conjugate(s,n,t)
    if old is not None:
        s.apply_linear(x,basis['to_ops'])
        a,h = x[:6],x[6:]
        add(s,h,a)
        payprod(s,a,w,debt[:6])
        payprod(s,h,w,debt[6:])
        add(s,h,a)
        s.apply_linear(x,basis['from_ops'])
        s.settle(debt)
        conjugate(s,n,t,w)
    finish()
    norm_off(s,n,b)
    norm_off(s,x,n)
    if old is None:
        y = conjugate(s,x,w)
        norm_off(s,y,w)
        assert s.t_count()-start==67
        return y
    assert s.t_count()-start==37


def flip(s, x):
    """Add 1 only when the supplied common control is off."""
    s.x(C)
    s.cx(C,x[0])
    s.x(C)


def masked_move(s, x, factor, square=False, cross=None, previous=None):
    """x <- factor*x on active lanes. Measure c*x; the caller pays later."""
    v,_ = mask(s,C,x)
    if previous is not None:
        old,coeff = previous
        pay(s,old,coeff,v)
    if cross is not None:
        coeff,dst = cross
        xorprod(s,coeff,v,dst)
    add(s,v,x)
    (ag.times_square if square else xorprod)(s,factor,v,x)
    return s.hmr(v)


# Direct coefficient payments keep all CZ signs separate, with no scratch CX.
BINARY = [(i,k,pa.g.bits(j.M.mul(1<<i,1<<k))) for i in range(12) for k in range(12)]


def pay12(s,x,y,debt):
    for i,k,cols in BINARY:
        for bit in cols:
            s.pay_cz(debt[bit],x[i],y[k])


def pay(s, debt, factor, x, square=False):
    if square:
        s.apply_linear(factor,ag.square_ops())
    pay12(s,factor,x,debt)
    if square:
        s.apply_linear(factor,ag.square_ops()[::-1])
    s.settle(debt)


def fan(s,root,targets,coeffs,transpose=False):
    """Emit the linear gates for targets += coeffs*root, or root += dot(coeffs,targets).
    Group the 12 source bits in two sixes. For each nonempty subset visit
    its parity by Gray code, fan to all consumers, and restore the root.
    For the dot product, use transposed field matrices and transpose the circuit.
    """
    circuit = []
    tables = [lincols(c) if transpose else pa.g.rows_from_cols(lincols(c)) for c in coeffs]
    for base in (0,6):
        uses = [[] for _ in range(64)]
        for reg,rows in zip(targets,tables,strict=True):
            for dst,row in zip(reg,rows):
                uses[(row>>base)&63].append(dst)
        for k in range(6):
            pivot = root[base+k]
            prev = 0
            for i in range(1<<(5-k)):
                gray = (i^(i>>1))<<(k+1)
                if i:
                    circuit.append((root[base+(gray^prev).bit_length()-1],pivot))
                for dst in uses[(1<<k)|gray]:
                    circuit.append((pivot,dst))
                prev = gray
            if prev:
                circuit.append((root[base+prev.bit_length()-1],pivot))
    if transpose:
        for i,k in reversed(circuit):
            s.cx(k,i)
    else:
        for i,k in circuit:
            s.cx(i,k)


def delta(x,y):
    return [i^k for i,k in zip(x,y,strict=True)]


def interpolate(s,L,M,d,q):
    """Nonzero evaluations. Merge undo(k) with prepare(k+1), on both banks."""
    n = len(q)
    mat = vdm(n+1)
    last_d = last_q = [0]*(n-1)
    for k in range(1,n+1):
        c = mat[k][1]
        assert mat[k][0]==0 and c
        now_d = powrow(k,n)[1:]
        now_q = [j.M.div(a,c) for a in mat[k][2:]]
        fan(s,d[1],d[2:],delta(last_d,now_d),True)
        fan(s,q[0],q[1:],delta(last_q,now_q))
        axpy(s,M,L,k^(k-1))
        s.apply_linear(q[0],ops(c)[::-1])
        xorprod(s,L,d[1],q[0])
        s.apply_linear(q[0],ops(c))
        last_d,last_q = now_d,now_q
    axpy(s,M,L,n)
    fan(s,d[1],d[2:],last_d,True)
    fan(s,q[0],q[1:],last_q)
    return mat[0]


def high(s,d,q,a,b,u,t,raw_a):
    """Output a=c*A0, t=E0 on both lanes. When raw_a, park the off
    payload in t during interpolation. The zero point also restores A1.
    Adapted from the Apache-2.0 astra_pivot and hybrid high product.
    """
    start = s.t_count()
    L = s.alloc(12)
    xorprod(s,u,a,L)
    if raw_a:
        add(s,a,t)
    debt = s.hmr(a,release=False)
    pay12(s,d[0],L,debt)
    if raw_a:
        s.x(C)
        for k,r in zip(debt,t):
            s.pay_cz(k,C,r)
        s.x(C)
    s.settle(debt)
    xorprod(s,L,d[1],b)
    M = a
    xorprod(s,u,b,M)
    n = len(q)
    zero = interpolate(s,L,M,d,q)
    pay(s,s.hmr(M,release=False),u,b)
    ag.spread(s,L,d[1],[b]+q,zero)
    xorprod(s,d[0],L,a)
    pay(s,s.hmr(L),u,a)
    if raw_a:
        add(s,a,t)
    assert s.t_count()-start==42*(n+1)+168


def scale_deferred(s,factor,x):
    v = s.alloc(12)
    xorprod(s,factor,x,v)
    s.swap(v,x)
    return s.hmr(v)


def diagonal(s,a,t,w,z,back):
    """One bypass exchange serves both diag products and both HMR payments."""
    x,y = (t,a) if back else (a,t)
    flip(s,x)
    dw = scale_deferred(s,x,w)
    dz = scale_deferred(s,x,z)
    flip(s,x)
    pa.on_bypass(s,a,t)
    flip(s,y)
    pay(s,dw,y,w)
    pay(s,dz,y,z)
    flip(s,y)


def carry(s,b,q,t,w,z,back):
    """P=a*E2+A2*t, J=a*E3+A3*t. h=b*t. Carry is (P+h^2,J+h*P).
    Both offsets and h vanish when c=0. Only one clean word.
    """
    def offset():
        xorprod(s,q[0],t,w)
        xorprod(s,q[1],t,z)
    if not back:
        offset()
    h = s.alloc(12)
    xorprod(s,b,t,h)
    def square():
        ops = ag.square_ops()
        s.apply_linear(h,ops)
        add(s,h,w)
        s.apply_linear(h,ops[::-1])
    if back:
        square()
    xorprod(s,h,w,z)
    if not back:
        square()
    pay(s,s.hmr(h),b,t)
    if back:
        offset()


def denominator(s,d,u,w,z,back):
    """Forward: only mask W here. Defer the active part of the second
    sign to the second pivot's c*Z. In reverse c*W serves both products.
    """
    if back:
        pay(s,masked_move(s,z,d[0]),u,z)
        pay(s,masked_move(s,w,d[0],cross=(d[1],z)),u,w)
        return
    flip(s,u)
    dw = scale_deferred(s,u,w)
    cw,done = mask(s,C,w)
    xorprod(s,d[1],cw,z)
    pay12(s,d[0],cw,dw)
    done()
    dz = scale_deferred(s,u,z)
    flip(s,u)
    s.x(C)
    for debt,out in ((dw,w),(dz,z)):
        for k,r in zip(debt,out):
            s.pay_cz(k,C,r)
    s.x(C)
    s.settle(dw)
    return dz


def pair(s,d,q,e,p,back,observe=None):
    """Circuit I/O: only d, q, E[:4], p and bit 852. No history or selectors.
    observe is the independent harness at the middle boundary, never a data source.
    """
    a,b,w,z = e
    first = [a,b]+q
    ledger = {}
    def bill(name,fn,*args,**kwargs):
        old = s.t_count()
        value = fn(s,*args,**kwargs)
        ledger[name] = s.t_count()-old
        return value
    def open_head(key,x,y,previous=None):
        r = bill(key+'_make',reciprocal,x)
        debt = bill(key+'_pivot',masked_move,y,r,True,previous=previous)
        s.swap(x,r)
        return r,debt
    def close_head(key,x,y,r):
        pay(s,bill(key+'_pivot',masked_move,y,r,True),x,y,True)
        s.swap(x,r)
        bill(key+'_clear',reciprocal,x,r)
    if not back:
        u = p
        t,debt1 = open_head('first',a,b)
        bill('first_high',high,d,q,a,b,u,t,False)
        bill('diagonal',diagonal,a,t,w,z,False)
        bill('carry',carry,b,q,t,w,z,False)
        dz = bill('denominator',denominator,d,u,w,z,False)
        bill('first_clear',reciprocal,d[0],u)
        if observe:
            observe(t,debt1+dz)
        v,debt2 = open_head('second',w,z,(dz,d[0]))
        # t is still the masked reciprocal, b is unchanged. Settle the
        # first pivot now, after entering the second, before changing d.
        pay(s,debt1,t,b,True)
        bill('second_high',high,first,d,w,z,t,v,False)
        bill('second_off',pa.on_bypass,w,v)
        pay(s,debt2,v,z,True)
        bill('second_clear',reciprocal,a,t)
        return v,ledger
    v = p
    t = bill('second_make',reciprocal,a)
    bill('second_high',high,first,d,w,z,t,v,True)
    close_head('second',w,z,v)
    if observe:
        observe(t,[])
    u = bill('first_make',reciprocal,d[0])
    bill('denominator',denominator,d,u,w,z,True)
    bill('carry',carry,b,q,t,w,z,True)
    bill('diagonal',diagonal,a,t,w,z,True)
    bill('first_high',high,d,q,a,b,u,t,False)
    close_head('first',a,b,t)
    return u,ledger


def frame(src,m,previous):
    """References only. Build rows from the tape, independently of the gate code.
    Sites advance by two, hence each active input has a valid preceding output.
    """
    _,layout = wire_layout()
    d,q,e = layout[m]
    D,Q,_ = layout[m+2]
    def ix(regs):
        return [r[0]//12 for r in regs]
    before = np.ones((len(src),71),np.uint16)
    before[:,1:] = src[:,:70]
    after = before.copy()
    packets = np.zeros((3,len(src)),np.uint16)
    middle = before[:,ix(e[2:4])].T.copy()
    control = (src[:,70]>=m+2).astype(np.uint16)
    for pos,u in j.pieces(src,4096):
        hit = np.flatnonzero(u[70]>=m+2)
        if not len(hit):
            continue
        loc = pos+hit
        v = u[:,hit]
        S = v[:70]
        f = v[71:].reshape(35,2,-1)
        if previous is None:
            x,y = j.rows6(dict(level=v[70],f=f),m)
        else:
            x = previous[np.ix_(loc,ix(d))].T.astype(np.int32)
            y = previous[np.ix_(loc,ix(q))].T.astype(np.int32)
        E = np.stack([np.bitwise_xor.reduce(j.mul(x,S[m+k:2*m+k+1][::-1]),axis=0)
                      for k in range(4)])
        before[np.ix_(loc,ix(d+q+e[:4]))] = np.vstack((x,y,E)).T
        packets[0,loc] = j.I[x[0]]
        for k in (m,m+1):
            nxt = j.blank(len(x)+1,len(hit))
            nxt[:-1] = j.mul(x,f[k,0])
            nxt[1:] ^= j.mul(x,f[k,1])
            nxt[2:] ^= y
            if k==m:
                # The next E pair read directly from the original 70 moments.
                # This reference never enters pair(), including its inverse.
                pair_E = np.stack([np.bitwise_xor.reduce(
                    j.mul(nxt,S[m+1+r:2*m+3+r][::-1]),axis=0) for r in range(2)])
                middle[:,loc] = pair_E
                j.eq(j.I[nxt[0]],E[0])
            else:
                j.eq(j.I[nxt[0]],pair_E[0])
            assert nxt[0].all()
            packets[k-m+1,loc] = j.I[nxt[0]]
            x,y = nxt,x
        after[np.ix_(loc,ix(D+Q))] = np.vstack((x,y)).T
    return before,after,control,packets,middle


def aligned(s,p,desired):
    """Just a wire permutation. The next consumer may start at fixed packet pins."""
    assert s.live==865 and not s.hmr_targets and not s.hmr_paid
    free = s.alloc(24)
    order = list(p)+free
    for i,w in enumerate(desired):
        if order[i]!=w:
            k = order.index(w)
            s.swap([order[i]],[order[k]])
            order[i],order[k] = order[k],order[i]
    s.release(sorted(order[12:]))
    assert order[:12]==desired and all(s.v[i]==0 for i in s.spare)
    return list(desired)


def test(src,m,previous,ref):
    before,after,flag,packets,middle = frame(src,m,previous)
    n = len(src)
    words,steps = wire_layout()
    d,q,e = steps[m]
    f = bitpack(flag)[0]
    s = pa.g.ExactGateSim(pack(before.T)+[f],n,36,853)
    orig = s.v.copy()
    pins = list(range(853,865))
    p = aligned(s,make(s,d[0]),pins)
    equal(s,[p],packets[:1])
    setup = s.t_count()
    assert setup==69
    first = steps[m+1][0]
    def observe(t,debt):
        assert s.live==865 and s.v[C]==f and all(s.v[i]==0 for i in s.spare)
        assert set(s.hmr_targets)==set(debt) and len(debt)==(0 if reverse else 24)
        equal(s,[t],packets[1:2])
        equal(s,e[2:4],middle)
        equal(s,first,after[:,[r[0]//12 for r in first]].T)
        assert all(s.v[i]==orig[i] for reg in d+e[4:] for i in reg)
    reverse = False
    r,lf = pair(s,d,q,e[:4],p,False,observe)
    r = aligned(s,r,pins)
    equal(s,words,after.T)
    equal(s,[r],packets[2:])
    assert s.v[C]==f and s.phase==0 and s.hmr_checked_lanes==s.next_mid*n
    fw,mid,ops = s.t_count(),s.next_mid,s.ops.copy()
    phase = ag.phase_probe(s,865)
    aft = s.ops.copy()
    reverse = True
    p,lb = pair(s,d,q,e[:4],r,True,observe)
    p = aligned(s,p,pins)
    equal(s,[p],packets[:1])
    assert s.v[:853]==orig[:853] and s.phase==phase
    cost_b = s.t_count()-fw
    clear(s,d[0],p)
    rev = s.t_count()-fw
    meas = ag.measurement(s,orig,phase,ops,mid,n,fw,rev,aft)
    assert s.peak==889 and rev-cost_b==39
    inside = (fw-setup,cost_b)
    assert inside==(sum(lf.values()),sum(lb.values()))
    assert inside==(84*m+1192,84*m+1192),(inside,lf,lb)
    prior = (84*m+1302,84*m+1326)
    delta = sum(prior)-sum(inside)
    assert delta==244
    hashes = dict(input_hash=j.sha(before),output_hash=j.sha(after),control_sha=j.sha(flag))
    acts = {k:j.pop(flag[v]) for k,v in j.COHORTS.items() if k!='all'}
    if ref:
        old = ref[str(m)]
        assert all(hashes[k]==old['rows_E'][k] for k in ('input_hash','output_hash'))
        assert hashes['control_sha']==old['control_sha'] and acts==old['active_cohorts']
        assert prior==(old['rows_E']['inside_fwd'],old['rows_E']['inside_back'])
        assert old['active']==j.pop(flag) and old['rows']==n
    print('VERIFIED',m,n,j.pop(flag),inside,delta,s.peak,meas['sign_lane_pairs'],flush=True)
    meas.update(m=m,active=j.pop(flag),off=n-j.pop(flag),active_cohorts=acts,
                packet_sha=[j.sha(t) for t in packets],mid_E_sha=j.sha(middle),**hashes,
                inside_fwd=inside[0],inside_back=inside[1],prior_inside=list(prior),
                local_reduction_T=delta,forward_parts=lf,return_parts=lb)
    return after,meas


def check_packets():
    """Exhaustive zero-extended inverse tables in the actual field basis."""
    totals = {}
    for bits,expected in ((3,np.array(pa.g.INV3,np.uint16)),(12,j.I)):
        x = np.tile(np.arange(1<<bits,dtype=np.uint16),2)
        c = np.repeat(np.arange(2,dtype=np.uint16),1<<bits)
        n = len(x)
        init = bitpack(x)[:bits]+[0]*(C-bits)+[bitpack(c)[0]]+[0]*12
        s = pa.g.ExactGateSim(init,n,24,865)
        before = s.v.copy()
        inputs = list(range(bits))
        if bits==3:
            y,done = inverse8(s,inputs)
        else:
            y = reciprocal(s,inputs)
        goal = np.where(c,expected[x],0).astype(np.uint16)
        assert [s.v[i] for i in y]==bitpack(goal)[:bits]
        assert s.v[:865]==before[:865] and not s.hmr_targets and s.phase==0
        fw,mid,ops = s.t_count(),s.next_mid,s.ops.copy()
        phase = ag.phase_probe(s,865)
        for i in y:
            s.z_ext(i,s.one)
            phase ^= s.v[i]
        after = s.ops.copy()
        if bits==3:
            done()
        else:
            reciprocal(s,inputs,y)
        rev = s.t_count()-fw
        assert (fw,rev)==((4,0) if bits==3 else (67,37))
        totals[str(bits)] = ag.measurement(s,before,phase,ops,mid,n,fw,rev,after)
        print('VERIFIED packet',bits,n,fw,rev,flush=True)
    return totals


def save(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n',
                           encoding='utf-8')


def main():
    packets = check_packets()
    src = j.data6()
    source_digest = j.sha(src)
    assert source_digest==j.rec6('tape')['VERIFIED']['hash']
    prior = j.rec6('recent')['VERIFIED']['sites']
    previous = None
    sites = {}
    for m in SITES:
        previous,r = test(src,m,previous,prior)
        sites[str(m)] = r
    rows = list(sites.values())
    forward = sum(r['inside_fwd'] for r in rows)
    reverse = sum(r['inside_back'] for r in rows)
    old = sum(sum(r['prior_inside']) for r in rows)
    reduction = old-forward-reverse
    assert old==80028 and reduction==13*244
    assert j.psutil.Process().memory_info().peak_wset<400_000_000
    aggregate = dict(sites=len(rows),rows_per_site=len(src),forward_inside_T=forward,
        return_inside_T=reverse,both_inside_T=forward+reverse,prior_both_inside_T=old,
        local_reduction_T=reduction,peak_Q=max(r['peak_Q'] for r in rows),
        sign_lane_pairs=sum(r['sign_lane_pairs'] for r in rows),
        HMR_both=sum(r['HMR_forward']+r['HMR_return'] for r in rows),
        failed_values=0,failed_phases=0,unclean_scratch=0)
    scope = ('Două rânduri E pe porți, separat pentru fiecare m impar de la 9 la 33. '
             'Control comun furnizat level>=m+2, 71 de cuvinte și pachet c/A0 la intrare. '
             'Ieșire D_(m+2), D_(m+1), pachet c/D0. Identitate la c=0.')
    verified = dict(scope=scope,script_sha256=j.digest(HERE/'check.py'),tape_sha256=source_digest,
        comparison='free_width_arch_06/receipts/recent.json, rows_E. I/O and control SHA-256 matched.',
        harness_T=dict(forward=69,reverse=39),
        costs='Inside excludes only harness. Op counts, HMR checks and forward_T/return_T include harness.',
        signs_between_rows=dict(forward=24,reverse=0),packet_pins=[853,864],
        packet_tests=packets,measurements=aggregate,sites=sites)
    missing = ['Proiecția și schimbările B/R','Controalele calculate coerent, salturile și rutarea',
               'Conectarea segmentelor, ieșirea și scorul complet']
    projected = dict(build=False,net_saving=None,full_T=None,full_Q=None,new_score=None,
        regular_subtotal_before_T=148858,regular_subtotal_after_T=148858-reduction,
        condition='Se înlocuiesc exact cele 13 perechi locale ale traseului regulat, o dată fiecare.',
        missing=missing)
    handoff = dict(track='max_hmr',scope=scope,verified=dict(**aggregate,
                   inside_T_each='84*m+1192',local_reduction_per_site_T=244,
                   masked_packet_T=[67,37]),projected=projected,
                   missing=missing,build=False,net_saving=None)
    save('receipt.json',dict(VERIFIED=verified,PROJECTED=projected))
    save('handoff.json',handoff)
    print('VERIFIED',aggregate,flush=True)
    print('PROJECTED',projected['regular_subtotal_after_T'],flush=True)


if __name__=='__main__':
    main()
