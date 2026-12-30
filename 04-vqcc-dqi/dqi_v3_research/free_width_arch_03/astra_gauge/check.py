# SPDX-License-Identifier: Apache-2.0
"""A determinant-one change of scale for the fixed 70-word DQI RS task.
Run only through the adjacent guard. The original packets and controls used in
comparisons never enter the algebraic inverse. No disk-backed work arrays.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joint as j
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
import time

# Apache-2.0 council primitives. We use the imported field and bit-plane
# simulator (including the Syed Asad Ali / Matt Liston / Arena arithmetic).
from pivot import g, xorprod, payprod, inv_into, bitpack
from chart import pack, equal, hold, axpy, ops, powrow, vdm, cross
from unit import mask, scale
from pair import cswap
from opening import triangular_nonunit

HERE = Path(__file__).resolve().parent
np, mul, I = j.np, j.mul, j.I
CUTOFFS = (23, 27, 30, 32, 34, 35)
FIRST, LAST = 18, 27
NW = 71
LIVE = NW*12
CONTROL = LIVE
W = 889
NORMAL = tuple(range(18, 35))
HASH = lambda a: hashlib.sha256(j.canonical_bytes(a)).hexdigest()

def encode(d, q, e):
    """t followed by the interleaved two rows and the scaled residual."""
    m = len(q)
    assert len(d) == m+1 and d[0].all()
    z = np.empty((1+2*m+len(e),d.shape[1]),np.int32)
    z[0] = d[0]
    z[1:2*m+1:2] = d[1:]
    z[2:2*m+1:2] = q
    z[2*m+1:] = e
    return z

def decode(z, m):
    return (np.concatenate((z[:1],z[1:2*m+1:2])),
            z[2:2*m+1:2],z[2*m+1:])

def normal(d, q, e):
    t = d[0]
    return mul(d,I[t]),mul(q,t),mul(e,I[t])

def unscale(z, back=False):
    """At the endpoint only, where the residual is all zero. Keep t alive."""
    t = z[0]
    assert t.all()
    y = np.empty_like(z)
    y[0] = t
    y[1::2] = mul(z[1::2], t if back else I[t])
    y[2::2] = mul(z[2::2], I[t] if back else t)
    return y

def solve(y, p, n):
    """Truncated solution of p x=y, including a non-unit leading coefficient."""
    if not n:
        return y[:0]
    assert p[0].all() and len(y) >= n
    x = y[:n].copy()
    f = I[p[0]]
    for k in range(n):
        x[k] = mul(f,x[k])
        count = min(n-k-1,len(p)-1)
        if count:
            x[k+1:k+1+count] ^= mul(x[k],p[1:1+count])
    return x

def upper(d, f):
    """Coefficient implementation of the high slice. The gate routine uses evaluation."""
    m, h = len(d)-1, len(f)-1
    if not m:
        return d[:0].copy()
    if h == 1:
        y = mul(f[1],d[1:])
        y[:-1] ^= mul(f[0],d[2:])
        return y
    return j.prod(d[1:],f)[h:]

def forward(d, q, e, h):
    n = len(e)-2*h
    assert n >= 0 and not e[:h-1].any() and e[h-1].all()
    u = e[h-1:]
    if h == 1:
        a = I[u[0]]
        w = np.stack((a,mul(u[1],j.sq(a))))
    else:
        one = np.zeros_like(u[:h+1])
        one[0] = 1
        w = solve(one,u,h+1)
    f = solve(w,d,h+1)
    dn = np.concatenate((w,q ^ upper(d,f)))
    qn = np.concatenate((e[:h-1],d))
    if n:
        num = j.prod(dn,u)
        assert np.all(num[0]==1) and not num[1:h+1].any()
        v = solve(num[h+1:],d,n)
    else:
        v = e[:0]
    return dn,qn,v

def backward(dn, qn, en, h):
    assert not qn[:h-1].any() and qn[h-1].all()
    d = qn[h-1:]
    f = solve(dn,d,h+1)
    q = dn[h+1:] ^ upper(d,f)
    rhs = j.blank(h+1+len(en),dn.shape[1])
    rhs[0] = 1
    if len(en):
        rhs[h+1:] = j.prod(d,en)[:len(en)]
    return d,q,np.concatenate((qn[:h-1],solve(rhs,dn,len(rhs))))

def undo_terminal(frame):
    """The gauge and normalized output, with no labels or saved operands."""
    z = unscale(frame,True)
    level = j.degree_code(frame[1:])
    jumps = Counter()
    for b in range(35,18,-1):
        ids = np.flatnonzero(level==b)
        if not len(ids):
            continue
        d,q,e = decode(z[:,ids],b)
        for g0,sel in j.groups(j.first(q)):
            assert g0 < b
            h = g0+1
            ix = ids[sel]
            z[:,ix] = encode(*backward(d[:,sel],q[:,sel],e[:,sel],h))
            level[ix] -= h
            jumps[h] += len(ix)
    assert np.all(z[0]==1)
    return z[1:],level,jumps

def boundary(old, new, i, b, ids):
    """Independent check across a block, using no intermediate quotients.
    This is comparison data only. It is not available in the in-place circuit.
    """
    if not len(ids):
        return 0
    d,_,e = decode(old[:,ids],i)
    dn,_,v = decode(new[:,ids],b)
    off = 2*(b-i)
    product = j.prod(dn,e)
    # The low numerator has degree < b-i, with both endpoint scales.
    assert not product[b-i:off].any()
    j.eq(product[off:off+len(v)],j.prod(d,v)[:len(v)])
    return len(ids)

@lru_cache(None)
def exceptional_cost(m,h):
    """A literal generic word schedule for longer jumps. Count an evaluation
    kernel m+h even though the comparison implementation expands upper().
    Frob squares need no separate product. No gate conversion is assumed here.
    """
    n = 70-2*(m+h)
    assert h>1 and n>=0
    high = m+h if m else 0
    def division(width,degree):
        return sum(1+min(i,degree) for i in range(width))
    # w[0] is the reciprocal directly. An explicit forward solve for 1/u
    # uses k products then one division by u0 for coefficient k>0.
    head = sum(k+1 for k in range(1,h+1))
    fac = division(h+1,m)
    top = sum(1+min(h+1+i,m+h) for i in range(n))
    low = division(n,m)
    rev = division(n+h+1,m+h)-1
    return dict(m=m,h=h,tail=n,row_high_evaluations=high,
                forward_products=high+head+fac+top+low,
                return_products=high+fac+low+rev,
                forward_reciprocals=2,return_reciprocals=2)

def word_batch(s, hist, exceptions, checks):
    w = s.shape[1]
    level = np.full(w,-1,np.int32)
    z = j.blank(71,w)
    for ids,_,d,_,q,e in j.packets(s):
        level[ids] = len(q)
        z[:,ids] = encode(d,q,e)
    assert np.all(level>=0)
    start, cut = z.copy(), level.copy()
    active = cut==FIRST
    stopped = np.zeros(w,bool)
    jumps = Counter()
    snap = {}
    ordinary = {}
    for i in range(36):
        ids = np.flatnonzero((level==i)&~stopped)
        if not len(ids):
            continue
        if i in (23,27):
            snap[i] = z.copy()
            ordinary[i] = active.copy()
            prev, k = (start,18) if i==23 else (snap[23],23)
            checks[f"exact_{k}_{i}"] += boundary(prev,z,k,i,np.flatnonzero(active))
        d,q,e = decode(z[:,ids],i)
        for k,sel in j.groups(j.first(e)):
            idx = ids[sel]
            if i>=FIRST and i<LAST and k!=0:
                active[idx] = False
            if k==len(e):
                stopped[idx] = True
                continue
            h = k+1
            assert i+h<=35
            if h>1:
                exceptions[(i,h)] += len(idx)
            if i<18:
                assert not active[idx].any()
            d0,q0,e0 = d[:,sel],q[:,sel],e[:,sel]
            dn,qn,en = forward(d0,q0,e0,h)
            if h>1 or i in (18,23):
                ref = j.push(*normal(d0,q0,e0),h)
                for a,b in zip(normal(dn,qn,en),ref):
                    j.eq(a,b)
                checks["compared_with_push"] += len(idx)
            checks["nonunit_incoming_scale"] += j.pop(d0[0]!=1)
            checks["live_zero_q0"] += j.pop(q0[0]==0) if len(q0) else 0
            checks["live_zero_d_top"] += j.pop(d0[-1]==0)
            z[:,idx] = encode(dn,qn,en)
            level[idx] += h
            jumps[h] += len(idx)
    assert stopped.all()
    for b in (23,27):
        if b not in snap:
            # There can be no still-ordinary lane if no lane reached b.
            assert not active.any()
            snap[b] = start
            ordinary[b] = active.copy()
    active = ordinary[27]
    assert not (active & ~ordinary[23]).any()
    checks["ordinary_18_to_23"] += j.pop(ordinary[23])
    checks["ordinary_18_to_27"] += j.pop(active)
    checks["nonunit_terminal_scale"] += j.pop(z[0]!=1)
    checks["no_advance"] += j.pop(cut==level)
    checks["start_below_18"] += j.pop(cut<18)
    checks["start_zero"] += j.pop(cut==0)
    checks["degree_35"] += j.pop(level==35)
    term = unscale(z)
    j.eq(j.degree_code(term[1:]),level)
    recovered,oldlevel,undo = undo_terminal(term)
    assert undo==jumps
    j.eq(start[1:],recovered)
    j.eq(cut,oldlevel)
    hist.update(jumps)
    return start,snap[23],snap[27],active,z,term

def cohorts():
    src = j.source()
    return (("weighted",src[:102400]),("historical",src[102400:]),("directed",j.extras()))

def word_tests(sets):
    count = sum(len(a) for _,a in sets)
    # Preserve only inputs, two checkpoints and terminal for the physical tests.
    # uint16 memory only. Both checkpoints include the whole residual.
    saved = [np.empty((n,count),np.uint16) for n in (71,71,71,71)]
    flags = np.empty(count,np.uint16)
    expected = j.receipt("sweep")["VERIFIED"]
    joint_in,joint_out = hashlib.sha256(),hashlib.sha256()
    rows = {}
    base = 0
    for name,src in sets:
        hist,exc,checks = Counter(),Counter(),Counter()
        hashes = [hashlib.sha256() for _ in range(5)]
        for pos,s in j.pieces(src,2048):
            sl = slice(base+pos,base+pos+s.shape[1])
            inp,middle,end,yes,z,term = word_batch(s,hist,exc,checks)
            for dst,a in zip(saved,(inp,middle,end,z)):
                dst[:,sl] = a[:len(dst)]
            flags[sl] = yes
            for digest,data in zip(hashes,(s,inp[1:],term[1:],z[0:1],term)):
                digest.update(j.canonical_bytes(data))
            if name!="directed":
                joint_in.update(j.canonical_bytes(inp[1:]))
                joint_out.update(j.canonical_bytes(term[1:]))
        totals = Counter()
        for key,n in sorted(exc.items()):
            costs = exceptional_cost(*key)
            for label in ("forward_products","return_products","forward_reciprocals","return_reciprocals"):
                totals[label] += n*costs[label]
        row = dict(rows=len(src),jumps=dict(sorted(hist.items())),
                   checks=dict(sorted(checks.items())),
                   jumps_above_one=sum(exc.values()),exceptions=[
                       dict(occurrences=n,**exceptional_cost(*key)) for key,n in sorted(exc.items())],
                   exception_totals_word_tariff=dict(totals),
                   **dict(zip(("input_sha","frame_sha","final_DQ_sha","gauge_sha","normal_with_scale_sha"),
                              [h.hexdigest() for h in hashes])),
                   failed_values=0,failed_cut_returns=0)
        rows[name] = row
        if name=="directed":
            for key in ("frame_sha","final_DQ_sha"):
                assert expected["designed"][key]==row[key]
        base += len(src)
        print("WORDS",name,len(src),dict(checks),"cpu",round(time.process_time(),2),flush=True)
    local = dict(rows=102414,frame_sha=joint_in.hexdigest(),final_DQ_sha=joint_out.hexdigest())
    for k,v in local.items():
        assert expected["local"][k]==v
    rows["local"] = local
    assert sum(rows[name]["checks"]["ordinary_18_to_27"] for name,_ in sets) == j.pop(flags)
    return rows,saved,flags

# ---------------- Actual gates for the ordinary branch ----------------

@lru_cache(None)
def square_ops():
    return g.cx_ops_for_rows(g.rows_from_cols([j.M.mul(1<<k,1<<k) for k in range(12)]))

def times_square(sim, left, right, dest, paying=False):
    a = square_ops()
    sim.apply_linear(left,a)
    (payprod if paying else xorprod)(sim,left,right,dest)
    sim.apply_linear(left,a[::-1])

def reciprocal(sim, word, on=None, discard=None):
    """Make [on]/word, or HMR-pay a register of that value.
    The norm and all of its tower are gone when this routine returns.
    Recompute the small tower for payment. 0 maps to 0 even off branch.
    """
    base = g.quad_basis(12)
    coeff = g.norm_cols(6,base["delta"])
    sim.apply_linear(word,base["to_ops"])
    low,high = word[:6],word[6:]
    norm = sim.alloc(6)
    xorprod(sim,low,high,norm)
    sim.xor_linear_cols(low,norm,coeff[0])
    sim.xor_linear_cols(high,norm,coeff[1])
    v,drop = inv_into(sim,norm)
    if on is None:
        factor = v
    else:
        factor = sim.alloc(6)
        for k,b in enumerate(v):
            sim.ccx(on,b,factor[k])
    # inv(low+high*w) = ((low+high) + high*w) / norm, w^2=w+delta.
    # Do not keep a 12-bit copy of the conjugate.
    if discard is None:
        out = sim.alloc(12)
        run = xorprod
    else:
        sim.apply_linear(discard,base["to_ops"])
        out = sim.hmr(discard)
        run = payprod
    run(sim,high,factor,out[6:])
    for a,b in zip(high,low):
        sim.cx(a,b)
    run(sim,low,factor,out[:6])
    for a,b in zip(high,low):
        sim.cx(a,b)
    if discard is None:
        sim.apply_linear(out,base["from_ops"])
    else:
        sim.settle(out)
    if on is not None:
        signs = sim.hmr(factor)
        for bit,s in zip(v,signs):
            sim.pay_cz(s,on,bit)
        sim.settle(signs)
    drop()
    sim.erase_norm_hmr(low,high,norm,base["delta"],6)
    sim.apply_linear(word,base["from_ops"])
    return out if discard is None else None

def pivot_gate(sim,on,x,y):
    # Both exchanges have the same control. Post-exchange, the unneeded
    # pair equals (inv(x), y*inv(x)^2) even when the branch is disabled.
    inv = reciprocal(sim,x)
    v = sim.alloc(12)
    times_square(sim,inv,y,v)
    cswap(sim,on,x,inv)
    cswap(sim,on,y,v)
    signs = sim.hmr(v)
    times_square(sim,inv,y,signs,True)
    sim.settle(signs)
    reciprocal(sim,x,discard=inv)

def spread(sim,left,right,result,weights):
    """Accumulate a scalar product in a direction without temporary targets."""
    p = max(range(len(weights)),key=lambda i: int(weights[i]!=0))
    c = weights[p]
    assert c
    column = [(reg,j.M.div(k,c)) for i,(reg,k) in enumerate(zip(result,weights)) if i!=p and k]
    dst = result[p]
    for reg,coef in column:
        axpy(sim,dst,reg,coef)
    if c!=1:
        sim.apply_linear(dst,ops(c)[::-1])
    xorprod(sim,left,right,dst)
    if c!=1:
        sim.apply_linear(dst,ops(c))
    for reg,coef in column:
        axpy(sim,dst,reg,coef)

def erase_product(sim,x,y,z):
    signs = sim.hmr(z)
    payprod(sim,x,y,signs)
    sim.settle(signs)

def high_gate(sim,on,d,q,a,b,initial):
    m = len(q)
    if initial:
        L,release_L = mask(sim,on,a)
    else:
        u = reciprocal(sim,d[0],on=on)
        L = sim.alloc(12)
        xorprod(sim,u,a,L)
    # The temporary in b is intentionally NOT recovered by a separate product.
    xorprod(sim,L,d[1],b)
    if initial:
        M,release_M = mask(sim,on,b)
    else:
        M = sim.alloc(12)
        xorprod(sim,u,b,M)
    interpolation = vdm(m+1)
    for p in range(1,m+1):
        row = interpolation[p]
        assert row[0]==0
        # The evaluation modifies only L and d[1] temporarily.
        axpy(sim,M,L,p)
        rhs,restore = hold(sim,d[1:],powrow(p,m))
        spread(sim,L,rhs,q,row[1:])
        restore()
        axpy(sim,M,L,p)
    if initial:
        release_M()
    else:
        erase_product(sim,u,b,M)
    # Last evaluation, p=0, restores b and fans into the upper coefficients.
    assert interpolation[0][0]==1
    spread(sim,L,d[1],[b]+q,interpolation[0])
    if initial:
        release_L()
    else:
        erase_product(sim,u,a,L)
        reciprocal(sim,d[0],on=on,discard=u)

def triangular_gate(sim,on,row,tail,times,carry):
    """d' * T plus the lost prefix, or division by d. No old e readout."""
    if not tail:
        return
    inv = reciprocal(sim,row[0],on=on)
    def transform():
        diag,done = mask(sim,on,row[0])
        def unit_off():
            sim.x(on)
            sim.cx(on,diag[0])
            sim.cx(on,inv[0])
            sim.x(on)
        unit_off()
        triangular_nonunit(sim,on,row[1:],diag,inv,tail,times)
        unit_off()
        done()
    def inject():
        # inv = [on]/d'_0. e1 = d'_1 inv^2 on the active branch.
        size = min(len(tail),len(row)-1)
        y = sim.alloc(12)
        times_square(sim,inv,row[1],y)
        coeff = row[1:size+2]
        if len(coeff)==size:
            zero = sim.alloc(12)
            coeff = coeff+[zero]
        cross(sim,coeff,[inv,y],tail[:size])
        if size==len(row)-1:
            sim.release(zero)
        sign = sim.hmr(y)
        times_square(sim,inv,row[1],sign,True)
        sim.settle(sign)
    if carry and not times:
        inject()
    transform()
    if carry and times:
        inject()
    reciprocal(sim,row[0],on=on,discard=inv)

def step_gate(sim,d,q,e,reverse):
    m = len(q)
    x,y,*tail = e
    jobs = [
        ("pivot",pivot_gate,(sim,CONTROL,x,y)),
        ("high",high_gate,(sim,CONTROL,d,q,x,y,m==FIRST)),
        ("numerator_and_carry",triangular_gate,(sim,CONTROL,[x,y]+q,tail,not reverse,True)),
        ("denominator",triangular_gate,(sim,CONTROL,d,tail,reverse,False))]
    tally = {}
    for key,fn,args in (reversed(jobs) if reverse else jobs):
        before = sim.t_count()
        fn(*args)
        tally[key] = sim.t_count()-before
        sim.check_clean()
    assert tally["pivot"]==168
    assert tally["high"]==42*(m+1)+(66 if m==18 else 240),tally
    return tally

def gates_layout():
    words = [list(range(12*k,12*(k+1))) for k in range(NW)]
    d,q,e = [words[0]]+words[1:37:2],words[2:37:2],words[37:]
    steps = []
    for m in range(18,27):
        assert len(d)==m+1 and len(q)==m and len(e)==70-2*m
        steps.append((d,q,e))
        d,q,e = e[:2]+q,d,e[2:]
    return words,steps,(d,q,e)

def phase_probe(sim,n):
    answer = 0
    for bit in range(2,n,7):
        sim.z_ext(bit,sim.one)
        answer ^= sim.v[bit]
    return answer

def measurement(sim,initial,phase,ops,mid,lanes,forward,back,phase_ops):
    assert sim.v == initial and sim.phase==phase
    sim.check_clean()
    assert not sim.hmr_targets
    assert sim.peak<=W
    assert sim.hmr_checked_lanes == lanes*sim.next_mid
    assert sim.t_count()==forward+back
    return dict(rows=lanes,forward_T=forward,return_T=back,peak_Q=sim.peak,
                HMR_forward=mid,HMR_return=sim.next_mid-mid,
                sign_lane_pairs=sim.hmr_checked_lanes,forward_ops=dict(ops),
                return_ops=dict(sim.ops-phase_ops),
                failed_values=0,failed_phases=0,unclean_scratch=0)

def anchor_test(saved,flags):
    initial,first,last,_ = saved
    size = len(flags)
    ctrl = bitpack(flags)[0]
    sim = g.ExactGateSim(pack(initial)+[ctrl],size,W-LIVE-1,LIVE+1)
    wires,steps,output = gates_layout()
    prior = sim.v.copy()
    bills,marks = {},{}
    maskbits = flags!=0
    for i,regs in enumerate(steps,18):
        bills[str(i)] = step_gate(sim,*regs,False)
        if i+1 in (23,27):
            d,q,e = steps[i-17] if i+1==23 else output
            basis = [d[0]]+[reg for pair in zip(d[1:],q) for reg in pair]+e
            assert len(basis)==71 and sorted(r[0] for r in basis)==list(range(0,LIVE,12))
            physical = initial.copy()
            target = first if i+1==23 else last
            for reg,ref in zip(basis,target):
                physical[reg[0]//12,maskbits] = ref[maskbits]
            equal(sim,wires,physical)
            assert sim.v[CONTROL]==ctrl
            marks[str(i+1)] = HASH(physical)
            print("ANCHOR",i+1,sim.t_count(),"cpu",round(time.process_time(),2),flush=True)
    before,ops,mid = sim.t_count(),sim.ops.copy(),sim.next_mid
    phase = phase_probe(sim,LIVE+1)
    phase_ops = sim.ops.copy()
    for i in range(len(steps)-1,-1,-1):
        back = step_gate(sim,*steps[i],True)
        assert back==bills[str(i+18)]
    row = measurement(sim,prior,phase,ops,mid,size,before,before,phase_ops)
    row.update(input_sha=HASH(initial),selection_sha=j.sha(flags.astype("<u2")),
               active=j.pop(maskbits),inactive=j.pop(~maskbits),steps=bills,
               physical_sha=marks,scale_and_rows_T_each=sum(r["pivot"]+r["high"] for r in bills.values()))
    return row

def endpoint_gate(sim,words,back):
    t = words[0]
    inv = reciprocal(sim,t)
    for i in range(1,len(words)):
        scale(sim,t,inv,words[i],bool(i%2)^back)
    reciprocal(sim,t,discard=inv)
    sim.check_clean()

def endpoint_test(raw):
    size = raw.shape[1]
    wires = gates_layout()[0]
    sim = g.ExactGateSim(pack(raw),size,W-LIVE,LIVE)
    prior = sim.v.copy()
    endpoint_gate(sim,wires,False)
    expected = unscale(raw)
    equal(sim,wires,expected)
    before,ops,mid = sim.t_count(),sim.ops.copy(),sim.next_mid
    assert before==70*42+102
    phase = phase_probe(sim,LIVE)
    phase_ops = sim.ops.copy()
    endpoint_gate(sim,wires,True)
    row = measurement(sim,prior,phase,ops,mid,size,before,before,phase_ops)
    row.update(input_sha=HASH(raw),normalized_and_gauge_sha=HASH(expected),normalized_DQ_sha=HASH(expected[1:]))
    return row


# ---------------- Accounting. Counterfactual prices are not measurements. ----

def row_cost(m):
    # Includes pivot, coefficients, masked inverse and p=0 restoration.
    return 42*(m+1)+(234 if m==18 else 408)

@lru_cache(None)
def crossings(n):
    if n<2:
        return 0
    return n-1+min(crossings(i)+crossings(n-i) for i in range(1,n))

def expanded(m):
    n = 2*(34-m)
    each = (126+42*n+54*crossings(n)) if n else 0
    carry = 42*(min(n,m+1)+2) if n else 0
    return row_cost(m)+2*each+carry

def pair(i,k,b,version):
    n = 2*(b-k)
    if n==0:
        return 0
    assert n>0 and i<k
    if version=="prior":
        return j.tri(n,i)+j.tri(n,k)
    divisor = j.tri(n,i) if i==18 else n+min(i,n-1)
    lost = 2*(k-i) if version=="joined" else 0
    return divisor+n+min(k,n+lost-1)

def best(version):
    # All contiguous partitions via last edge; count every minimizing one.
    dp = {18:(0,1,())}
    def edge(a,b):
        return pair(a,b,35,version)+sum(pair(i,i+1,b,version) for i in range(a,b-1))
    for b in range(19,36):
        options = [(dp[a][0]+edge(a,b),dp[a][1],dp[a][2]+(b,)) for a in range(18,b)]
        price = min(p for p,_,_ in options)
        ties = [(n,path) for p,n,path in options if p==price]
        dp[b] = price,sum(n for n,_ in ties),min(path for n,path in ties)
    fee,ways,cuts = dp[35]
    fixed = [edge(a,b) for a,b in zip((18,)+CUTOFFS,CUTOFFS)]
    return dict(min_products_each=fee,minimizers=ways,one_plan=cuts,
                anchor_plan=CUTOFFS,anchor_costs=fixed,anchor_sum=sum(fixed))

def price_table(anchor,endpoint):
    model = {k:best(k) for k in ("prior","head_free","joined")}
    assert [v["min_products_each"] for v in model.values()]==[299,359,403]
    assert sum(2*i-1 for i in NORMAL)==867
    old = 918*42
    kernel = sum(row_cost(m) for m in NORMAL)
    assert anchor["scale_and_rows_T_each"]==sum(row_cost(m) for m in range(18,27))
    assert anchor["forward_T"]==sum(expanded(m) for m in range(18,27))
    assert endpoint["forward_T"]==endpoint["return_T"]==3042
    new = kernel+endpoint["forward_T"]
    assert new==29082
    charges = dict(previous_screen=2*old+84*299,
                   gauge_with_old_unit_triangles=2*new+84*model["prior"]["min_products_each"],
                   gauge_nonunit_free_prefix=2*new+84*model["head_free"]["min_products_each"],
                   gauge_merged_prefix=2*new+84*model["joined"]["min_products_each"],
                   gauge_direct_every_tail=2*(sum(expanded(m) for m in NORMAL)+endpoint["forward_T"]))
    prices = {}
    widths = list(range(889,1151))
    def scenario(t,q):
        return dict(q=q,total_replacement_T=t,whole_B=j.whole3(t,q),
                    margin_300_T=j.budget3(q,300)-t,margin_290_T=j.budget3(q,290)-t)
    for name,val in charges.items():
        prices[name] = dict(q889=scenario(val,889),q901=scenario(val,901),
                            best_Q=min(widths,key=lambda q:j.whole3(val,q)))
    return (dict(partitions=65536,models=model,width_count=len(widths),
                 gate_ledger_matches_9=True,high_evaluations=sum(i+1 for i in NORMAL),
                 prior_high_products=867,prior_boundary_products=51),
            dict(scope="Static full normal path, fixed regular programs and independent bilinear tariffs. Not a complete coherent solver.",
                 each_T=dict(old_rows_and_edges=old,controlled_pivots_high_rows=kernel,
                             terminal_scale=endpoint["forward_T"],gauge_rows_and_edges=new,
                             first_9_steps_with_tails=anchor["forward_T"],
                             full_next_residual_every_step=sum(expanded(m) for m in NORMAL)),
                 models=prices,available_889_T={str(n):j.budget3(889,n) for n in (290,300)},
                 available_901_T={str(n):j.budget3(901,n) for n in (290,300)},
                 missing=["coherent labels and routing","long jump gates","joint blocked in-place schedule",
                          "normalized Q to N","live scale through S3 and return","global width and phases"],
                 build=False,net_saving=None,forward_T=None,return_T=None,peak_Q=None,HMR=None))

def gate_smoke():
    # A compact mixed test to check that no off-branch nonzero scalar
    # affects the answer. Also cover every field value in the norm tower.
    size = 4096
    x = np.arange(size,dtype=np.int32)
    values = np.stack((x,x ^ 3503))
    control = x%3!=0
    sim = g.ExactGateSim(pack(values)+[bitpack(control.astype(np.uint16))[0]],size,36,LIVE+1)
    regs = [list(range(12)),list(range(12,24))]
    start = sim.v.copy()
    pivot_gate(sim,24,*regs)
    y = values.copy()
    y[0,control] = I[x[control]]
    y[1,control] = mul(y[1,control],j.sq(y[0,control]))
    equal(sim,regs,y)
    pivot_gate(sim,24,*regs)
    assert sim.v==start
    sim.check_clean()
    assert sim.t_count()==2*168
    print("PIVOT",size,sim.peak,"cpu",round(time.process_time(),2),flush=True)

def write_document(name,contents):
    (HERE/name).write_text(json.dumps(contents,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")

def main():
    assert (HERE/"REPORT.md").is_file()
    gate_smoke()
    samples = cohorts()
    rows,saved,flags = word_tests(samples)
    end = endpoint_test(saved[-1])
    print("TERMINAL",end["forward_T"],end["peak_Q"],"cpu",round(time.process_time(),2),flush=True)
    physical = anchor_test(saved,flags)
    counts,projected = price_table(physical,end)
    total = sum(len(a) for _,a in samples)
    assert total==103078
    verified = dict(scope="Fixed DQI structured RS only. All word paths and two separate measured components.",
                    source_sha=j.sha(j.source()),weighted=102400,historical=14,directed=664,
                    rows=total,cohorts=rows,word_peak_persistent_words=71,
                    physical_18_23_27=physical,physical_unscale=end,
                    measurement_sign_pairs=physical["sign_lane_pairs"]+end["sign_lane_pairs"],
                    model_arithmetic=counts,materialized_F_words=0,
                    script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_document("receipt.json",dict(VERIFIED=verified,PROJECTED=projected))
    handoff = dict(track="astra_gauge",input="m, normalized D[1:], Q, E. For the gate chain one pre-existing control bit.",
                   output="normalized parent D[1:], Q plus live t, cleared after return. Internal d=tD, q=Q/t, e=tE.",
                   compatible_with=["normalized D,Q,E after explicit rescaling","joint.push / joint.pop_step convention"],
                   forward_T=None,return_T=None,peak_Q=None,HMR=None,
                   scope="All promised paths on words. Gate-tested full residual through 18->23->27 for nine unit jumps; identity otherwise. Separate terminal normalization.",
                   verified=dict(all_word_rows=total,frame_hash=rows["local"]["frame_sha"],
                                 final_DQ_sha=rows["local"]["final_DQ_sha"],anchor_active=physical["active"],
                                 anchor_T_each=physical["forward_T"],anchor_Q=physical["peak_Q"],
                                 anchor_pivots_and_high_each=physical["scale_and_rows_T_each"],
                                 endpoint_T_each=end["forward_T"],endpoint_Q=end["peak_Q"],
                                 HMR_sign_pairs=verified["measurement_sign_pairs"]),
                   projected=dict(normal_rows_with_scales_T_each=projected["each_T"]["gauge_rows_and_edges"],
                                  joined_tariff_889=projected["models"]["gauge_merged_prefix"]["q889"],
                                  joined_tariff_901=projected["models"]["gauge_merged_prefix"]["q901"],
                                  build=False,net_saving=None),
                   missing=projected["missing"],net_saving=None,build=False)
    write_document("handoff.json",handoff)
    print("RESULT",handoff,"cpu",round(time.process_time(),2),flush=True)

if __name__=="__main__":
    main()
