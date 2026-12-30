# SPDX-License-Identifier: Apache-2.0
r"""Four physical clocks of the fixed public DQI dual terminal, GF(4096).
Run from this directory with the given CPU prefix, python -I -B ..\guard.py check.py.
The original Apache-2.0 bit simulator, arithmetic and fixtures come via carry17.
No instance-dependent parameters reach solve_gates.
"""
from pathlib import Path
from collections import Counter
import hashlib
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
R10 = LAB / 'free_width_arch_10'
sys.path.insert(0, str(R10 / 'chair'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_shift():
    path = R10 / 'max_shift' / 'check.py'
    tag = read(R10 / 'COUNCIL.json')['max_shift']
    assert tag['replayed'] and digest(path) == tag['script_sha256']
    assert digest(path.with_name('receipt.json')) == tag['receipt_sha256']
    ref = read(path.with_name('receipt.json'))['VERIFIED']
    for name, fingerprint in ref['sources_sha256'].items():
        assert digest(R10 / name) == fingerprint, name
    spec = importlib.util.spec_from_file_location('dqi_shift_weave', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, ref


shift, REF = load_shift()
import carry17 as base
from carry17 import (zero, cswap, cadd, add, mask, make, scale, clear, xorprod,
                     payprod, hold, powrow, table, ag, M)
from all_patterns import histories

N = 17
FUSED = (0,)  # Public starts, numbered from the highest power.
assert shift.HOLD == 10


def bill(s, price, key, fn, *args):
    t = s.t_count()
    ret = fn(s, *args)
    price[key] += s.t_count() - t
    return ret


def ctrl(s, x, y, *bits, neg=False):
    """y += (XOR(bits) + neg) x. No fresh bit."""
    j = bits[0]
    for k in bits[1:]:
        s.cx(k, j)
    if neg:
        s.x(j)
    cadd(s, j, x, y)
    if neg:
        s.x(j)
    for k in reversed(bits[1:]):
        s.cx(k, j)


def times(s, bit, q, src, dst):
    """dst += (1 + bit) q src."""
    s.x(bit)
    t, close = mask(s, bit, q)
    xorprod(s, t, src, dst)
    close()
    s.x(bit)


def mix(s,r,mu,lam,src,dst):
    # On a double, use lambda here to cancel its later unmasked addition.
    factor,done = shift.selected(s,r,mu,lam)
    xorprod(s,factor,src,dst)
    done()


def end_mix(s,r,h,mu,lam,src,dst,debts=None):
    """Add [(1+r)(mu+lambda)+h lambda] src with one multiplier.

    In the direct circuit the two masks to repay are h lambda and
    (1+r+h)lambda + h mu. These include the suffix where r=h=1,
    on which the fourth payload digit d is zero.
    """
    t = s.alloc(12)
    ctrl(s,lam,t,h)
    if debts is not None:
        fv,fz = debts
        payprod(s,t,src,fv)
        s.settle(fv)
    add(s,lam,mu)
    ctrl(s,mu,t,r,neg=True)
    add(s,lam,mu)
    xorprod(s,t,src,dst)
    if debts is not None:
        ctrl(s,mu,t,r,h,neg=True)
        payprod(s,t,src,fz)
        refund(s,fz,dst,r)
        s.settle(fz)
    mt = s.hmr(t)
    refund(s,mt,lam,r,h,plain=True)
    if debts is None:
        refund(s,mt,mu,r,plain=True)
    else:
        refund(s,mt,mu,h)
    s.settle(mt)


def refund(s, debt, x, *bits, plain=False):
    for mid, wordbit in zip(debt, x, strict=True):
        if plain:
            s.pay_z(mid, wordbit)
        for j in bits:
            s.pay_cz(mid, j, wordbit)


def pay_dot(s, target, src, low, powers):
    """Measure a linear combination of shifted inner products. Exact signs."""
    d = s.hmr(target)
    for h in powers:
        for i in range(len(src)-h):
            payprod(s, src[i], low[i+h], d)
    s.settle(d)


def convolve(s, src, low, coeff, transpose):
    """Linear basis [1,X] or quadratic basis [1,1+X,X^2], mod X^m."""
    m = len(src)
    assert m == len(low) and len(coeff) in (2, 3)
    for t, weights in enumerate(table(m+len(coeff)-1)):
        z = [1,t] if len(coeff)==2 else [1,1^t,M.mul(t,t)]
        a, undo = hold(s, src, powrow(t, m))
        if transpose:
            b, done = hold(s, low, weights[:m])
            ag.spread(s, a, b, coeff, z)
        else:
            b, done = hold(s, coeff, z)
            ag.spread(s, a, b, low, weights[:m])
        done()
        undo()


def right(s, digits, E, V, low, flags, q2, q3):
    """Low += E e + V f. Save e and f only as long as needed for one product."""
    a,b,c,d = digits
    p,q,r,h = flags
    alpha,beta = q2
    lam,mu = q3
    # b1=b+(1+p)beta a, b2=b1+alpha a. alpha=0 if p=1.
    times(s, p, beta, a, b)
    v,z = s.alloc(12),s.alloc(12)
    ctrl(s,a,v,p,neg=True)
    ctrl(s,b,v,q,neg=True)
    ctrl(s,d,v,r,h,neg=True)
    ctrl(s,a,z,p)
    ctrl(s,b,z,q,neg=True)
    ctrl(s,d,z,h)
    xorprod(s,alpha,a,b)
    ctrl(s,b,z,q,neg=True)
    convolve(s,E,low,[v,z],False)
    ev,ez = s.hmr(v),s.hmr(z)
    refund(s,ev,a,p,plain=True)
    refund(s,ev,d,r,h,plain=True)
    refund(s,ez,a,p)
    refund(s,ez,b,q,plain=True)
    refund(s,ez,d,h)
    # Repay the remaining b1 terms when b1 reappears below.
    z = s.alloc(12)
    ctrl(s,c,z,h)
    mix(s,r,mu,lam,d,c)
    ctrl(s,c,z,r,h)
    ctrl(s,d,z,h)
    v = s.alloc(12)
    ctrl(s,c,v,h)
    add(s,c,z)
    xorprod(s,lam,d,c)
    add(s,c,z)
    ctrl(s,c,v,h)
    add(s,v,c)
    add(s,v,z)
    ctrl(s,b,v,q)
    xorprod(s,alpha,a,b)
    for debt in (ev,ez):
        refund(s,debt,b,q,plain=True)
        s.settle(debt)
    ctrl(s,b,v,q)
    ctrl(s,b,z,q)
    ctrl(s,b,c,q)
    ctrl(s,a,c,p,neg=True)
    add(s,d,c)
    # c=c_orig+(1+p)a+q b1+d+(1+r)mu d+(1+r+h)lam d
    # z=r c_orig+q b1+h d+h(1+r)mu d+(1+r+h)lam d, v=q alpha a+h lam d
    convolve(s,V,low,[c,z,v],False)
    fv,fz = s.hmr(v),s.hmr(z)
    t,close = mask(s,q,alpha)
    payprod(s,t,a,fv)
    close()
    refund(s,fz,b,q)
    refund(s,fz,d,h)
    ctrl(s,b,c,q)
    ctrl(s,a,c,p,neg=True)
    add(s,d,c)
    end_mix(s,r,h,mu,lam,d,c,(fv,fz))
    times(s,p,beta,a,b)


def adjoint(s, digits, E, V, low, flags, q2, q3):
    """Field transpose. Precondition c in the dual coordinates, restore by L^T."""
    a,b,c,d = digits
    p,q,r,h = flags
    alpha,beta = q2
    lam,mu = q3
    times(s,p,beta,b,a)
    end_mix(s,r,h,mu,lam,c,d)
    add(s,c,d)
    ctrl(s,c,a,p,neg=True)
    ctrl(s,c,b,q)
    v,z = s.alloc(12),s.alloc(12)
    convolve(s,V,low,[c,z,v],True)
    add(s,c,d)
    ctrl(s,c,a,p,neg=True)
    ctrl(s,c,b,q)
    ctrl(s,z,b,q)
    ctrl(s,v,b,q)
    xorprod(s,alpha,b,a)
    ctrl(s,v,b,q)
    add(s,z,v)
    add(s,c,v)
    ctrl(s,v,c,h)
    add(s,z,c)
    xorprod(s,lam,c,d)
    add(s,z,c)
    ctrl(s,v,c,h)
    # c is unchanged by the five previous shears. Recover the bare dot.
    add(s,c,v)
    add(s,z,v)
    pay_dot(s,v,V,low,[2])
    ctrl(s,z,d,h)
    ctrl(s,z,c,r,h)
    mix(s,r,mu,lam,c,d)
    ctrl(s,z,c,h)
    pay_dot(s,z,V,low,[0,1])
    v,z = s.alloc(12),s.alloc(12)
    convolve(s,E,low,[v,z],True)
    ctrl(s,z,b,q,neg=True)
    xorprod(s,alpha,b,a)
    ctrl(s,z,d,h)
    ctrl(s,z,b,q,neg=True)
    ctrl(s,z,a,p)
    ctrl(s,v,d,r,h,neg=True)
    ctrl(s,v,b,q,neg=True)
    ctrl(s,v,a,p,neg=True)
    pay_dot(s,z,E,low,[1])
    pay_dot(s,v,E,low,[0])
    times(s,p,beta,b,a)

def group(s, rows, a, c, q2, q3, flags, transpose):
    # At clock three's cut, a carries [alpha3,beta3,T_m,B3_{m-1},...].
    # c holds B4's top two words with C3 still undisturbed below degree m.
    m = len(c)-2
    U,V = a[3:][::-1],c[2:][::-1]
    assert len(U)==len(V)==m
    for u,v in zip(U,V,strict=True):
        add(s,v,u)
    for row in rows:
        (adjoint if transpose else right)(s,row[m:m+4][::-1],U,V,row[:m],flags,q2,q3)
    for u,v in zip(U,V,strict=True):
        add(s,v,u)


def head_payload(s, c, rows, j, m, inv, up, rev):
    e = len(c)-1
    if not up:
        for row in rows:
            scale(s,c[0],inv,row[e],not rev)
    for i in range(1,e-m+1):
        # Both RHS use exactly the same selected denominator word.
        x,done = shift.selected(s,j,c[i],c[i+1])
        for row in rows:
            hi,lo = row[e],row[e-i]
            if up!=rev:
                hi,lo = lo,hi
            xorprod(s,x,hi,lo)
        done()
    if up:
        for row in rows:
            scale(s,c[0],inv,row[e],not rev)


def feedback(s, mark, prev, j, a):
    """The copied lead divides to 1 precisely after an active shift."""
    if not mark or prev is None:
        return
    b = s.alloc(1)
    s.x(j)
    s.ccx(prev,j,b)
    s.x(j)
    s.cx(b,a[0][0])
    debt = s.hmr(b)
    s.pay_z(debt[0],prev)
    s.pay_cz(debt[0],prev,j)
    s.settle(debt)


def head_den(s, a, c, j, inv, up, delayed, t, carry):
    n = len(c)-1
    dst = a[2:][::-1]
    def outer():
        if not delayed and n>=2:
            shift.fan(s,j,a[0],dst,shift.high_weights(n,n+1))
            shift.fan(s,None,a[1],dst,shift.high_weights(n,n))
    def inner():
        if not delayed and n>=2:
            s.x(j)
            shift.fan(s,j,a[1],dst,shift.high_weights(n,n))
            s.x(j)
    # The last beta has no tail and no following diagonal off-diagonal.
    # Leave this independent word untouched in both traversals.
    if up:
        if n or not carry:
            scale(s,c[0],inv,a[1],False)
        inner()
    else:
        outer()
        scale(s,c[0],inv,a[0],True)
        feedback(s,carry,t,j,a)
    if n>=2:
        u,done = shift.selected(s,j,c[1],c[2])
        xorprod(s,a[0],u,a[1])
        done()
    elif n==1:
        xorprod(s,a[0],c[1],a[1])
    if up:
        feedback(s,carry,t,j,a)
        scale(s,c[0],inv,a[0],False)
        outer()
    else:
        inner()
        if n or not carry:
            scale(s,c[0],inv,a[1],True)


def end_step(s,a,c,prev,j,t,up,carry):
    if not carry:
        shift.last(s,a,c,prev,j,t,up,False)
        return
    if N-len(c)>=shift.HOLD:
        cswap(s,t,a[0],prev[0])
    if len(c)==2 and not up:
        cadd(s,j,c[0],c[1])
    for u,v in zip(c[1:],a[2:],strict=True):
        if up:
            cadd(s,j,u,v)
        add(s,v,u)
        if not up:
            cadd(s,j,u,v)
    if len(c)==2 and up:
        cadd(s,j,c[0],c[1])


def separate_payload(s,c,rows,j,inv,up,rev):
    m = len(c)-1
    for row in rows:
        h = row[m]
        def correction():
            if m>=2:
                shift.fan(s,j,h,row[:m],shift.high_weights(m,m),up!=rev)
        if not up:
            correction()
            scale(s,c[0],inv,h,not rev)
        if m>=2:
            shift.shifted_rhs(s,j,c[1:][::-1],row[:m],h,up!=rev)
        elif m==1:
            if up!=rev:
                xorprod(s,c[1],row[0],h)
            else:
                xorprod(s,c[1],h,row[0])
        if up:
            scale(s,c[0],inv,h,not rev)
            correction()


def head_end(s, a, c, j, up, carry):
    """Update just degree m of T3, U3 and V3, with optional lead recovery."""
    def shear():
        if up:
            cadd(s,j,c[1],a[2])
        add(s,a[2],c[1])
        if not up:
            cadd(s,j,c[1],a[2])
    if up:
        shear()
    for i in (1,2):
        u,done = shift.selected(s,j,c[i],c[i+1])
        xorprod(s,a[i&1],u,a[2])
        done()
    if not carry:
        cadd(s,j,c[1],c[0])
    if not up:
        shear()


def stage(s, step, rows, m, j, t, delayed, up, rev, price, carry):
    a,c,prev = step
    assert m is None or len(c) >= m+2
    def tail():
        if delayed:
            bill(s,price,'lag_head',head_end,a,c,j,up,carry)
        else:
            if up:
                bill(s,price,'out_control',end_step,a,c,prev,j,t,True,carry)
            bill(s,price,'den_tail',shift.short_tail,a,c,j,t,False)
            if not up:
                bill(s,price,'out_control',end_step,a,c,prev,j,t,False,carry)
    if up:
        tail()
    u = make(s,c[0],False)
    if up:
        bill(s,price,'den_head',head_den,a,c,j,u,True,delayed,t,carry)
    if m is None:
        bill(s,price,'payload',separate_payload,c,rows,j,u,up,rev)
    else:
        bill(s,price,'head_payload',head_payload,c,rows,j,m,u,up,rev)
    if not up:
        bill(s,price,'den_head',head_den,a,c,j,u,False,delayed,t,carry)
    clear(s,c[0],u,False)
    price['reciprocal'] += 102
    if not up:
        tail()


def finish_low(s, a, c, j, up):
    """Only clock three. T3 += [0,m) Q3 L_r C3, then the ordinary shear."""
    dst,src = a[3:][::-1],c[2:][::-1]
    m = len(dst)
    def shear():
        for u,v in zip(src,dst,strict=True):
            if up:
                cadd(s,j,u,v)
            add(s,v,u)
            if not up:
                cadd(s,j,u,v)
    if up:
        shear()
    alpha,beta = a[:2]
    p,end = mask(s,j,beta)
    t,done = mask(s,j,alpha)
    add(s,p,beta)
    add(s,t,alpha)
    add(s,p,alpha)
    for r,w in enumerate(table(m+2)):
        x,close = hold(s,src,powrow(r,m))
        z,unpick = hold(s,[beta,alpha,t],[1,r,M.mul(r,r)])
        ag.spread(s,x,z,dst,w[:m])
        unpick()
        close()
    add(s,p,alpha)
    add(s,t,alpha)
    add(s,p,beta)
    done()
    end()
    if not up:
        shear()


def last_front(s, step, j, up, z):
    # If h=1 then either clock three was not a double (r=0), or both
    # clocks were stops. Thus T_{m-1} with L_r=1 is enough for all uses
    # of the unmade next word, which are guarded by h in shift.front.
    a,c,_ = step
    proxy = s.alloc(12)
    add(s,a[3],proxy)
    xorprod(s,a[1],c[2],proxy)
    xorprod(s,a[0],c[3],proxy)
    shift.front(s,c,[a[2],proxy]+a[4:],j,up,z)
    debt = s.hmr(proxy)
    refund(s,debt,a[3],plain=True)
    payprod(s,a[1],c[2],debt)
    payprod(s,a[0],c[3],debt)
    s.settle(debt)


def fourth(s, steps, rows, flags, up, rev, price, carry):
    a,c,_ = steps[2]
    u,v,pr = steps[3]
    assert u == c and v == a[2:]
    def den():
        stage(s,steps[3],[],None,flags[3],flags[2],False,up,rev,price,carry)
    def digit():
        iv = make(s,v[0],False)
        bill(s,price,'head_payload',head_payload,v,rows,flags[3],len(v)-1,iv,up,rev)
        clear(s,v[0],iv,False)
        price['lag_reciprocal'] += 102
    if up:
        den()
        bill(s,price,'lag_tail',finish_low,a,c,flags[2],True)
    else:
        digit()
    bill(s,price,'woven_payload',group,rows,a,c,steps[1][0][:2],a[:2],flags,up!=rev)
    if up:
        digit()
    else:
        bill(s,price,'lag_tail',finish_low,a,c,flags[2],False)
        den()


def core(s,w,reverse,blocks,carry=True):
    """The retained tags, stop debts and diagonal have shift's original ABI."""
    assert all(0<=start and start+4<=shift.HOLD for start in blocks)
    starts = {i:beg for beg in blocks for i in range(beg,beg+4)}
    assert len(starts)==4*len(blocks)
    old = s.hmr_targets.copy(),s.hmr_paid.copy()
    price = Counter()
    begin = s.t_count()
    rows = [w[36:70:2],w[37:70:2]]
    steps = base.arrange(w)
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],False)
    held,debts = [],{}
    t = None

    def front(i,j,z,up):
        a,c,_ = steps[i]
        if i in starts and i-starts[i]==3:
            bill(s,price,'lag_front',last_front,steps[i-1],j,up,z)
        else:
            bill(s,price,'in_control',shift.front,a,c,j,up,z)

    def visit(i,j,t,up):
        if i not in starts:
            stage(s,steps[i],rows,None,j,t,False,up,reverse,price,carry)
            return
        start = starts[i]
        if i-start==3:
            flags = held[start:start+3]+[j]
            fourth(s,steps[start:start+4],rows,flags,up,reverse,price,carry)
        else:
            stage(s,steps[i],rows,N-start-4,j,t,i-start==2,up,reverse,price,carry)

    for i in range(N):
        j,z = s.alloc(1),s.alloc(1)
        front(i,j,z,False)
        debts[i] = dict(stop=s.hmr(z))
        visit(i,j,t,False)
        if i<shift.HOLD:
            held.append(j)
        if i>shift.HOLD:
            debts[i]['tag'] = s.hmr(t)
        t = j
    bill(s,price,'in_control',zero,steps[-1][0][0],t)
    s.release(t)
    shift.diagonal(s,steps,rows,reverse,price,False,held)
    j = s.alloc(1)
    bill(s,price,'in_control',zero,steps[-1][0][0],j)
    z = s.alloc(1)
    s.cx(j,z)
    for i in range(N-1,-1,-1):
        note = debts.pop(i)
        if i>shift.HOLD:
            t = s.alloc(1)
            bill(s,price,'in_control',zero,steps[i][2][0],t)
            base.settle_mask(s,note.pop('tag'),[t])
        else:
            t = held[i-1] if i>0 else None
        base.settle_mask(s,note.pop('stop'),[z])
        assert not note
        visit(i,j,t,True)
        prev = None
        if i:
            prev = s.alloc(1)
            bill(s,price,'in_control',lambda s:s.ccx(t,j,prev))
        front(i,j,z,True)
        j,z = t,prev
    assert not debts and s.live==852
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],True)
    assert sum(price.values()) == s.t_count()-begin
    assert old == (s.hmr_targets,s.hmr_paid)
    return dict(price)


def solve_gates(s,w,reverse):
    return core(s,w,reverse,FUSED)


def pattern_certificate(starts):
    # All histories counted independently from histories(); no class labels
    # are used to choose gates. q=2 occupies two clocks even across a cut.
    def enumerate_words(n):
        yield ()
        for gap in (1,2):
            if gap<=n:
                for rest in enumerate_words(n-gap):
                    yield (gap,)+rest
    counts = Counter()
    locals_ = {str(b):Counter() for b in starts}
    for words in enumerate_words(N):
        i = 0
        flags = []
        doubles = set()
        for g in words:
            if g==2:
                doubles.add(i)
                flags.extend('10')
            else:
                flags.append('0')
            i += g
        flags += ['S']*(N-i)
        counts['patterns'] += 1
        counts['double_events'] += len(doubles)
        counts['adjacent_patterns'] += int(any(u+2 in doubles for u in doubles))
        counts['crossing_patterns'] += int(any(b+3 in doubles for b in starts))
        counts['adjacent_at_crossing'] += int(any(
            b+3 in doubles and (b+1 in doubles or b+5 in doubles) for b in starts))
        for b in starts:
            locals_[str(b)][''.join(flags[b:b+4])] += 1
    assert counts['patterns']==6764 and counts['double_events']*3==83778
    assert counts['adjacent_at_crossing']>0
    return dict(counts=counts, windows=locals_, columns_per_pattern=3,
                alphabet='1 first half, 0 ordinary or second half, S monomial stop')


def identity():
    # A GF(2) coefficient basis suffices for the identities in the
    # independent monomials a,b,c,d, a*alpha,a*beta,d*lambda,d*mu.
    # X is the bit shift. No random field samples or low truncation.
    from itertools import product
    count = 0
    degree = Counter()
    for p,q,r,h in product((0,1), repeat=4):
        if p*q or q*r or r*h:
            continue
        def L(flag, poly):
            return poly << flag
        for bit in range(8):
            a,b,c,d,N0,U,K,W = [int(i==bit) for i in range(8)]
            N0 *= 1-p
            K *= 1-q
            # From B3 = E+V, C3=V and C2=(1+q)E+qV, expand P1..P4
            # independently for both formal basis columns.
            direct = []
            for B3,C3 in ((1,0),(1,1)):
                C2 = C3 ^ ((1-q)*B3)
                # a C1 = a C2 + (1+p) a B2, B2=B3+C2+Q2 L_q C2
                aC1 = a*C2 ^ ((1-p)*(a*(B3^C2) ^ L(q, C2*(U^(N0<<1)))))
                dC4 = (1-r)*(d*B3 ^ C3*(W^(K<<1))) ^ r*d*C3
                direct.append(L(p,aC1) ^ L(q,b*C2) ^ L(r,c*C3) ^ L(h,dC4))
            b1 = b ^ (1-p)*U
            e0 = (1-p)*a ^ (1-q)*b1 ^ (1-r-h)*d
            e1 = p*a ^ (1-q)*N0 ^ h*d
            cc = c ^ (1-p)*a ^ q*b1 ^ d ^ (1-r)*W ^ (1-r-h)*K
            z = r*c ^ q*b1 ^ h*d ^ h*(1-r)*W ^ (1-r-h)*K
            v = q*N0 ^ h*K
            got = [e0^(e1<<1),cc^z^(z<<1)^(v<<2)]
            assert got==direct
            degree['E'+str(max(0,got[0].bit_length()-1))]+=1
            degree['V'+str(max(0,got[1].bit_length()-1))]+=1
            count += 1
    assert count==64 and degree['V2']>0
    return dict(active_flags=8, monomials=8, polynomial_pairs=count,
                degrees=degree, full_polynomial_failures=0)


def write(name,obj):
    assert name in ('receipt.json','handoff.json')
    (HERE/name).write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,
                          indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')


def matched(x,y,key):
    ref = REF['programs']['shear'][key]
    assert len(x)==ref['rows']
    assert base.sha(x)==ref['input_sha'] and base.sha(y)==ref['output_sha']
    rec = base.gate_test(x,y,solve_gates)
    for k in ('rows','input_sha','output_sha'):
        assert rec[k]==ref[k]
    assert rec['failed_values']==rec['failed_phases']==rec['unclean_scratch']==0
    assert rec['forward_T']==rec['return_T']<ref['forward_T']==60868
    assert rec['forward_ledger']==rec['return_ledger']
    assert rec['peak_Q']<=889
    assert rec['sign_lane_pairs']==len(x)*(rec['HMR_forward']+rec['HMR_return'])
    return rec


def account(phy):
    """Fixed algebraic price, checked against the exact first-block ledger."""
    def block(m):
        # Four independently shifted tails, two rows, two traversals one way.
        before = 4*((4*m+6)*42+4*42+8*12)
        # Shared coefficient selection for six high interactions.
        high = 2*(2*(4+6)*42+6*12)
        # Direct/transpose use 26/24 controls and seven scalar products
        # on each row besides the m+1 and m+2 interpolation products.
        woven = 2*((2*m+3+7)*42*2 + (26+24)*12)
        # Per traversal: two m taps, two proxy taps, one extra low
        # interpolation point and one more reciprocal. Two selected taps
        # replace two controlled corrections from the original denominator.
        lag = 2*(5*42+102)
        return dict(low_words=m,old_payload_each_way_T=before,
                    head_each_way_T=high,woven_each_way_T=woven,
                    lag_increment_each_way_T=lag,cut_both_T=2*(before-high-woven-lag))
    measured = block(13)
    for way in ('forward','return'):
        p = phy[way+'_ledger']
        b = REF['programs']['shear']['physical'][way+'_ledger']
        assert b['payload']-p['payload']==measured['old_payload_each_way_T']
        assert p['head_payload']==measured['head_each_way_T']
        assert p['woven_payload']==measured['woven_each_way_T']
    feedback = 4*16*(12-1)
    dead_beta = 4*42
    total = phy['forward_T']+phy['return_T']
    assert total + feedback + dead_beta + measured['cut_both_T']==121736
    extra = block(9)
    assert extra['cut_both_T']<0
    return (dict(feedback_cut_both_T=feedback,last_beta_cut_both_T=dead_beta,
                 fusion_cut_both_T=measured['cut_both_T'],first_block=measured),
            dict(second_block_model=extra,
                 if_also_fuse_next_four_both_T=total-extra['cut_both_T'],
                 scope='Price formula for a second block only. That program was not physically tested.'))


def main():
    proof = identity()
    pat = pattern_certificate(FUSED)
    print('IDENTITY',proof,pat,flush=True)
    px,py,h = histories()
    assert h==REF['histories'] and h['stops']==list(range(18)) and len(px)==20292
    syn = matched(px,py,'synthetic')
    del px,py
    x,y,cohorts = base.inputs(False)
    assert json.loads(json.dumps(cohorts))==REF['cohorts']
    assert len(x)==102468 and cohorts['weighted']['linked']==102400
    assert cohorts['weighted']['doubles']==356
    phy = matched(x,y,'physical')
    for key in ('peak_Q','forward_T','return_T','forward_ops','return_ops',
                'HMR_forward','HMR_return','forward_ledger','return_ledger'):
        assert syn[key]==phy[key],key
    price = phy['forward_T']+phy['return_T']
    baseline = REF['programs']['shear']['core_both_T']
    assert baseline==121736 and price<baseline
    local = baseline-price
    derived,extra = account(phy)
    summary = dict(track='max_weave',entry='solve_gates',core_both_T=price,
                   peak_Q=phy['peak_Q'],baseline_both_T=baseline,
                   local_matched_delta_both_T=local,gate_rows=len(x),
                   weighted_gate_rows=102400,weighted_doubles=356,
                   synthetic_rows=h['columns'],
                   sign_lane_pairs=phy['sign_lane_pairs']+syn['sign_lane_pairs'],
                   block_starts_zero_based=list(FUSED),
                   scope='Fixed public DQI dual terminal only. 71 words with unit or double gaps, arbitrary monomial suffix.')
    assert derived['fusion_cut_both_T']>0
    missing = ['610 directed cases with gaps above two',
               'upstream tape, scan and whole-circuit qualification']
    src = {'check.py':digest(Path(__file__)),
           '../../free_width_arch_10/max_shift/receipt.json':digest(R10/'max_shift'/'receipt.json')}
    for name,value in REF['sources_sha256'].items():
        src['../../free_width_arch_10/'+name]=value
    projected = dict(build=False,net_saving=None,new_score=None,missing=missing)
    verified = dict(**summary,physical=phy,synthetic=syn,histories=h,cohorts=cohorts,
                    sources_sha256=src,coverage=pat,identity=proof,
                    local_decomposition=derived,license='Apache-2.0')
    write('receipt.json',dict(VERIFIED=verified,PROJECTED={**projected,**extra}))
    write('handoff.json',dict(**summary,**projected,receipt_sha256=digest(HERE/'receipt.json'),
          run=r'python -I -B ..\guard.py check.py',script_sha256=src['check.py']))
    print('RESULT',summary,derived,flush=True)


if __name__ == '__main__':
    main()

