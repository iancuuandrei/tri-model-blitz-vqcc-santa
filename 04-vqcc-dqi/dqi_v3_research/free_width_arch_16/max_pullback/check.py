# SPDX-License-Identifier: Apache-2.0
"""Public fixed DQI BDD test. Right continuant, reciprocal Wronskian and phase.
Only the supplied R13 simple q tape is quantum input. All witnesses are test-only.
Run from this directory through the R16 guard. No CLI switches or previous mains.
"""
from pathlib import Path
import sys
import hashlib
import json
from functools import cache
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
R13 = LAB / 'free_width_arch_13'
sys.path.insert(0, str(R13 / 'chair'))
import first_column as j                  # R13 split, interpolation, R12 digit arithmetic
import odd as jumps                      # R13 all-odd word API, for the extension test
from terminal_sweep import triangle
from chart import bitpack, ops   # R01 fixed linear maps
from pivot import xorprod, payprod, add
from dense_scan import reference          # R10 independent weighted label replay
from direct import seq as moments

M, g, pt = j.M, j.g, j.pt
mul, I, sq = j.mul, j.I, j.sq
C = 2048
N = 35


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def packed_hash(words):
    return digest(np.ascontiguousarray(words, dtype='<u2').tobytes())


def plane(a):
    return int.from_bytes(np.packbits(a, bitorder='little').tobytes(), 'little')


def wires_hash(s, w):
    h = hashlib.sha256()
    for word in w:
        for i in word:
            h.update(s.v[i].to_bytes((s.n + 7) // 8, 'little'))
    return h.hexdigest()


def obstruction():
    # m=2, d2=1. D=(X+1)(X+1+t), A=1. Every digit a q unit even at t=0.
    t = np.arange(2, 4096, dtype=np.int32)
    tape = np.zeros((70, len(t)), np.int32)
    tape[0] = 1 ^ t ^ C
    tape[1] = 1 ^ t
    tape[2] = 1
    assert (tape[0] ^ tape[1] == C).all()
    d, a = j.synth_word(tape)
    assert not d[:33].any() and not a[:33].any() and not a[34:].any()
    assert (d[35] == 1).all() and (a[33] == 1).all()
    assert np.array_equal(d[34], t) and np.array_equal(d[33], 1 ^ t)
    # P = (1 + ... + T^4093) has t*P+1 = (T^4095+1)/(T+1).
    # Check P on the full domain by an addition chain for geometric sums.
    u = np.zeros_like(t)
    v = np.ones_like(t)
    for bit in bin(4094)[2:]:
        u = mul(u, 1 ^ v)
        v = sq(v)
        if bit == '1':
            u ^= v
            v = mul(v, t)
    assert np.array_equal(u, I[t]) and (mul(t, u) == 1).all()
    # Check the Boolean obstruction. Every completion is inv + a*[t=0] + b*[t=1].
    # Top ANF is a+b. With a=b, every order-11 vector coefficient stays fixed
    # except the mask missing bit zero, which omits [t=1] and changes by a.
    vec = np.arange(4096, dtype=np.int32)
    anf = I[vec].copy()
    anf[0] = 0
    for bit in range(12):
        ids = vec[(vec >> bit) & 1 == 1]
        anf[ids] ^= anf[ids ^ (1 << bit)]
    hi = anf[4095 ^ (1 << np.arange(12))]
    assert anf[4095] == 0 and hi[1:].any()
    # In fact each completion of degree <12 has the last 11 vectors unchanged.
    assert len(set(map(int, hi[1:]))) == 11
    # The physical test uses independent amplitudes obtained from this family.
    roots = np.vstack((np.ones_like(t), 1 ^ t))
    q35 = j.factors()[roots]
    e = I[mul(mul(roots, q35), t)]
    assert np.array_equal(mul(mul(e, roots), q35), np.broadcast_to(u, e.shape))
    raw = moments(roots, e)
    got, ok = j.extraction(raw)
    assert ok.all() and np.array_equal(tape, got)
    return (tape, d, roots, e,
            dict(valid_parameters=len(t), root=1, variable_digit=1, fixed_digit_2=1,
                 lower_bound_max_deg_P_plus_1_deg_Q=4094, sharp_polynomial_degree=4093,
                 min_vector_boolean_degree=11, min_binary_AND_depth=4,
                 inv_order_11_ANF=hi.tolist(), tape_sha256=packed_hash(tape.T),
                 actual_moment_extraction=True, failures=0))


def toggle_idle(s, h, digit, index):
    # The i-th from the end is zero iff h >= i. Binary bit b = XOR for 2^b | i.
    step = N - index
    top = (step & -step).bit_length() - 1
    for k in range(1, top+1):
        s.cx(h[0], h[k])
    j.zero(s, j.both(digit), h[0])
    for k in range(1, top+1):
        s.cx(h[0], h[k])


def greater(s, h, c):
    # Reversible [h>c]. A comparison of the low i+1 bits uses AND or OR.
    bit = next(i for i in range(len(h)) if not c >> i & 1)
    w = h[bit]
    stack = []
    for i in range(bit + 1, len(h)):
        v = s.alloc(1)
        s.ccx(w, h[i], v)
        is_or = not (c >> i & 1)
        if is_or:
            s.cx(w, v)
            s.cx(h[i], v)
        stack.append((v, w, h[i], is_or))
        w = v

    def close():
        for v, a, b, is_or in reversed(stack):
            m = s.hmr(v)
            s.pay_cz(m[0], a, b)
            if is_or:
                s.pay_z(m[0], a)
                s.pay_z(m[0], b)
            s.settle(m)
    return w, close


def right_sweep(s, tape):
    # In the original order, retain the previous PREFIX rather than the suffix.
    # A trailing zero is exactly the same multiplication by M(0).
    h = s.alloc(6)
    one = s.alloc(12)
    s.x(one[0])
    f, p = [one], []
    history = []
    for i in range(N):
        digit = tape[2*i:2*i+2]
        toggle_idle(s, h, digit, i)
        if i:
            out = s.alloc(24)
            y = [out[:12], out[12:]] + p
            j.split(s, y, True)             # q*p
            j.evalmul(s, digit, f, y, False)
            s.swap(out, j.both(digit))
            history.append((i, digit, f, p, s.hmr(out)))
        f, p = digit + p, f
    assert len(f) == 36 and len(p) == 35 and s.live == 858
    assert len(s.hmr_targets) == 34*24
    return f, p, h, (one, history)


def undo_right(s, tape, h, stash):
    one, history = stash
    for i, digit, f, p, debt in reversed(history):
        j.split(s, f)
        unit = f[:2]
        # The previous prefix is divisible by q iff the preceding slot was idle.
        # Its current digit is then 0, so temporarily using 1 divides 0 correctly.
        flag, release = greater(s, h, N - i)
        s.cx(flag, unit[0][0])
        j.split(s, digit + p)
        for row, y in zip(j.adjustment(i), p, strict=True):
            for a, x in zip(row, digit, strict=True):
                if a:
                    j.axpy(s, x, y, a)
        m = j.mul_digit(s, unit, digit, True)
        pt.narrow(s, unit, [(digit, (m[:12], m[12:]), False, True)], False)
        pt.pay(s, debt, j.both(digit))
        s.cx(flag, unit[0][0])
        release()
        j.split(s, f, True)
        j.evalmul(s, digit, f, p, True)
    for i in reversed(range(N)):
        toggle_idle(s, h, tape[2*i:2*i+2], i)
    s.release(h)
    s.x(one[0])
    s.release(one)


def select(s, f, p, h, pad):
    # Both registers have length 36. For even h the companion is X*P,
    # for odd h it is F. The product is always X*F*P.
    for x, y in zip(f, [pad]+p, strict=True):
        for a,b in zip(x,y,strict=True):
            s.cx(a,b)
            s.ccx(h[0], b, a)
            s.cx(a,b)


def add_evaluations(s, a, b, out, omit_zero):
    # Either the low prefix of a*b, or its quotient by Y when (a*b)[0]=0.
    m = len(a)+len(b)-1
    for x in range(int(omit_zero), m):
        v, done = j.hold(s, a, j.powrow(x, len(a)))
        w, release = j.hold(s, b, j.powrow(x, len(b)))
        start = int(omit_zero)
        j.ag.spread(s, v,w,out, j.table(m)[x][start:start+len(out)])
        release()
        done()


def high_in_place(s, r, a, back):
    # R09 triangular schedule with exactly one nonzero scalar diagonal.
    inv = j.make(s, r[-1], False)
    triangle(s, r[-2::-1], a[::-1], 1, back, (r[-1], inv))
    j.clear(s, r[-1], inv, False)


def compressed(s, d, companion, release=None):
    # d=T(X^2)+X*R(X^2), companion=V(X^2)+X*S(X^2).
    # U = R*S + T*V/Y. Preserve V, overwrite S with the upper 18 words.
    t, r = d[::2], d[1::2]
    v, a = companion[::2], companion[1::2]
    assert len(t) == len(r) == len(v) == len(a) == 18
    if release is None:
        low = [s.alloc(12) for _ in range(17)]
        add_evaluations(s, r[:17], a[:17], low, False)
        high_in_place(s, r, a, False)
        u = low+a
        add_evaluations(s, t, v, u[:34], True)
        return u
    u = release
    assert u[17:] == a
    add_evaluations(s, t, v, u[:34], True)
    high_in_place(s, r, a, True)
    for k,row in enumerate(u[:17]):
        # A phase polynomial of the original inputs. No inverse of R mod T.
        m = s.hmr(row)
        for i in range(k+1):
            payprod(s, r[i], a[k-i], m)
        s.settle(m)


def frame(s, f, h, back=False):
    # D0 = X^(h mod 2) q^floor(h/2) D. Convert its q factors to X^2.
    for bit in (range(4, -1, -1) if back else range(5)):
        k = 1 << bit
        coeff = C
        for _ in range(bit):
            coeff = M.mul(coeff, coeff)
        for i in (range(2*k, 36) if back else range(35, 2*k-1, -1)):
            # One masked copy drives both lower terms of q^k.
            t = s.alloc(12)
            for x, v in zip(f[i], t, strict=True):
                s.ccx(h[bit+1], x, v)
            add(s, t, f[i-k])
            j.axpy(s, t, f[i-2*k], coeff)
            m = s.hmr(t)
            for x, z in zip(f[i], m, strict=True):
                s.pay_cz(z, h[bit+1], x)
            s.settle(m)


@cache
def trace3_ops():
    # Binary nondegenerate pairing (u,v) -> Tr_8(u*v).
    def product(a, b):
        r = 0
        for _ in range(3):
            if b & 1:
                r ^= a
            b >>= 1
            a <<= 1
            if a >> 3:
                a ^= g.MOD3
        return r

    def tr(a):
        b = product(a, a)
        c = a ^ b ^ product(b, b)
        assert c in (0, 1)
        return c

    rows = [sum(tr(product(1 << i, 1 << k)) << k for k in range(3)) for i in range(3)]
    return g.cx_ops_for_rows(rows)


def trace_reciprocal(s, z, hit):
    # Phase (-1)^(hit * Tr_4096(1/z)), with inv(0)=0.
    # z=a+b*theta, n=N(z). Relative trace of z^-1 is b/n.
    # b=u+v*eta, n=c+d*eta. Relative trace of b/n is (u*d+v*c)/N(n).
    start = s.t_count()
    pt.tower(s, z)
    b = z[6:]
    n = pt.subnorm(s, z)
    pt.tower(s, n)
    pt.tower(s, b)
    norm = pt.subnorm(s, n)
    inv = s.alloc(3)
    add(s, norm, inv)
    g.emit_inv3_inplace(s, inv)
    w = s.alloc(3)
    pairs = ((b[:3], n[3:]), (b[3:], n[:3]))
    for x, y in pairs:
        xorprod(s, x, y, w)
    matrix = trace3_ops()
    s.apply_linear(w, matrix)
    for x, y in zip(w, inv, strict=True):
        t = s.alloc(1)
        s.ccx(x, y, t)
        s.cz(hit, t)
        m = s.hmr(t)
        s.pay_cz(m[0], x, y)
        s.settle(m)
    s.apply_linear(w, matrix[::-1])
    mw = s.hmr(w)
    for x, y in pairs:
        payprod(s, x, y, mw)
    s.settle(mw)
    pt.pay_inv3(s, norm, s.hmr(inv))
    pt.subnorm(s, n, s.hmr(norm))
    pt.tower(s, b, True)
    pt.tower(s, n, True)
    pt.subnorm(s, z, s.hmr(n))
    pt.tower(s, z, True)
    assert s.t_count()-start == 39, s.t_count()-start


def scalar_test():
    x = np.arange(4096, dtype=np.int32)
    z = np.tile(x, 2)
    hit = np.repeat(np.arange(2, dtype=np.int32), len(x))
    s = g.ExactGateSim(bitpack(z)+[plane(hit)], len(z), 40, 13)
    initial = s.v.copy()
    trace_reciprocal(s, list(range(12)), 12)
    _, tr = j.trace_masks()
    goal = tr[I[z]] & hit
    goal[z == 0] = 0
    assert s.phase == plane(goal) and s.v == initial
    s.check_clean()
    assert s.hmr_checked_lanes == s.next_mid*len(z)
    return dict(rows=len(z), T=s.t_count(), ancilla_Q=s.peak-13, HMR=s.next_mid,
                ops=dict(s.ops), sign_lane_pairs=s.hmr_checked_lanes, errors=0)


def horner(coef, x):
    acc = np.zeros_like(x + coef[-1])
    for c in coef[::-1]:
        acc = mul(acc, x) ^ c
    return acc


def recover_moments(lanes, x, e, size):
    out = np.zeros((70, size), np.int32)
    y = e
    for row in out:
        y = mul(x, y)
        np.bitwise_xor.at(row, lanes, y)
    return out


def small_labels():
    # The R09 columns are *test oracle only*. Keep exactly the R13 simple lanes.
    data = j.data6()
    raw = np.vstack([data[j.COHORTS[name]][:, :70]
                     for name in ('historical', 'directed')]).T.astype(np.int32)
    tape, ok = j.extraction(raw)
    assert ok[:14].all() and int(ok.sum()) == 544
    rows, _ = j.dw.data()
    d, k = (rows[:678, sl][ok].T.astype(np.int32) for sl in (slice(36), slice(71, 106)))
    xs, ls, es = [], [], []
    for lo in range(1, 4096, 96):
        z = np.arange(lo, min(lo+96, 4096), dtype=np.int32)[:, None]
        at, ids = np.nonzero(horner(d, z) == 0)
        x = z[at, 0]
        amp = mul(I[x], horner(k[:, ids], x))
        assert amp.all()
        xs.append(x)
        ls.append(ids)
        es.append(amp)
    x, lanes, e = map(np.concatenate, (xs, ls, es))
    assert np.array_equal(recover_moments(lanes, x, e, 544), raw[:, ok])
    assert len(x) == 440 + 11747
    return x, lanes, e, tape[:, ok], raw[:, ~ok]


def label_table(extra):
    x, lanes, e, t, exceptional = small_labels()
    # Regenerates the weighted labels and values from seed, rechecks all 70
    # moments. No denominator, W, A or K is used for the weighted reference.
    cells, count, n, witness = reference(False)
    assert n == 102400 and int(count.sum()) == 3178965
    x2, val2 = extra
    idx2 = np.arange(x2.shape[1], dtype=np.int32)
    x = np.concatenate((x, x2[0], x2[1]))
    lanes = np.concatenate((lanes, 544+n+idx2, 544+n+idx2))
    e = np.concatenate((e, val2[0], val2[1]))
    values = (lanes << 12) | e
    order = np.argsort(x, kind='stable')
    values = values[order].astype(np.uint32)
    ends = np.cumsum(np.bincount(x, minlength=4096))
    assert ends[0] == 0
    return (cells, count, values, ends), t, exceptional, witness


def independent_u(a):
    # Word-only witness, no gates see this. Evaluate the full odd product directly.
    f = j.br.unit(a.shape[1])
    p = j.br.blank(0, a.shape[1])
    for i in range(35):
        y = j.br.timesq(p)
        y[:-1] ^= mul(f, a[2*i])
        y[1:] ^= mul(f, a[2*i+1])
        f, p = y, f
    return j.br.prod(f,p)[1::2]


def bit_input(t2, d2, small):
    # Read-only fixture, in slices. Only the first 70 words enter the circuit.
    # D* and h are retained outside as independent assertions, never gate inputs.
    path = R13/'tmp'/'placed.bin'
    info = j.read(R13/'receipts'/'placed.json')['VERIFIED']
    sha = j.digest(path)
    assert sha == info['fixture']
    data = np.memmap(path, mode='r', dtype='<u2', shape=(102944, 180))
    assert np.array_equal(data[:544, :70].T, small)
    inputs, want, hbits = [0]*840, [0]*432, [0]*6
    want_u = [0]*420
    pol = hashlib.sha256()
    usha = hashlib.sha256()
    tape_digest = hashlib.sha256()
    n = 0
    degree_hist = np.zeros(36, np.int64)
    def append(a, d):
        nonlocal n
        h = j.first(d)
        assert d[-1].all() and (h <= 35).all()
        live = a[::2] | a[1::2]
        assert np.array_equal(live != 0, np.arange(35)[:, None] < 35-h)
        degree_hist[:] += np.bincount(35-h, minlength=36)
        u = independent_u(a.astype(np.int32))
        usha.update(np.ascontiguousarray(u.T, dtype='<u2').tobytes())
        for group, block in ((inputs, j.pack(a)), (want, j.pack(d)), (want_u, j.pack(u)), (hbits, bitpack(h)[:6])):
            for i, v in enumerate(block):
                group[i] |= v << n
        tape_digest.update(np.ascontiguousarray(a.T, dtype='<u2').tobytes())
        pol.update(np.ascontiguousarray(d.T, dtype='<u2').tobytes())
        n += a.shape[1]
    for lo in range(0, len(data), 4096):
        block = data[lo:lo+4096, :106].copy().T
        append(block[:70], block[70:])
    append(t2, d2)
    assert n == 107038
    return inputs, want, want_u, hbits, n, dict(fixture_sha256=sha, tape_sha256=tape_digest.hexdigest(), U_sha256=usha.hexdigest(),
                                        D_star_sha256=pol.hexdigest(), degrees=degree_hist.tolist())


def selector(s, reg):
    for w in reg:
        s.x(w)
    left = reg[0]
    stack = []
    for b in reg[1:]:
        c = s.alloc(1)
        s.ccx(left, b, c)
        stack.append((left, b, c))
        left = c
    def release():
        for a, b, c in reversed(stack):
            m = s.hmr(c)
            s.pay_cz(m[0], a, b)
            s.settle(m)
        for w in reg:
            s.x(w)
    return left, release


def read_selected(s, reg, ids):
    # Test-only decoding on reference support. Arithmetic is entirely in the gates.
    size = (s.n+7)//8
    packed = b''.join(s.v[w].to_bytes(size, 'little') for w in reg)
    bits = np.frombuffer(packed, np.uint8).reshape(12, size)
    column = (bits[:, ids >> 3] >> (ids & 7)) & 1
    return np.bitwise_xor.reduce(column.astype(np.int32) << np.arange(12, dtype=np.int32)[:, None], axis=0)


def scan(s, d, w, oracle):
    cells, count, extra, ends = oracle
    n = s.n
    trmask, tr = j.trace_masks()
    # Public permutation covers each nonzero linear functional exactly once.
    # A zero functional can unconditionally omit its phase. No lane-dependent gates.
    seed = 0x160D91
    masks = np.random.default_rng(seed).permutation(np.arange(1,4096, dtype=np.int32))
    assert np.unique(trmask[masks]).size == 4095 and trmask[masks].all()
    # Move the constant wire from evaluation at y to evaluation at x.
    # This linear update halves the number of dense evaluations, then x=0
    # restores both constant coefficients at the end of the scan.
    def advance(y, x):
        for row, u, v in ((d, y, x), (w, M.mul(y,y), M.mul(x,x))):
            a = j.powrow(u, len(row))
            b = j.powrow(v, len(row))
            for i in range(1,len(row)):
                j.axpy(s, row[i], row[0], a[i]^b[i])
    u = w[0]
    goal = np.zeros(n, dtype=np.uint8)
    flag = np.zeros_like(goal)
    counts = np.zeros(4, np.int64)
    signature = hashlib.sha256()
    begin = s.t_count()
    pending = s.hmr_targets.copy(), s.hmr_paid.copy()
    assert s.phase == 0
    for x in range(1, 4096):
        q = M.mul(x, x) ^ x ^ C
        xq = M.mul(x, q)
        lam = int(masks[x-1])
        factor = M.div(xq, lam)
        advance(x-1, x)
        sel, close_sel = selector(s, d[0])
        # Read the expected labels only after both evaluations. The program
        # consumes just public constants, the tape-derived state and the selector.
        tags = np.concatenate((cells[x, :count[x]] + (544 << 12), extra[ends[x-1]:ends[x]]))
        ids = (tags >> 12).astype(np.int32)
        errors = (tags & 4095).astype(np.int32)
        assert np.unique(ids).size == len(ids) and errors.all()
        flag[ids] = 1
        assert s.v[sel] == plane(flag), (x, 'support')
        U = read_selected(s, u, ids)
        assert U.all() and (mul(mul(xq, errors), U) == 1).all(), (x, 'value')
        # Independent actual amplitude and twisted value on every root.
        recovered = I[mul(xq, U)]
        assert np.array_equal(recovered, errors)
        K = mul(j.factor(x), mul(x, recovered))
        assert np.array_equal(mul(K, U), np.full(len(ids), M.div(j.factor(x), q)))
        signature.update(np.asarray([x, len(ids)], dtype='<u4').tobytes())
        signature.update(np.ascontiguousarray(tags, dtype='<u4').tobytes())
        signature.update(np.ascontiguousarray(K, dtype='<u2').tobytes())
        counts += np.bincount(np.searchsorted([14, 544, 102944], ids, side='right'), minlength=4)
        start_phase = s.phase
        rotation = ops(factor)
        s.apply_linear(u, rotation)
        trace_reciprocal(s, u, sel)
        s.apply_linear(u, rotation[::-1])
        close_sel()
        flag[ids] = tr[mul(lam, errors)]
        assert (start_phase ^ s.phase) == plane(flag), (x, 'phase')
        goal[ids] ^= flag[ids]
        flag[ids] = 0
        if x % 1024 == 0:
            print('SCAN', x, int(counts.sum()), flush=True)
    advance(4095, 0)
    assert counts.tolist() == [440, 11747, 3178965, 8188]
    assert (s.hmr_targets, s.hmr_paid) == pending and s.phase == plane(goal)
    assert s.t_count()-begin == 4095*(11+39)
    return dict(nonzero_points=4095, selector_lane_pairs=4095*n,
                independent_phase_lane_pairs=4095*n, root_incidents=int(counts.sum()),
                verified_root_payload_bits=12*int(counts.sum()),
                incidence_by_cohort=counts.tolist(), support_and_K_sha256=signature.hexdigest(),
                phase_negative=int(goal.sum()), phase_sha256=digest(np.packbits(goal,bitorder='little').tobytes()),
                public_seed=seed, mask_sha256=packed_hash(masks), distinct_nonzero_masks=4095,
                failures=0)


def gates(prepared, oracle):
    inputs, expected, expected_u, hbits, n, pin = prepared
    s = g.ExactGateSim(inputs[:], n, 300, 840)
    initial = s.v.copy()
    regs = [list(range(12*i,12*(i+1))) for i in range(70)]
    ledger = {}
    def charge(name, fn, *args):
        t, m, ops0 = s.t_count(), s.next_mid, s.ops.copy()
        value = fn(*args)
        ledger[name] = dict(T=s.t_count()-t, HMR=s.next_mid-m, end_live_Q=s.live,
                            pending_HMR=len(s.hmr_targets), ops=dict(s.ops-ops0))
        return value
    f,p,h,stash = charge('right_sweep', right_sweep, s, regs)
    assert [s.v[i] for i in h] == hbits
    pad = s.alloc(12)
    companion = [pad]+p
    charge('choose_locator', select, s,f,p,h,pad)
    w = charge('compressed_product', compressed, s,f,companion)
    charge('D_star', frame, s,f,h)
    assert [s.v[i] for word in f for i in word] == expected
    assert [s.v[i] for word in w for i in word] == expected_u
    physical = f + companion[::2] + w + [h]
    assert len({i for word in physical for i in word}) == s.live
    cut = wires_hash(s, physical)
    assert len(s.hmr_targets) == 816 and s.live == 1074
    print('CUT',n, s.t_count(), s.live, s.peak, flush=True)
    stats = charge('phase', scan, s, f,w,oracle)
    assert cut == wires_hash(s, physical)
    phase = s.phase
    charge('undo_D_star', frame, s,f,h,True)
    charge('undo_compressed_product', compressed, s,f,companion,w)
    charge('undo_choose_locator', select, s,f,p,h,pad)
    s.release(pad)
    charge('undo_right_sweep', undo_right, s, regs,h,stash)
    assert s.phase == phase and s.v == initial and s.live == 840
    s.check_clean()
    assert not s.hmr_targets and not s.hmr_paid
    assert s.hmr_checked_lanes == n*s.next_mid
    assert s.t_count() == sum(p['T'] for p in ledger.values())
    return dict(rows=n, total_T=s.t_count(), peak_Q=s.peak, operations=dict(s.ops),
                cost_unit='CCX + CCZ in the isolated simulator', ledger=ledger,
                HMR=s.next_mid, sign_lane_pairs=s.hmr_checked_lanes,
                pending_HMR_at_scan=816, final_pending_HMR=0, failed_reversals=0,
                initial_live_Q=840, final_live_Q=s.live, unclean_ancilla=0, cut_sha256=cut,
                reference=pin, scan=stats)


def all_right(tape):
    # Word-only generalization to M(d,e). No initial lengths are supplied.
    ends, m = jumps.marks(tape)
    f = j.br.blank(36, len(m))
    p = j.br.blank(35, len(m))
    f[0] = 1
    for end in range(35):
        ends[end, m <= end] = 1             # one M(0) per trailing zero
        for size, ids in j.groups(ends[end]):
            if not size:
                continue
            e = size - 1
            r = end - 2*e
            d = jumps.decode(tape[2*(end-e):2*(end+1), ids])
            a, b = f[:r+1,ids], p[:r,ids]
            f[:end+2,ids] = j.br.prod(a,d) ^ j.br.timesq(b,e+1)
            p[:end+1,ids] = j.br.timesq(a,e)
    return f,p


def read_right(f,p):
    # Inverse exclusively from (F,P). First remove M(0) until F is a q unit.
    f,p = f.copy(),p.copy()
    ids = np.arange(f.shape[1])
    h = np.zeros(len(ids),np.int32)
    for r in range(35,0,-1):
        split = j.br.splitq(f[:r+1,ids])
        inactive = ~split[:2].any(axis=0)
        ids = ids[inactive]
        if not len(ids):
            break
        h[ids] += 1
        f[:r,ids] = p[:r,ids]
        p[:r-1,ids] = split[2:,inactive]
    d = np.zeros_like(f)
    c = np.zeros_like(p)
    for k,ids in j.groups(h):
        d[k:,ids] = f[:36-k,ids]
        c[k:,ids] = p[:35-k,ids]
    # The R13 stripper now peels the active blocks, last one first.
    rev,m = jumps.strip(d,c)
    assert (h+m==35).all()
    ends, lengths = jumps.marks(rev)
    assert np.array_equal(m,lengths)
    result = np.zeros_like(rev)
    for i in range(35):
        for size,ids in j.groups(ends[i]):
            if size:
                width = 2*size - 1
                pos = (2*(m[ids]-i-1))[None,:] + np.arange(2*width)[:,None]
                result[pos,ids] = rev[2*(i+1-width):2*(i+1),ids]
    return result, d


def odd_test(exceptional):
    cases = j.read(R13/'receipts'/'distribution.json')['VERIFIED']['examples']
    fresh = np.hstack([moments(np.array(c['roots'],np.int32)[:,None],
                               np.array(c['amplitudes'],np.int32)[:,None]) for c in cases])
    synthetic = jumps.special().T
    raw = np.hstack((exceptional,fresh,synthetic))
    assert raw.shape == (70,788)
    tape,hist,m = jumps.all_digits(raw)
    assert set(hist) == set(range(1,36,2))
    f,p = all_right(tape)
    restored,d = read_right(f,p)
    assert np.array_equal(tape,restored)
    dn,a,m2 = jumps.reverse_order(restored)
    assert np.array_equal(m,m2) and np.array_equal(dn,d)
    assert np.array_equal(j.recover(dn,a),raw)
    u = j.br.prod(f,p)[1::2]
    xs,ls = [],[]
    for lo in range(1,4096,96):
        z = np.arange(lo,min(lo+96,4096),dtype=np.int32)[:,None]
        at,ids = np.nonzero(horner(d,z)==0)
        xs.append(z[at,0])
        ls.append(ids)
    x,ids = np.concatenate(xs),np.concatenate(ls)
    assert np.array_equal(np.bincount(ids,minlength=len(m)),m)
    y = horner(u[:,ids],sq(x))
    deriv = horner(d[1::2,ids],sq(x))
    q = sq(x)^x^C
    assert y.all() and deriv.all()
    assert np.array_equal(mul(y,horner(a[:,ids],x)),mul(deriv,mul(j.factors()[x],I[q])))
    e = I[mul(mul(x,q),y)]
    assert np.array_equal(recover_moments(ids,x,e,len(m)),raw)
    return dict(level='words only, not charged', directed=134, fresh=6, synthetic=648,
                roots=len(ids), block_histogram={str(k):int(hist[k]) for k in sorted(hist)},
                input_sha256=packed_hash(raw.T), tape_sha256=packed_hash(tape.T),
                recovered_tape_sha256=packed_hash(restored.T), failures=0)


def save(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False, sort_keys=True)+'\n', encoding='utf-8')


def main():
    scalar = scalar_test()
    t,d,x,e,ob = obstruction()
    print('SCALAR',scalar,'OBSTRUCTION',ob, flush=True)
    oracle, small, exceptional, witness = label_table((x,e))
    odd = odd_test(exceptional)
    print('ODD',odd, flush=True)
    prepared = bit_input(t,d,small)
    print('INPUT',prepared[-1],witness, flush=True)
    r = gates(prepared, oracle)
    print('GATES',r,flush=True)
    old = 68680 + 18048 + 175224
    phase0 = 45045
    assert r['scan']['support_and_K_sha256'] == '00db2253ce480addd4d7ec3ddc12ec838e3a0438fe754097f967e9226635579a'
    assert r['scan']['phase_sha256'] == '791252be7fba46926489cd4317413d401779b82d3e32720569e7817d141389ba'
    comparison = dict(reference_stages_T=[68680,18048,175224], reference_Q=889,
                      reference_scan_T=phase0, reference_sum_T=old+phase0,
                      measured_except_selector_T=r['total_T']-phase0,
                      isolated_T_difference=old+phase0-r['total_T'],
                      isolated_Q2T=r['peak_Q']**2*r['total_T'], reference_Q2T=889**2*(old+phase0),
                      reference_917Q_sum_T=68680+18048+153588+phase0)
    missing = ['physical extraction of the 35 input digits from moments',
               'coherent variable-length block selection beyond the simple tape',
               'full classical mask scheduling and integrated qualification']
    cohorts = dict(historical=14, directed=530, weighted=102400, obstruction=4094)
    verified = dict(spdx='Apache-2.0', code_sha256=j.digest(HERE/'check.py'),
                    scope='One continuous simple R13 tape to D*, compressed reciprocal evaluator, phase at every nonzero point and back. No coefficient K register.',
                    cohorts=cohorts, weighted_support_witness_sha256=witness,
                    obstruction=ob, trace_reciprocal=scalar, physical=r, odd_extension=odd,
                    arithmetic_comparison_only=comparison)
    projected = dict(build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
                     missing=missing)
    hand = dict(spdx='Apache-2.0', owner='max_pullback', status='VERIFIED_SIMPLE_TAPE_PHASE',
                build=False, net_saving=None, new_score=None, program='check.py',
                receipt='receipt.json', report='REPORT.md', cohorts=cohorts,
                entry='gates(prepared, oracle), only 840 simple tape wires initialize the simulator',
                contract='U(X^2)=(F*P)prime, K(r)=q(r)^34/U(r^2) on D*(r)=0, r!=0. A projective readout, not 35 linear K coefficients.',
                peak_Q=r['peak_Q'], total_T=r['total_T'], scan_T=r['ledger']['phase']['T'],
                HMR_lane_pairs=r['sign_lane_pairs'], failed=0, missing=missing)
    save('receipt.json',dict(VERIFIED=verified,PROJECTED=projected))
    save('handoff.json',hand)
    print('VERIFIED',r['total_T'],r['peak_Q'],r['sign_lane_pairs'],comparison,flush=True)


if __name__ == '__main__':
    main()
