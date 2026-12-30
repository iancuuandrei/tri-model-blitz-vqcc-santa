# SPDX-License-Identifier: Apache-2.0
r"""Fixed public DQI, R14 max_ratio. Run only as python -I -B ..\guard.py check.py.
Recursive mixed-payload lift and two independent conditional lower bounds.
All taps are computed from the moments. No prior experiment is run as main.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import hashlib
import importlib.util
import json
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
OLD = LAB / 'free_width_arch_13' / 'max_tape'
spec = importlib.util.spec_from_file_location('r13_moments', OLD/'check.py')
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
E, inv, eq = t.mul, t.rec, t.eq
I = np.int32
START = 15
MASKS = ('historical', 'directed', 'weighted')


def pins(a):
    return np.ascontiguousarray(a, dtype='<u2').tobytes()


def square(x):
    a, b = x[:, 0], x[:, 1]
    if t.ledger is not None:
        t.ledger['linear_square_E'] += int(a.size)
    b2 = t.sq(b)
    return np.stack((t.sq(a) ^ t.delta[b2], b2), axis=1)


# Optional cheaper word model. The public transforms are F-linear.
# Use it on the sampled local ports as well as a scalar counter.
INTERPOLATE = False


@cache
def public_matrix(m):
    tab = np.ones((m,m), I)
    for k in range(1,m):
        tab[:,k] = t.F(np.arange(m,dtype=I), tab[:,k-1])
    inverse, _ = t.invert(tab)
    eq(t.linear(inverse, tab), np.eye(m,dtype=I))
    return tab, inverse


def const_map(matrix, v):
    # Row streaming limits the Python working set on basis tests.
    w = np.empty((len(matrix), 2, v.shape[-1]), I)
    for i, row in enumerate(matrix):
        w[i] = np.bitwise_xor.reduce(t.F(row[:,None,None], v), axis=0)
    return w


def interpolated(p, q, length, stride, start):
    last = start + stride*(length-1)
    left, right = max(0,start+1-len(q)), max(0,start+1-len(p))
    p, q = p[left:last+1], q[right:last+1]
    ix = np.arange(start,last+1,stride)-left-right
    m = len(p)+len(q)-1
    if not len(p) or not len(q) or not length or ix[0] < 0 or ix[-1] >= m:
        return None
    pairs = sum(min(int(k)+1,len(p),len(q),m-int(k)) for k in ix)
    if pairs <= m:
        return None
    tab, undo = public_matrix(m)
    a = const_map(tab[:,:len(p)], p)
    b = const_map(tab[:,:len(q)], q)
    if t.ledger is not None:
        t.ledger['public_interpolations'] += 1
    return const_map(undo[ix], E(a,b))


def conv(p, q, length, stride=1, start=0):
    """Selected coefficients only. Never called on J and the payload V."""
    if INTERPOLATE:
        value = interpolated(p, q, length, stride, start)
        if value is not None:
            return value
    w = np.zeros((length, 2, q.shape[-1]), I)
    for k in range(min(start+stride*(length-1)+1, len(p))):
        lo = max(0, (k-start+stride-1)//stride)
        hi = min(length, (k+len(q)-1-start)//stride+1)
        if hi > lo:
            w[lo:hi] ^= E(p[k], q[start+stride*lo-k:start+stride*hi-k:stride])
    return w


def order(k):
    if k <= 1:
        return list(range(k))
    return [2*h for h in order((k+1)//2)] + [2*h+1 for h in order(k//2)]


def lift(b, j, payload, z, back=False, trace=None, first=0, step=1):
    """B U + J V = Z. A leaf writes one slot once. The two calls use views.
    Local polynomials and the affine terms are arithmetic scratch, not gates.
    """
    n = len(payload)
    assert n == len(z) and np.shares_memory(payload, payload[0]) and n > 0
    if n == 1:
        num, den = (b[0], j[0]) if back else (j[0], b[0])
        assert den.any(axis=0).all() and num.any(axis=0).all()
        payload[0] = E(inv(den), E(num, payload[0]) ^ z[0])
        if trace is not None:
            trace.append(first)
        return
    m, l = (n+1)//2, n//2
    # BJ is a prefix polynomial independent of the payload.
    bj = conv(b, j, n)
    a, h = bj[::2], bj[1::2]
    x, y = payload[::2], payload[1::2]
    assert not np.shares_memory(x, y)
    for odd in ((1, 0) if back else (0, 1)):
        if not odd:
            # D x' = A x + s H y + (BZ)_even, D=B(t)^2 in s=t^2.
            c = conv(b, z, m, 2, 0)
            c[1:] ^= conv(h, y, m-1)
            lift(square(b[:m]), a, x, c, back, trace, first, 2*step)
        else:
            # A y' = J(t)^2 y + H x' + (JZ)_odd. No A inverse series.
            c = conv(j, z, l, 2, 1)
            c ^= conv(h, x, l)
            lift(a[:l], square(j[:l]), y, c, back, trace, first+step, 2*step)
        del c



def unit_pair(b, j, n):
    """BJ to n, given both constant coefficients one. Implicit zero padding."""
    bj = np.zeros((n, 2, b.shape[-1]), I)
    bj[0,0] = 1
    for p in (b, j):
        m = min(len(p),n)
        bj[1:m] ^= p[1:m]
    if n > 2:
        bj[2:] ^= conv(b[1:], j[1:], n-2)
    return bj


def unit_lift(b, j, w, z, lam, undo, back, history=None, k=0, step=1):
    """b U = lam*j V + z. b(0)=j(0)=1 throughout. Carry one scalar,
    not a normalized payload array. Each cell jumps to its final value.
    """
    n = len(w)
    if n == 1:
        w[0] = E(undo, w[0] ^ z[0]) if back else E(lam, w[0]) ^ z[0]
        if history is not None:
            history.append(k)
        return
    m, l = (n+1)//2, n//2
    bj = unit_pair(b, j, n)
    a, h = bj[::2], bj[1::2]
    x, y = w[::2], w[1::2]
    for odd in ((1, 0) if back else (0, 1)):
        if not odd:
            c = z[::2].copy()
            if m > 1:
                c[1:] ^= conv(b[1:], z, m-1, 2, 1) ^ E(lam, conv(h, y, m-1))
            unit_lift(square(b[:m]), a, x, c, lam, undo, back, history, k, 2*step)
        else:
            c = z[1::2] ^ conv(j[1:], z, l, 2, 0) ^ conv(h, x, l)
            unit_lift(a[:l], square(j[:l]), y, c, lam, undo, back, history, k+step, 2*step)
        del c


def normalized(b, j, w, z, back=False, trace=None):
    n = len(w)
    ib, ij = inv(b[0]), inv(j[0])
    lam = E(j[0],ib)
    undo = E(b[0],ij) if back else None
    bb, jj = b[:n].copy(), j[:n].copy()
    bb[0] = jj[0] = 0
    bb[0,0] = jj[0,0] = 1
    bb[1:] = E(bb[1:], ib)
    jj[1:] = E(jj[1:], ij)
    unit_lift(bb, jj, w, E(z,ib), lam, undo, back, trace)


def boundary(j, short):
    # Z=high_3(J*Y_low), independent of the 17 old tail cells.
    assert len(short) == 3 and len(j) == 19
    return conv(short, j, 17, 1, 3)


def advance(b, g, y, span):
    """Advance up to three unit digits from the input head exclusively.
    Return the degree reached even on a stop, no externally imposed digit.
    """
    n = y.shape[-1]
    count = np.zeros(n, I)
    a, prior = b, g
    for h in range(span):
        if h == 0:
            den = y[0]
        else:
            den = np.bitwise_xor.reduce(E(a[:h+1], y[h::-1]), axis=0)
        live = (count == h) & den.any(axis=0)
        count[live] += 1
        if not live.any():
            return count, None, None
        top = inv(den)
        if h:
            top = E(top, b[0])
        digit = E(top, inv(a[0]))
        prior, a = a, t.plus_d(prior, a, digit)
    return count, a, prior


def peel(j, c, span):
    # Recover B,G and low product L using only the two new prefix rows.
    one = np.zeros((1, 2, j.shape[-1]), I)
    one[0, 0] = 1
    prev, low = one[:0], one
    b, g = j, c
    for k in range(span):
        z, d = t.peel(b, g)
        if k+1 < span:
            prev, low = low, t.plus_d(prev, low, d)
        b, g = g, z
    return b, g, low


def local(b, j, short, w, back=False, record=None):
    assert (len(b), len(j), len(w)) == (16, 19, 17)
    assert b[0].any(axis=0).all() and j[0].any(axis=0).all()
    z = boundary(j, short)
    seen = [] if record is not None else None
    normalized(b, j, w, z, back, seen)
    if record is not None:
        assert seen == (order(17)[::-1] if back else order(17))
        record.extend(seen)


def forward(s, counters, cuts=None):
    # The same 71 words as R13 at every block boundary.
    n = s.shape[1]
    state = np.vstack((np.ones((1, n), I), s))
    used = np.full(n, 33, I)
    if cuts is not None:
        cuts.append(state.copy())
    for i in range(0, 33, 3):
        live = np.flatnonzero(used == 33)
        if not len(live):
            break
        b, g, y = t.head(state[:, live], i)
        lengths, j, c = advance(b, g, y, 3)
        if i == START:
            for h in range(4):
                counters['span_'+str(h)] += int((lengths == h).sum())
        for h in range(4):
            choose = np.flatnonzero(lengths == h)
            if not len(choose):
                continue
            ids = live[choose]
            if h != 3:
                used[ids] = i+h
            if h == 0:
                assert not y[0, :, choose].any()
                continue
            bb, yy = b[..., choose], y[..., choose]
            if h < 3:
                k, u, v = advance(bb, g[..., choose], yy, h)
                assert (k == h).all()
            else:
                u, v = j[..., choose], c[..., choose]
            if i == START and h == 3:
                tail = yy[3:]
                local(bb, u, yy[:3], tail)
            else:
                tail = t.solve(bb, t.tail(u, yy, h))
            if h < 3:
                assert not tail[0].any()
            state[:, ids] = t.joined(u, v, tail)
        if cuts is not None:
            assert (used == 33).all()
            cuts.append(state.copy())
    t.tip(state, used, 33)
    if cuts is not None:
        cuts.append(state.copy())
    t.prefix_to_digits(state, used)
    if cuts is not None:
        cuts.append(state.copy())
    tape = state[1:].reshape(35, 2, n)
    length = t.first_zero(tape)
    eq(np.minimum(length, 33), used)
    return tape, length


def reverse(tape):
    # The tape is the only argument. In particular no saved head or length.
    n = tape.shape[-1]
    state = np.vstack((np.ones((1, n), I), tape.reshape(70, n)))
    used = np.minimum(t.first_zero(tape), 33)
    t.digits_to_prefix(state, used)
    t.tip(state, used, 33, True)
    for i in range(30, -1, -3):
        for h in (1, 2, 3):
            ids = np.flatnonzero(used == i+h if h != 3 else used >= i+3)
            if not len(ids):
                continue
            j, c, u = t.head(state[:, ids], i+h)
            b, g, low = peel(j, c, h)
            if i == START and h == 3:
                short = t.solve(j, low)
                local(b, j, short, u, True)
                y = np.concatenate((short, u))
            else:
                z = np.concatenate((low, t.tail(b, u, 0) if i else u))
                y = t.solve(j, z)
            state[:, ids] = t.joined(b, g, y)
    assert np.all(state[0] == 1)
    return state[1:]


def cases():
    mat = t.moments_matrix()
    ai, _ = t.invert(mat)
    src = t.r.data6()
    assert not src.flags.writeable
    last = json.loads((OLD/'receipt.json').read_text(encoding='utf-8-sig'))['VERIFIED']
    assert last['moments_matrix_sha256'] == t.sha(mat)
    sample, indices = [], []
    cohorts = {}
    for key in MASKS:
        rows = src[t.r.COHORTS[key]]
        counts, gaps = Counter(), Counter()
        digest = {k:hashlib.sha256() for k in ('all_raw','all_restored','extended','tape')}
        for start in range(0, len(rows), 3072):
            raw = rows[start:start+3072, :70].T.astype(I)
            s = t.linear(mat, raw)
            tape, m = forward(s, counts)
            restored = t.linear(ai, reverse(tape))
            eq(raw, restored)
            ok = ~((np.arange(35)[:, None] > m) & tape.any(axis=1)).any(axis=0)
            gaps.update(map(int, m[~ok]))
            counts.update(rows=len(m), matched=int(ok.sum()), restored=len(m),
                          gap=int((~ok).sum()), full=int((m == 35).sum()))
            tt = tape.reshape(70, -1)
            for k, x in zip(digest, (raw, restored, tt, tt[:, ok]), strict=True):
                digest[k].update(pins(x.T))
            if key == 'weighted' and len(indices) < 2048:
                ix = np.flatnonzero(m == 35)[:2048-len(indices)]
                if len(ix):
                    indices.extend((start+ix).tolist())
                    sample.append(s[:, ix])
        sums = {k:h.hexdigest() for k,h in digest.items()}
        for k, v in sums.items():
            assert v == last['cohorts'][key]['hashes'][k], (key, k, v)
        counts['before_i15'] = counts['rows'] - sum(counts['span_'+str(h)] for h in range(4))
        cohorts[key] = dict(counts=dict(counts), first_gap=dict(sorted(gaps.items())), sha256=sums)
        print('moments', key, dict(counts), flush=True)
    tag = hashlib.sha256(np.asarray(indices, '<u4').tobytes()).hexdigest()
    assert tag == last['rank_indices_sha256'] and len(indices) == 2048
    return cohorts, np.hstack(sample), dict(indices_sha256=tag, first_index=indices[0],
                                            size=len(indices), moments_matrix_sha256=t.sha(mat))


# The following matrices are for lower-bound witnesses ONLY. No linear map
# generated here is an input to the forward / reverse algorithms above.
def series(b, j, n):
    z = np.zeros((n, 2, b.shape[-1]), I)
    z[:min(n,len(j))] = j[:n]
    return t.solve(b, z)


def f_rank(rows):
    a = rows.copy()
    rank = 0
    for k in range(a.shape[1]):
        p = np.flatnonzero(a[:, k])
        if len(p):
            x = int(p[0])
            c = t.F(t.inv[a[x,k]], a[:,k])
            a[:,k:] ^= t.F(c[:,None], a[x,k:])
            rank += 1
    return rank


def e_curve(data):
    """E-rank of every prefix of a stack of row vectors (row,column,E).
    Pick the first surviving pivot in each column. Every earlier row that
    was not yet selected has zero in this column, so later rows cannot
    affect any earlier prefix rank. The pivot itself is zeroed as used.
    """
    a = data.transpose(0,2,1).copy()
    selected = np.zeros(len(a), I)
    for k in range(a.shape[-1]):
        idx = np.flatnonzero(a[:,0,k] | a[:,1,k])
        if len(idx):
            f = int(idx[0])
            assert not selected[f]
            c = E(a[idx,:,k:k+1], inv(a[f,:,k:k+1]))
            a[idx,:,k:] ^= E(c, a[f,:,k:])
            selected[f] = 1
    assert not a.any()
    return np.cumsum(selected)


def rectangular(h):
    n, _, p = h.shape
    x = np.zeros((n, n, 2, p), I)
    for i in range(n):
        x[i,:i+1] = h[i::-1]
    return x


def packets(h, route, longest=5):
    """M = remaining output rows in coordinates of the mixed input.
    Rank witness at a packet boundary, not a rank of the word simulator's
    product buffers. A packet may use arbitrary intermediate dirty work.
    """
    n = len(h)
    assert sorted(route) == list(range(n))
    controls = min(n+1, h.shape[-1])
    M = rectangular(h[..., :controls])
    # Bit rank from extension rank, since each independent E row gives
    # precisely 24 independent binary rows.
    dp = {0: (0, [])}
    sum_clean = 0
    for a, slot in enumerate(route):
        places = route[a:a+longest]
        rows = M[places]
        diff = (rows[...,1:] ^ rows[...,:1]).transpose(3,0,1,2)
        for k in range(1,len(places)+1):
            # Use q+1 different prefixes, q=1..n. A fixed nonlinear
            # carry of at most 25 bits is allowed at EACH packet input.
            stop = max(places[:k])+1
            qmax = min(stop, controls-1)
            block = diff[:qmax,:k,:stop].reshape(qmax*k,stop,2)
            ranks = e_curve(block)[k-1::k]
            assert len(ranks) == qmax
            if k == 1:
                sum_clean += 2*int(ranks[-1])
                continue
            q = np.arange(1,qmax+1)
            lower = np.maximum(0,(24*ranks - (q+1)*25 + 11)//12)
            u = int(np.argmax(lower))
            pay = int(lower[u])
            e = dict(start=a, count=k, prefixes=u+2, rank_E=int(ranks[u]),
                     charged_F=pay)
            cost, prior = dp[a]
            if cost+pay > dp.get(a+k, (-1,))[0]:
                dp[a+k] = (cost+pay, prior+[e])
        if dp[a][0] > dp.get(a+1, (-1,))[0]:
            dp[a+1] = dp[a]
        # Replace input slot by its result in this row basis. Other
        # input coordinates are intact at the boundary, in either order.
        r = M[slot].copy()
        c = E(M[:,slot], inv(r[slot]))
        r[slot] = 0
        M[:,slot] = c
        M ^= E(c[:,None], r[None])
        assert (M[slot,slot,0] == 1).all() and not M[slot,slot,1].any()
    eye = np.zeros_like(M)
    eye[np.arange(n),np.arange(n),0,:] = 1
    eq(M, eye)
    value, proof = dp[n]
    assert sum(e['charged_F'] for e in proof) == value
    both = sum((e['charged_F']+1)//2 for e in proof)
    # A second, independent restriction on the same nonlinear operations.
    # Different constant terms give an invertible difference on the whole
    # tail. Arbitrary carried functions enter the fixed output map through
    # only 25 columns. Each charged operation exposes <=12 new output bits.
    assert (h[0,:,0] != h[0,:,1]).any()
    out = (24*n-25+11)//12
    return dict(order=route, prefixes_available=controls, packets=proof,
                scalar_clean_no_carry_F=sum_clean, packet_25bit_F=value,
                packet_25bit_two_inputs_F=both, output_25bit_F=out,
                simultaneous_read_write_F=max(both,out))


def validate_packets(pkt, num, den, n):
    """Independent check of all chosen packet ranks. Direct mixed equations
    in actual B,J coordinates, no quotient, no pivoting on the output map.
    Expand E entries into 2x2 F blocks for a second elimination routine.
    """
    route = pkt['order']
    count, end = 0, 0
    for group in pkt['packets']:
        start, size, p = group['start'], group['count'], group['prefixes']
        assert end <= start and size <= 5 and start+size <= n
        end = start+size
        done = set(route[:start])
        # Each column of known terms is B or J depending on that slot.
        w = np.zeros((n,n,2,p), I)
        for k in range(n):
            col = (den if k in done else num)[:n-k,...,:p]
            w[k:k+len(col),k] = col
        for k in range(n):
            col = (num if k in done else den)[:n-k,...,:p]
            assert col[0].any(axis=0).all()
            w[k] = E(w[k], inv(col[0]))
            if len(col)>1:
                w[k+1:k+len(col)] ^= E(col[1:,None], w[k])
        rows = w[route[start:end]]
        delta = (rows[...,1:] ^ rows[...,:1]).transpose(3,0,1,2).reshape(-1,n,2)
        a,b = delta[...,0],delta[...,1]
        over_f = np.block([[a,t.delta[b]], [b,a^b]])
        assert f_rank(over_f) == 2*group['rank_E']
        required = max(0,24*group['rank_E']-25*p)
        assert group['charged_F'] == (required+11)//12
        count += 1
    pkt['independent_F_checks'] = count


def origin(source, target):
    """Binary innovation rank using actual old and new prefixes only."""
    a, b = [((1 << source.shape[-1])-1), *t.planes(source)], t.planes(target)
    joint = t.rank(a+b)
    return joint-t.rank(a), joint-t.rank([a[0]]+b)


def study(states):
    # For single-layer substitution the coefficient field is F, not E.
    # No linear extension of the samples to formal control variables.
    result = []
    for i in range(0, 33, 3):
        n = 32-i
        old, nxt = states[i//3:i//3+2]
        p = 2*i+7
        fb, rb = origin(old[:p], nxt[:p])
        b = t.unfold(old[:i+1,:96])
        j = t.unfold(nxt[:i+4,:96])
        row = dict(i=i, n=n, old_prefix_sha256=t.sha(old[:p].T),
                   new_prefix_sha256=t.sha(nxt[:p].T))
        for way, num, den, bits, path in (
                ('forward', j, b, fb, order(n)), ('reverse', b, j, rb, order(n)[::-1])):
            h = series(den, num, n)
            assert h[0].any(axis=0).all()
            delta = (h[...,1:] ^ h[...,:1]).reshape(2*n,-1).T
            assert np.any(delta[:,:2])
            height = f_rank(delta)
            pkt = packets(h, path)
            validate_packets(pkt, num, den, n)
            row[way] = dict(prefix_binary_innovation=bits,
                            prefix_25bit_F=max(0,(bits-25+11)//12),
                            ratio_F_span=height, ratio_sha256=t.sha(h.reshape(2*n, -1).T),
                            single_layer_F=2*n+height-1, **pkt)
        result.append(row)
        print('rank',i,[(v['ratio_F_span'],v['scalar_clean_no_carry_F'],
                  v['packet_25bit_F']) for v in (row['forward'],row['reverse'])],flush=True)
    last = []
    for k in (11, 12):
        a,b = origin(states[k], states[k+1])
        last.append(dict(forward_bits=a, reverse_bits=b, both_25bit_F=(a-25+11)//12+(b-25+11)//12))
    return dict(blocks=result, tip_and_conversion=last)


def totals(ranks):
    entries = [b[k] for b in ranks['blocks'] for k in ('forward','reverse')]
    final = sum(x['both_25bit_F'] for x in ranks['tip_and_conversion'])
    pres = sum(v['prefix_25bit_F'] for v in entries)
    sums = {k:sum(v[k] for v in entries) for k in
            ('single_layer_F','packet_25bit_F','packet_25bit_two_inputs_F','scalar_clean_no_carry_F','simultaneous_read_write_F')}
    return dict(**sums, prefix_F=pres, last_F=final,
        single_layer_separate_prefix_terminal_T=42*(sums['single_layer_F']+pres+final),
        packets_25bit_tail_only_T=42*sums['packet_25bit_F'],
        packets_25bit_two_inputs_tail_only_T=42*sums['packet_25bit_two_inputs_F'],
        packets_two_inputs_output_separate_prefix_terminal_T=42*(sums['simultaneous_read_write_F']+pres+final),
        packets_two_inputs_output_credited_T=42*(sums['simultaneous_read_write_F']+pres+final)-1214,
        scalar_no_carry_tail_only_T=42*sums['scalar_clean_no_carry_F'])



def counted_boundary(old, nxt, scheme):
    # Self-contained forward and inverse of the *whole* local block.
    def close_record():
        obs = dict(t.ledger)
        t.ledger = Counter()
        return obs
    forward_order, reverse_order = [], []
    counts = {}
    b, g, y = t.head(old.copy(), 15)
    target_j, target_c, target_w = t.head(nxt.copy(), 18)
    t.ledger = Counter()
    h, j, c = advance(b, g, y, 3)
    assert h[0] == 3
    eq(j, target_j)
    eq(c, target_c)
    counts['prefix_forward'] = close_record()
    z = boundary(j, y[:3])
    counts['Z_forward'] = close_record()
    scheme(b, j, y[3:], z, False, forward_order)
    eq(y[3:], target_w)
    eq(t.joined(j, c, y[3:]), nxt)
    counts['ratio_forward'] = close_record()
    # Discard all old registers. This part starts at a new independent copy.
    j, c, w = t.head(nxt.copy(), 18)
    b, g, low = peel(j, c, 3)
    short = t.solve(j, low)
    counts['prefix_reverse'] = close_record()
    z = boundary(j, short)
    counts['Z_reverse'] = close_record()
    scheme(b, j, w, z, True, reverse_order)
    counts['ratio_reverse'] = close_record()
    t.ledger = None
    eq(t.joined(b, g, np.concatenate((short, w))), old)
    assert forward_order == order(17) and reverse_order == forward_order[::-1]
    add = sum((Counter(v) for v in counts.values()), Counter())
    return dict(operations=counts, total=dict(add), forward_order=forward_order,
                reverse_order=reverse_order, input_sha256=t.sha(old.T), output_sha256=t.sha(nxt.T))


def probe(states):
    # Affine origin plus every independent binary payload direction on
    # actual prefixes. Verify the defining equation by dot products, one
    # coefficient at a time (no n-cell numerator, even in this test).
    old, new = states[5], states[6]
    checks = {}
    p = 12
    block = 1+17*24
    b,g,y = t.head(np.repeat(old[:,:p], block, axis=1), 15)
    used,j,c = advance(b,g,y,3)
    assert (used == 3).all()
    z = boundary(j, y[:3])
    basis = np.zeros((34,block), I)
    for k in range(block-1):
        basis[k//12,1+k] = 1 << (k%12)
    start = np.tile(basis,(1,p)).reshape(17,2,-1)
    for scheme in (lift, normalized):
        w = start.copy()
        q = []
        scheme(b,j,w,z,False,q)
        assert q == order(17)
        for k in range(17):
            left = np.bitwise_xor.reduce(E(b[:k+1], w[k::-1][:len(b)]), axis=0)
            right = np.bitwise_xor.reduce(E(j[:k+1], start[k::-1]), axis=0)
            eq(left, right ^ z[k])
        checks[scheme.__name__] = t.sha(w.reshape(34,-1).T)
        scheme(b,j,w,z,True)
        eq(start,w)
    assert len(set(checks.values())) == 1
    return dict(real_prefixes=p, vectors_per_prefix=block, matched=p*block, hashes=checks)


def price_word(stats):
    def arithmetic(items):
        return sum(99*x.get('E_product',0) + 228*x.get('E_inverse',0) for x in items)
    return dict(including_prefix_and_affine_T=arithmetic(stats['operations'].values()),
                ratio_only_T=arithmetic([v for k,v in stats['operations'].items() if k.startswith('ratio_')]))


def original_peak(n):
    # Logical, serial accumulator convention: exclude the read-only B,J
    # and the mixed payload. Include Z, BJ, squared denominator OR numerator
    # and an affine child right-hand side. Public linear wiring and scalar ALU
    # excluded. No Python allocation sizes and no interpretation as gate Q.
    if n == 1:
        return 1
    return 2*n+max(m + original_peak(m) for m in ((n+1)//2, n//2))


def state_sample(sample):
    cuts = []
    tape, lengths = forward(sample, Counter(), cuts)
    assert (lengths == 35).all()
    eq(sample, reverse(tape))
    return cuts


def record():
    cohorts, sample, selection = cases()
    cuts = state_sample(sample)
    witness = {f.__name__:counted_boundary(cuts[5][:,:1], cuts[6][:,:1], f)
               for f in (lift, normalized)}
    test = probe(cuts)
    global INTERPOLATE
    INTERPOLATE = True
    try:
        witness['fast'] = counted_boundary(cuts[5][:,:1], cuts[6][:,:1], normalized)
        fast_test = probe(cuts)
        assert fast_test == test
        z = cuts[5].copy()
        b,g,y = t.head(z,15)
        used,j,c = advance(b,g,y,3)
        assert (used == 3).all()
        local(b,j,y[:3],y[3:])
        eq(t.joined(j,c,y[3:]), cuts[6])
        j,c,w = t.head(cuts[6].copy(),18)
        b,g,low = peel(j,c,3)
        short = t.solve(j,low)
        local(b,j,short,w,True)
        eq(t.joined(b,g,np.concatenate((short,w))), cuts[5])
        print('fast interpolation',witness['fast']['total'],flush=True)
    finally:
        INTERPOLATE = False
    ranks = study(cuts)
    prices = totals(ranks)
    print('ranks', prices, flush=True)
    assert prices['packets_25bit_tail_only_T'] == 104580
    assert prices['single_layer_separate_prefix_terminal_T'] == 97272
    word = {k:price_word(v) for k,v in witness.items()}
    active = sum(x['counts']['span_3'] for x in cohorts.values())
    assert active == 102784
    assert sum(x['counts']['restored'] for x in cohorts.values()) == 103078
    verified = dict(
        scope='Fixed public DQI. Moments -> all 35 digits -> moments. New direct mixed tail at i=15 only; other blocks use the R13 word identities.',
        license='Apache-2.0', code_sha256=t.file_sha(HERE/'check.py'),
        imported_sha256=t.file_sha(OLD/'check.py'),
        reference_receipt_sha256=t.file_sha(OLD/'receipt.json'),
        cohorts=cohorts, total_rows=103078, full_new_blocks=active,
        gap_policy='First null pivot retains a separator and the full residual. This is a reversible extension, not decoding a jump.',
        persistent_F=71, mixed_payload_E=17,
        execution='Local ratio on the same strided view in both directions. Temporary coefficient arrays and affine offsets are classical work.',
        logical_live_arrays_E=original_peak(17), normalized_array_storage_E=original_peak(17)+16+17,
        fast_interpolation_sample=sample.shape[1], fast_basis_test=fast_test,
        logical_scope='Logical arrays Z, BJ, squared series and a child affine term per level. Normalized adds B,J copies and scales Z in place. Excludes prefix, payload, scalar ALU, evaluation and simulator copies. Serial accumulation. Not a qubit count.',
        controls=selection, word_ledger_first_full_weighted=witness,
        independent_basis_test=test, certificate=ranks, gate_simulated=False)
    projected = dict(build=False, net_saving=None, new_score=None, exact_T=None,
        exact_Q=None, HMR=None, maximum_Q=877, target_achieved=False,
        budgets_T=dict(all_35=91178.641, after_two=89964.641),
        word_proxy=word,
        tariff='Word arithmetic proxy only: product E 99 T, E inverse 228 T, public linear maps including E squaring free. No gates, routing, HMR or cleanup priced.',
        floors=prices,
        conditions=[
          'All bounds require full affine correctness on arbitrary local payloads at the tested actual prefixes. Not just the one payload observed at each prefix.',
          'Single layer: fixed F-linear pre/post maps, arbitrary prefix-controlled F scalars, no previous payload-dependent advice. Disjoint charges for prefix and final changes as specified in REPORT.',
          'Packets: fixed bit-reversed direct cell replacements and inverse, mixed slots and clean prefix at each cell boundary, <=25 arbitrary carried bits. Arbitrary binary affine wiring. Packet charged in units reading <=12 new payload bits per nonlinear operation (two-input variant 24), minimum 42 T. No condition on depth or intermediate wires inside a packet.',
          'Read/write variant: <=24 new bits read, <=12 new bits output per charged operation. Max of both constraints per direction, plus separately charged prefix and terminal operations. Includes all 35 digits before any stated opening credit.',
          'These are independent lower bounds and must not be added together. The 11-block extension is a model, not an end-to-end gate result.'],
        missing=['Reversible generation and cleanup of all coefficient and offset work in 25 bits',
                 'HMR phases, coherent exceptional control and global integration'])
    hand = dict(license='Apache-2.0', owner='max_ratio', status='VERIFIED_WORDS_AND_CONDITIONAL_BOUNDS',
        build=False, net_saving=None, new_score=None, target_achieved=False,
        verified_rows=103078, weighted=cohorts['weighted'], full_new_blocks=active,
        local_i=15, n_E=17, normalized_ledger=witness['normalized'],
        interpolated_ledger=witness['fast'], interpolated_sample=sample.shape[1],
        word_proxy=word, bounds=prices, exact_Q=None, exact_T=None, HMR=None, gate_simulated=False,
        receipt='receipt.json', report='REPORT.md', runner=r'python -I -B ..\guard.py check.py',
        formula='A+t H=BJ, s=t^2. First B^2 u=A x+s H y+(B Z)_even, then A v=J^2 y+H u+(J Z)_odd. Recurse on strided payload views.',
        next_test='Jointly recode the unsolved payload with the prefix across more than one cell. Test the packet read-rank certificate before circuit synthesis.',
        limits=projected['conditions'])
    for k,data in (('receipt.json',dict(VERIFIED=verified, PROJECTED=projected)), ('handoff.json',hand)):
        (HERE/k).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    record()
