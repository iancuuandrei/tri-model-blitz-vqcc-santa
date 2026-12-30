# SPDX-License-Identifier: Apache-2.0
r"""Public fixed Google VQCC DQI. Three in-place field-word actions at S3.
Run from this directory using python -I -B ..\guard.py check.py.
No gates, phase, score, or estimate of the physical peak.

Only R11's supported library interface is imported. It supplies GF(4096),
the read-only fixtures, an independent Bezout application and the R09 frames.
The operations below work on occupied arrays. A lane is one input instance.
Index lists vectorize scalar data-dependent branches on the CPU only.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / 'free_width_arch_11' / 'chair'))
import fold as j

M, sq, I, root = j.mul, j.sq, j.I, j.ref.sqrt_table
Z = np.int32
DELTA = 2048
KAPPA = int(root[DELTA])
Dmul = M(DELTA, np.arange(4096, dtype=Z))
assert KAPPA == 2464 and Dmul[1] == DELTA
N = 17
LICENSE = 'Apache-2.0'


def zeros(*shape):
    return np.zeros(shape, Z)


def equal(x, y):
    if not np.array_equal(x, y):
        raise AssertionError((np.shape(x), np.shape(y), np.argwhere(x != y)[:3].tolist()))


def xor(x):
    return np.bitwise_xor.reduce(x, axis=0)


def classified(vals):
    for value in np.unique(vals):
        yield int(value), np.flatnonzero(vals == value)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def swap_rows(row, a, b, ix):
    for i in range((b-a)//2):
        p, q = a+i, b-1-i
        t = row[p, ix].copy()
        row[p, ix] = row[q, ix]
        row[q, ix] = t


def shift2(f, back):
    # A public rotation, realized as a permutation. No second data row.
    d = len(f)
    if d == 2:
        return
    step = -2 if back else 2
    for start in range(2 if d % 2 == 0 else 1):
        save = f[start].copy()
        i = start
        while (i+step) % d != start:
            f[i] = f[(i+step) % d]
            i = (i+step) % d
        f[i] = save


def at_q(f, back):
    # Public monomial <-> (remainder, quotient) on the same d slots.
    for i in (range(2, len(f)) if back else range(len(f)-1, 1, -1)):
        f[i-1] ^= f[i]
        f[i-2] ^= Dmul[f[i]]


def field_q(f, a, b):
    # Multiply the two low slots by a + b*theta, theta^2 = theta + delta.
    # This is a word simulation. No free reversible multiplier is presumed.
    lo = M(a, f[0])
    hi = M(a ^ b, f[0] ^ f[1])
    f[0] = lo ^ Dmul[M(b, f[1])]
    f[1] = lo ^ hi




def norm_at_q(c):
    at_q(c,False)
    norm = sq(c[0]) ^ M(c[0],c[1]) ^ Dmul[sq(c[1])]
    at_q(c,True)
    assert norm.all()
    return norm


def gauge(c, b, undo):
    """Change (c,b) to (c/lambda,lambda*b) with N(c/lambda mod q)=1.

    The equal input leaders let us recover lambda from the new ones.
    No scale survives the call. The reciprocal is just conjugation at q.
    """
    if undo:
        lam = root[M(b[-1], I[c[-1]])]
    else:
        equal(c[-1],b[-1])
        lam = root[norm_at_q(c)]
    assert lam.all()
    inverse = I[lam].copy()
    for i in range(len(c)):
        c[i] = M(c[i], lam if undo else inverse)
    for i in range(len(b)):
        b[i] = M(b[i], inverse if undo else lam)
    inverse ^= I[lam]
    assert not inverse.any()
    if undo:
        equal(c[-1],b[-1])
        lam ^= root[norm_at_q(c)]
    else:
        lam ^= root[M(b[-1],I[c[-1]])]
    assert not lam.any()


def twist(c, rows, back, power=17, unit=False):
    """Replace each f by f/q^power (or f*q^power) modulo c.

    The two remainder slots hold e, then become the two high coefficients.
    c is restored. The padded zero slots of the two RHSs are actual slots.
    """
    d = len(c)-1
    assert all(len(f) == d for f in rows) and c[-1].all()
    if d == 1:
        x = M(c[0], I[c[1]])
        beta = sq(x) ^ x ^ DELTA
        assert beta.all()
        value = beta if back else I[beta]
        for f in rows:
            for _ in range(power):
                f[0] = M(f[0], value)
        return
    at_q(c, False)
    assert (c[0] | c[1]).all()
    if back:
        if unit:
            c[-1] = I[c[-1]]
        a, b, lead = c[0], c[1], c[-1] if unit else I[c[-1]]
    elif unit:
        assert ((sq(c[0]) ^ M(c[0],c[1]) ^ Dmul[sq(c[1])]) == 1).all()
        a, b, lead = c[0] ^ c[1], c[1], c[-1]
    else:
        norm = sq(c[0]) ^ M(c[0], c[1]) ^ Dmul[sq(c[1])]
        assert norm.all()
        a, b, lead = M(c[0] ^ c[1], I[norm]), M(c[1], I[norm]), c[-1]
    # Put Z[-1]=c[1], Z[i]=c[2+i]. The tail is a transposed convolution.
    for _ in range(power):
        for f in rows:
            if back:
                shift2(f, True)
                f[1] = M(f[1], lead)
                f[0] = M(f[0] ^ M(c[-2], f[1]), lead)
            else:
                at_q(f, False)
                field_q(f, a, b)
            if d > 2:
                f[2:] ^= M(c[2:-1], f[0]) ^ M(c[1:-2], f[1])
            if back:
                field_q(f, a, b)
                at_q(f, True)
            else:
                f[0] = M(f[0], lead) ^ M(c[-2], f[1])
                f[1] = M(f[1], lead)
                shift2(f, False)
    if unit and back:
        c[-1] = I[c[-1]]
    at_q(c, True)


def divide_row(x, v, k, ix, transpose=False, undo=False):
    """x <- (x mod v, x div v), its transpose, or either inverse.

    x and v are disjoint occupied words. The high-digit loop is the
    elementary program. In the adjoint, scale and shear reverse order.
    """
    width = len(x)-k
    assert width > 0 and k > 0 and v[k, ix].all()
    low = v[:k, ix]
    scale = v[k, ix] if undo else I[v[k, ix]]
    ascending = transpose != undo
    for i in (range(width) if ascending else range(width-1, -1, -1)):
        t = k+i
        if not ascending:
            x[t, ix] = M(x[t, ix], scale)
        if transpose:
            x[t, ix] ^= xor(M(low, x[i:t, ix]))
        else:
            x[i:t, ix] ^= M(low, x[t, ix])
        if ascending:
            x[t, ix] = M(x[t, ix], scale)


def diag(x, q, ix, undo):
    # D_ij=q_(i+j+1) with zero extension, D=U J, U upper triangular.
    h = len(x)
    assert len(q) == h+1 and q[h, ix].all()
    if undo:
        swap_rows(x, 0, h, ix)
    val = q[h, ix] if undo else I[q[h, ix]]
    for i in (range(h) if undo else range(h-1, -1, -1)):
        if not undo:
            x[i, ix] = M(x[i, ix], val)
        if i:
            x[:i, ix] ^= M(q[h-i:h, ix], x[i, ix])
        if undo:
            x[i, ix] = M(x[i, ix], val)
    if not undo:
        swap_rows(x, 0, h, ix)


def euclid(p, v, rows, ix, undo, trace, start=0):
    """In-place inverse Bez(p,v) on two payloads, or its exact reversal.

    p[k:] holds the quotient while (v[:k+1], p[:k]) is the child.
    No continuant, dense inverse, quotient list or pivot input is used.
    """
    n = len(v)
    assert n > 0 and len(p) == n+1 and all(len(w) == n for w in rows)
    assert p[-1, ix].all()
    nz = v[::-1, ix] != 0
    assert nz.any(axis=0).all()           # solve only after stripping X^s
    for offset, where in classified(nz.argmax(axis=0)):
        ii = ix[where]
        h = offset+1
        k = n-h
        trace[start, ii] = h              # write-only diagnostics
        if k == 0:
            # Final v is scalar. Bez(p,v)=v*Bez(p,1).
            if n == 1:
                a = M(p[1, ii], v[0, ii])
                assert a.all()
                scale = a if undo else I[a]
                for w in rows:
                    w[0, ii] = M(w[0, ii], scale)
            else:
                for w in rows:
                    if undo:
                        w[:, ii] = M(w[:, ii], v[0, ii])
                    diag(w, p, ii, undo)
                    if not undo:
                        w[:, ii] = M(w[:, ii], I[v[0, ii]])
            continue
        divide_row(p, v, k, ii)
        q = p[k:]
        assert q[-1, ii].all()
        for w in rows:
            divide_row(w, v, k, ii, transpose=undo, undo=undo)
        euclid(v[:k+1], p[:k], tuple(w[:k] for w in rows), ii, undo, trace, start+h)
        # Child has restored v and the low k slots of p. The degree marker
        # can be re-read locally. In particular no saved quotient is needed.
        assert v[k, ii].all() and not v[k+1:, ii].any()
        for w in rows:
            diag(w[k:], q, ii, undo)
            divide_row(w, v, k, ii, transpose=not undo, undo=undo)
        divide_row(p, v, k, ii, undo=True)


def lift_head(b, w, undo):
    # At the input, use T as the missing coefficient of the first row.
    # u + T*b gives the same low output since Bez(c,b)^-1 b = e_last/beta.
    assert not w[1][-1].any()
    if undo:
        w[0][-1] = M(w[0][-1], I[b[-1]])
    w[0][:-1] ^= M(b[:-1], w[0][-1])
    if not undo:
        w[0][-1] = M(w[0][-1], b[-1])


def clear_head(b, w, undo):
    # The two last slots must become exactly T and zero.
    for f in w:
        if not undo:
            f[-1] = M(f[-1], b[-1])
        f[-1] ^= xor(M(b[:-1], f[:-1]))
        if undo:
            f[-1] = M(f[-1], I[b[-1]])
    if not undo:
        assert not w[1][-1].any()


def action(a, b, w, literal, undo, trace):
    """One homogeneous lane group. a=A/X^s, b=B/X^s, top slot holds T.
    Both rows are overwritten. Denominator words and the padding return.
    """
    d = len(b)
    if literal:
        assert len(a) == d+1 and not a[-1].any()
        c, a = a, a[:-1]
    assert len(a) == d and b[-1].all() and len(w) == 2
    assert len(w[0]) == d and len(w[1]) == d-1+int(bool(literal))
    ix = np.arange(b.shape[1])
    if literal:
        # c has d+1 words, the last initially a copy of b[-1]. This copy
        # and the last zero of row 2 are the only extra persistent words.
        c[:d] ^= M(KAPPA, b)
        c[1:] ^= b
        unit = literal == 2   # Same pivot positions, projectively re-scaled pair.
        if undo:
            clear_head(b, w, True)
        else:
            lift_head(b, w, False)
        if unit:
            gauge(c,b,False)
        twist(c, (b,) if undo else (b, *w), False, unit=unit)
        euclid(c, b, w, ix, undo, trace)
        twist(c, (b, *w) if undo else (b,), True, unit=unit)
        if unit:
            gauge(c,b,True)
        if undo:
            lift_head(b, w, True)
        else:
            clear_head(b, w, False)
        c[1:] ^= b
        c[:d] ^= M(KAPPA, b)
        assert not c[-1].any()
    elif d > 1:
        # Cancel all q powers before elimination. For (c,b) the forced
        # first quotient is X + kappa + a[-1]/b[-1], leading slot 1.
        # Removing the border is exactly the same as starting one step in.
        k = d-1
        divide_row(a, b, k, ix)
        euclid(b, a[:-1], (w[0][:-1], w[1]), ix, undo, trace)
        divide_row(a, b, k, ix, undo=True)
    assert not literal or not w[1][-1].any()


def port(d, val, literal, undo=False):
    """External interface D*, P* -> K or D*, K -> P*. No pivot input.

    The output buffer and reference frames are outside the in-place S3.
    Gather once for each homogeneous CPU batch, scatter only upon return.
    """
    lanes = len(d[0])
    x = root[d]
    s = np.minimum(j.first(x[::2]), j.first(x[1::2]))
    assert (s <= 17).all()
    if undo:
        z = root[val[::-1]]
        y = j.ag.solve(z[:34], x[::-1], 34)
        top = z[34] ^ xor(M(x[2::2], y[1::2]))
    else:
        z = root[val]
    target = zeros(35, lanes)
    trace = zeros(18, lanes)
    for skip, ix in classified(s):
        size = 18-skip
        a = zeros(size + int(bool(literal)), len(ix))
        a[:size] = x[2*skip::2, ix]
        b = x[2*skip+1::2, ix]
        u = zeros(size, len(ix))
        v = zeros(size-1 + int(bool(literal)), len(ix))
        ii = slice(2*skip, 34, 2)
        jj = slice(2*skip+1, 34, 2)
        if undo:
            assert not y[:2*skip, ix].any()
            u[:-1] = y[jj, ix]
            u[-1] = top[ix]
            v[:size-1] = y[ii, ix]
        else:
            assert not z[:2*skip, ix].any()
            u[-1] = M(z[34, ix], I[b[-1]])
            u[:-1] = z[ii, ix] ^ M(b[:-1], u[-1])
            v[:size-1] = z[jj, ix]
        path = zeros(18, len(ix))
        action(a, b, (u, v), literal, undo, path)
        equal(a[:size], x[2*skip::2, ix])
        equal(b, x[2*skip+1::2, ix])
        assert not a[size:].any() and not v[size-1:].any()
        assert (path.sum(axis=0) == size-1+int(bool(literal))).all()
        trace[:, ix] = path
        if undo:
            target[ii, ix] = sq(u[:-1] ^ M(b[:-1], u[-1]))
            target[jj, ix] = sq(v[:size-1])
            target[34, ix] = sq(M(b[-1], u[-1]))
        else:
            target[ii, ix] = v[:size-1]
            target[jj, ix] = u[:-1]
            target[34, ix] = u[-1]
    if undo:
        return target, trace
    return j.dw.apply(d, target), target, trace


def roundtrip(d, p, literal):
    k, y, tr = port(d, p, literal)
    pp, tr_back = port(d, k, literal, True)
    equal(p, pp)
    equal(tr, tr_back)
    # Independent old multiplication on the original polynomials. It never
    # supplies a data, degree or pivot word to either call to port.
    a, b = root[d[::2]], root[d[1::2]]
    u, v = j.apply_pair(a, b, y[1:34:2], y[:34:2])
    equal(u, root[p[:34:2]] ^ M(b[:-1], y[-1]))
    equal(v, root[p[1:34:2]])
    equal(M(b[-1], y[-1]), root[p[-1]])
    return k, y, tr, pp


def failure_mask(tr):
    mask = zeros(tr.shape[1])
    for n, line in enumerate(tr):
        mask |= ((1 << np.maximum(line-1, 0))-1) << n
    return mask


def moment_recovery(d, p):
    # Formal division at infinity. D*[35] is nonzero at every degree,
    # including the true empty support. No source moments enter.
    return j.ag.solve(np.vstack((p[::-1], zeros(35, len(p[0])))), d[::-1], 70)


def code_path(tr):
    v = zeros(tr.shape[1])
    for n, row in enumerate(tr):
        v |= (row != 0).astype(Z) << n
    return v


def count_arr(x):
    return {str(k): int(n) for k, n in zip(*np.unique(x, return_counts=True))}


def common_batch(name, start, count, rows, payload, source, ref):
    hashers = {key:hashlib.sha256() for key in ('DP','DK','L','returned_DP','moments','literal_blocks','cancelled_blocks')}
    reports = {}
    events = Counter()
    samples = {}
    for kind in ('literal', 'cancelled'):
        reports[kind] = dict(tables={key:Counter() for key in ('max_block','missing_pivots','active_size')},
                             counts=Counter(), col_cost=Counter())
    for lo in range(0, count, 4096):
        hi = min(count, lo+4096)
        sl = slice(start+lo, start+hi)
        d = rows[sl, :36].T.astype(Z)
        p = payload[sl].T.astype(Z)
        k, y, path, pp = roundtrip(d, p, True)
        ku, yu, pathu, ppu = roundtrip(d, p, 2)
        equal(k,ku)
        equal(y,yu)
        equal(path,pathu)
        equal(pp,ppu)
        k1, y1, path1, pp1 = roundtrip(d, p, False)
        equal(k, k1)
        equal(y, y1)
        equal(pp, pp1)
        equal(k, rows[sl, 71:].T.astype(Z))
        actual = moment_recovery(d, pp)
        equal(actual, source[j.COHORTS[name]][lo:hi, :70].T.astype(Z))
        ss = j.first(d)//2
        equal(path.sum(axis=0), 18-ss)
        equal(path1.sum(axis=0), 17-ss)
        for key, arr in [('DP',np.vstack((d,p))),('DK',np.vstack((d,k))),('L',y),
                         ('returned_DP',np.vstack((d,pp))),('moments',actual),
                         ('literal_blocks',path),('cancelled_blocks',path1)]:
            hashers[key].update(j.canonical_bytes(arr))
        for n, row in enumerate(path):
            for h, ii in classified(row):
                if h:
                    events[f'{n}+{h}'] += len(ii)
        for kind, tr in [('literal',path),('cancelled',path1)]:
            size = tr.sum(axis=0)
            missing = size - (tr != 0).sum(axis=0)
            gaps = failure_mask(tr)
            stats = reports[kind]
            stats['counts'].update(rows=hi-lo, first_pivot_zero=int((tr[0] > 1).sum()),
                                   gap_rows=int((gaps != 0).sum()), missing_scalar_pivots=int(missing.sum()),
                                   singular_padded=int((ss > 0).sum()))
            for key, arr in [('max_block',tr.max(axis=0)),('active_size',size),('missing_pivots',missing)]:
                stats['tables'][key].update(count_arr(arr))
            for _, ids in classified(code_path(tr) | (size.astype(Z) << 18)):
                w = int(ids[0])
                blocks = tuple(int(v) for v in tr[:, w] if v)
                stat = price_path(kind == 'literal', blocks)
                stats['col_cost'][stat['proxy']] += len(ids)
            for tag, mask in [('initial',tr[0] > 1), ('later',(tr[0] == 1) & (gaps != 0))]:
                key = kind+'_'+tag
                if key not in samples and mask.any():
                    w = int(np.flatnonzero(mask)[0])
                    samples[key] = dict(row_zero_based=lo+w, s=int(ss[w]),
                                        blocks=tr[:, w][tr[:, w] > 0].tolist(),
                                        absent_minor_mask=int(gaps[w]))
    dig = {key:h.hexdigest() for key,h in hashers.items()}
    for key in ('DP','DK','L','returned_DP','moments'):
        assert dig[key] == ref['SHA256'][key], (name, key, dig[key], ref['SHA256'][key])
    assert dig['DP'] == dig['returned_DP']
    assert dict(events) == ref['events']
    lit = reports['literal']['counts']
    for key in ('rows','gap_rows','missing_scalar_pivots','singular_padded'):
        assert lit[key] == ref['counts'][key]
    assert lit['first_pivot_zero'] == ref['counts']['t0_zero']
    costs = {}
    for kind, stats in reports.items():
        dist = stats.pop('col_cost')
        assert sum(dist.values()) == count
        costs[kind] = dict(min=min(dist), max=max(dist), rows=count, sum=sum(k*v for k,v in dist.items()))
    print('VERIFIED', name, count, dig['DK'], {k:dict(v['counts']) for k,v in reports.items()}, flush=True)
    return dict(SHA256=dig, by_route=reports, literal_events=dict(events), examples=samples,
                failed_values=0, failed_inverse=0, failed_word_restore=0, failed_moments=0), costs


def leg(k, width, tensor):
    # One division, or transpose/inverse. Split head from additive low tail.
    # A long division does width scales and k*width multiply-adds.
    head = sum(min(i,k) for i in range(width))
    tail = width*k - head
    if tensor:
        tail = min(tail, k+width-1)
    return width+head+tail


def block_cost(n, h, tensor):
    # Counts on each sense and both rows. Formula ledger, not code telemetry.
    k = n-h
    if k:
        # Down/up: same v_k inverse for p and both payloads on one visit.
        # Forward adds one on ascent and one for the diagonal, shared by rows.
        den = 2*leg(k,h+1,tensor)
        row = 4*leg(k,h,tensor)
        center = h*(h+1)
        return den, row, center, 3, 1
    if n == 1:
        # Compute and erase the scalar product before returning.
        return 0, 0, 4, 1, 0
    return 0, 0, n*(n+1)+2*n, 2, 0


def totals(blocks, tensor):
    n = sum(blocks)
    items = np.zeros(5, np.int64)
    for h in blocks:
        assert 1 <= h <= n
        items += block_cost(n,h,tensor)
        n -= h
    return tuple(map(int,items))


def price_path(literal, blocks, tensor=True):
    size = sum(blocks)
    den, row, center, ifwd, iback = totals(blocks, tensor)
    shift_m = shift_e = border = entry = gauge_m = 0
    if literal:
        assert 1 <= size <= 18
        border = 3*size
        iback += 2
        if size == 1:
            shift_m = 4*17+2
            ifwd += 3
            iback += 3
        else:
            low = 0 if size == 2 else ((size-1) if tensor else 2*(size-2))
            shift_m = 4*17*(low+3)+(0 if literal == 2 else 3)
            shift_e = 4*17
            ifwd += 2
            iback += 2
        if literal == 2:
            gauge_m = 2*(2*size+3)
            ifwd += 6
            iback += 6
    elif size:
        entry = 2*(size+1)
        ifwd += 1
        iback += 1
    common_m = den + row + center + entry + shift_m + border + gauge_m
    common = common_m*42 + shift_e*99
    return dict(blocks=list(blocks), den_M=den, data_M=row, diagonal_M=center, tilt_M=entry,
                border_M=border, scale_change_M=gauge_m, shift_M=shift_m, M_per_sense=common_m, E_per_sense=shift_e,
                I_down=ifwd, I_back=iback, fwd_proxy=common+102*ifwd, back_proxy=common+102*iback,
                proxy=2*common+102*(ifwd+iback))


@cache
def max_suffix(n, tensor):
    if n == 0:
        return 0, ()
    candidates = []
    for h in range(1,n+1):
        den, row, center, f, b = block_cost(n,h,tensor)
        cost, tail = max_suffix(n-h,tensor)
        candidates.append((cost+84*(den+row+center)+102*(f+b), (h,)+tail))
    return max(candidates)


def rank_proof():
    # Verify the public interpolation tensors. For any width r, products
    # of evaluation columns i,j are column i+j. This also checks the
    # transpose used by the q shear (both maps transpose on public wires).
    pairs = 0
    for r in range(1,19):
        pts = np.arange(r, dtype=Z)
        v = np.ones((r,r), Z)
        for i in range(1,r):
            v[:,i] = M(v[:,i-1], pts)
        for i in range(r):
            equal(M(v[:,i:i+1],v[:,:r-i]), v[:,i:])
            pairs += r-i
        t = v.copy()
        for i in range(r):
            pivot = i+int(np.flatnonzero(t[i:,i])[0])
            t[[i,pivot]] = t[[pivot,i]]
            t[i] = M(t[i], I[t[i,i]])
            mask = t[:,i].copy()
            mask[i] = 0
            t ^= M(mask[:,None],t[i])
        equal(t,np.eye(r,dtype=Z))
    return dict(ranks=list(range(1,19)), checked_monomial_products=pairs,
                interpretation='Public interpolation bases only. No synthesis or phase accounting.')


def accounting(data_costs):
    p = {}
    for literal in (True,2,False):
        lo, top = (1,18) if literal else (0,17)
        name = 'norm_one' if literal == 2 else 'literal' if literal else 'cancelled'
        items = {}
        for tensor in (False,True):
            scores = []
            for n in range(lo,top+1):
                tariff, schedule = max_suffix(n,tensor)
                bill = price_path(literal,schedule,tensor)
                den, row, center, f, b = totals(schedule,tensor)
                assert tariff == 84*(den+row+center)+102*(f+b)
                scores.append(bill)
            maximum = max(scores, key=lambda x:x['proxy'])
            items['tensor' if tensor else 'schoolbook'] = dict(
                max_by_active_size={str(i+lo):q['proxy'] for i,q in enumerate(scores)},
                max_over_compositions=maximum, full_simple=price_path(literal,(1,)*top,tensor),
                compositions=sum(1 if i == 0 else 2**(i-1) for i in range(lo,top+1)),
                difference_105000_minus_dynamic_proxy=105000-maximum['proxy'])
        p[name]=items
    bound = 8*17*(17*42+99)
    return dict(license=LICENSE,build=False,net_saving=None,new_score=None,
        exact_Q=None,exact_T=None,full_Q=None,full_T=None,HMR=None,target_achieved=False,
        scope='Isolated S3 pair and its reversal. Field tariffs per realized degree path. No fixed gates or global score.',
        tariffs=dict(M=42,E=99,I=102), path_envelopes=p, realized_tensor_proxy=data_costs,
        persistent_words_only=dict(S3_port=71, literal=73, norm_one=73, cancelled=71,
                  excludes='Transient arithmetic, pivot and route controls, branch cleanup and all frame workspace.'),
        separate_q_sweeps=dict(size=18, applications_both_senses=8, shifts_per_application=17,
                low_rank_per_shift=17, extension_products_per_shift=1, partial_proxy=bound,
                scope='Separate generic low shear at 42 per rank-one field product plus one 99 E. No bound for fused methods.'),
        omissions=['Coherent, fixed scheduling for all degrees, gaps, leading zero tests and moves',
                   'Reversible synthesis, temporary wires, uncomputation, sign corrections and peak',
                   'Inlet and outlet frames, moment preparation, phase scan and integration'])


def locator(roots):
    d = zeros(36)
    d[-1] = 1
    assert len(set(roots)) == len(roots) and all(0 < r < 4096 for r in roots)
    for i, t in enumerate(roots):
        d[34-i:35] ^= M(t,d[35-i:])
    return d


def valid_pair(roots):
    # Independent P construction by synthetic division. The prescribed
    # nonzero error weights, in the S3 convention, are 1,...,len(roots).
    d = locator(roots)
    p = zeros(35)
    for i, t in enumerate(roots):
        a = d[-1]
        for j0 in range(34,-1,-1):
            p[j0] ^= M(i+1, a)
            a = d[j0] ^ M(t, a)
        assert not a
    return d, p


def qpow(k):
    z = np.array([1], Z)
    for _ in range(k):
        a = zeros(len(z)+2)
        a[2:] = z
        a[1:-1] ^= z
        a[:-2] ^= Dmul[z]
        z = a
    return z


def supports():
    folder = LAB / 'free_width_arch_12' / 'receipts'
    old = [read_json(folder/(n+'.json'))['VERIFIED'] for n in ('exceptional','second_support')]
    rows = [old[0]['directed']['chosen_place']]
    for group in old:
        rows.extend(group['support_holdout']['examples'])
    assert len(rows) == 8
    roots = [r['roots'] for r in rows] + [list(range(1,34))+[109,2357]]
    roots += [list(range(1,m+1)) for m in range(36)]
    d, p = [np.stack(z, axis=1) for z in zip(*(valid_pair(v) for v in roots))]
    k, y, tr, _ = roundtrip(d, p, True)
    ku, yu, tu, _ = roundtrip(d, p, 2)
    equal(k,ku)
    equal(y,yu)
    equal(tr,tu)
    k2, y2, alt, _ = roundtrip(d, p, False)
    equal(k,k2)
    equal(y,y2)
    for i, rr in enumerate(roots):
        r = np.asarray(rr, dtype=Z)
        v = zeros(len(r))
        for f in k[::-1,i]:
            v = M(v,r)^f
        equal(v,np.arange(1,len(r)+1,dtype=Z))
    a, b = root[d[::2]], root[d[1::2]]
    c = zeros(19, len(roots))
    c[:18] = a ^ M(KAPPA,b)
    c[1:] ^= b
    at_q(c,False)
    at_q(b,False)
    assert c[:2].any(axis=0).all() and not b[:2,8].any()
    assert c[:2,8].tolist() == [1009,452]
    return d, dict(pairs=len(roots), R12_first_nonunit_from_source=[r['first_nonunit_m'] for r in rows],
                   R12_roots=roots[:8], B_divisible_q=dict(roots=roots[8], C_mod_q=c[:2,8].tolist()),
                   true_sizes_0_through_35=True, active_root_values=sum(map(len,roots)), failed=0,
                   literal_blocks_max=count_arr(tr.max(axis=0)), cancelled_blocks_max=count_arr(alt.max(axis=0)),
                   DK_SHA256=hashlib.sha256(j.canonical_bytes(np.vstack((d,k)))).hexdigest())


def make_d(a,b):
    d = zeros(36)
    d[::2], d[1::2] = sq(a), sq(b)
    return d


def synthetic():
    # Build every individual (normal index, next width) at d=18 from
    # prescribed Euclidean quotients. Internal and terminal gaps included.
    # This construction is a test generator only and never feeds a pivot.
    rng = np.random.default_rng(251702)
    public = qpow(17)
    cases, expected = [], []
    for i in range(18):
        for h in range(1,19-i):
            path = [v for v in (i,h,18-i-h) if v]
            for _ in range(256):
                r, z = np.array([1],Z), np.empty(0,Z)
                for m in reversed(path):
                    q = rng.integers(1,4096,size=m+1,dtype=Z)
                    u = zeros(len(r)+m)
                    u[:len(z)] = z
                    for t, w in enumerate(q):
                        u[t:t+len(r)] ^= M(w,r)
                    r,z = u,r
                c = M(r,I[r[-1]])
                check = c.copy()
                at_q(check,False)
                if not check[:2].any():
                    continue
                # Independently multiply by Q then divide by the monic c.
                prod = zeros(34+len(z))
                for t in np.flatnonzero(public):
                    prod[t:t+len(z)] ^= M(public[t],z)
                for a0 in range(len(prod)-1,17,-1):
                    prod[a0-18:a0] ^= M(prod[a0],c[:18])
                if not prod[17]:
                    continue
                b = M(prod[:18],I[prod[17]])
                a = c[:18] ^ M(KAPPA,b)
                a[1:] ^= b[:17]
                cases.append(make_d(a,b))
                schedule = zeros(18)
                t = 0
                for m in path:
                    schedule[t] = m
                    t += m
                expected.append(schedule)
                break
            else:
                raise ArithmeticError((i,h))
    assert len(cases) == 171
    return np.stack(cases,axis=1), np.stack(expected,axis=1)


def old_multiple():
    # R11's higher-multiplicity defects in the previous place chart.
    cases = []
    b = zeros(18)
    b[17] = 1
    for m in range(1,9):
        for s in range(17-2*m):
            a = zeros(18)
            a[s:s+2*m+1] = qpow(m)
            cases.append(make_d(a,b))
    assert len(cases) == 64
    return np.stack(cases,axis=1)


def basis(d, expected=None):
    # 34 ordinary input coordinates, the carried scalar, and a zero.
    # Inactive entries reduce to zero. No selector is supplied to S3.
    m = d.shape[1]
    sig = hashlib.sha256()
    largest = Counter()
    ordinary = Counter()
    active = 0
    for start in range(0,m,32):
        sl = slice(start,min(m,start+32))
        block = d[:,sl]
        s = j.first(block)//2
        active += int((2*(17-s)+1).sum())
        dd = np.repeat(block,36,axis=1)
        w = np.tile(np.eye(35,36,dtype=Z),(1,len(s)))
        w[np.arange(35)[:,None] < 2*np.repeat(s,36)] = 0
        w[:34:2] ^= M(root[dd[1:35:2]],w[-1])
        w[-1] = M(w[-1],root[dd[-1]])
        p = sq(w)
        k, y, tr, _ = roundtrip(dd,p,True)
        ku, yu, tu, _ = roundtrip(dd,p,2)
        equal(k,ku)
        equal(y,yu)
        equal(tr,tu)
        kk, yy, tr0, _ = roundtrip(dd,p,False)
        equal(k,kk)
        equal(y,yy)
        equal(tr,np.repeat(tr[:,::36],36,axis=1))
        equal(tr0,np.repeat(tr0[:,::36],36,axis=1))
        if expected is not None:
            equal(tr[:,::36],expected[:,sl])
        largest.update(count_arr(tr[:,::36].max(axis=0)))
        ordinary.update(count_arr(tr0[:,::36].max(axis=0)))
        sig.update(j.canonical_bytes(np.vstack((dd,k))))
    return dict(pairs=m, columns=36*m, independent_active_columns=active,
                largest_literal_by_pair=dict(largest),largest_cancelled_by_pair=dict(ordinary),
                DK_SHA256=sig.hexdigest(), failed=0)


def directed_tests():
    valid, profile = supports()
    synth, spec = synthetic()
    cells = {(i,int(h)) for row in spec.T for i,h in enumerate(row) if h}
    assert cells == {(i,h) for i in range(18) for h in range(1,19-i)}
    out = dict(valid=profile, valid_basis=basis(valid), artificial_R11=basis(old_multiple()),
               artificial_all_cells=basis(synth,spec), different_cells=len(cells),
               artificial_scope='Algebraic polynomials only. No split-support assertion for the 64+171 cases.')
    print('VERIFIED extra pairs', len(valid[0]), 64, len(synth[0]), 'all (index,width)',len(cells),flush=True)
    return out



def affine_cut(rows, payload):
    """Check keeping a reusable two-word reciprocal at the q-shift cut.
    As in R14/R24, lower bound only when all named signals must be
    simultaneously available by affine maps. No gate synthesis.
    """
    ids = []
    for pos in range(678,len(rows),4096):
        sl = slice(pos, min(pos+4096,len(rows)))
        v = rows[sl,:2].any(axis=1)
        ids.extend((np.flatnonzero(v)+pos).tolist())
        if len(ids) >= 2048:
            break
    ids = np.asarray(ids[:2048],dtype=Z)
    assert len(ids) == 2048
    d = rows[ids,:36].T.astype(Z)
    p = payload[ids].T.astype(Z)
    assert (j.first(d)//2 == 0).all()
    b = root[d[1::2]]
    c = zeros(19,len(ids))
    c[:18] = root[d[::2]] ^ M(KAPPA,b)
    c[1:] ^= b
    u = root[p[::2]]
    v = zeros(18,len(ids))
    v[:17] = root[p[1::2]]
    at_q(c,False)
    norm = sq(c[0]) ^ M(c[0],c[1]) ^ Dmul[sq(c[1])]
    assert norm.all()
    pair = M(np.stack((c[0]^c[1],c[1])), I[norm])
    at_q(c,True)

    def cut():
        pivots = {}
        def add(m):
            while m:
                bit = m.bit_length()-1
                if bit not in pivots:
                    pivots[bit] = m
                    break
                m ^= pivots[bit]
        add((1 << len(ids))-1)
        def insert(arr):
            words = np.ascontiguousarray(arr,dtype='<u2')
            bits = np.unpackbits(words.view(np.uint8).reshape(len(arr),len(ids),2),axis=-1,bitorder='little')
            planes = np.packbits(bits[:,:,:12].transpose(0,2,1),axis=2,bitorder='little')
            for plane in planes.reshape(-1,len(ids)//8):
                add(int.from_bytes(plane,'little'))
        for field in (c,b,u,v):
            insert(field)
        base = len(pivots)-1
        insert(pair)
        both = len(pivots)-1
        return dict(state=base, extra_reciprocal=both-base, simultaneous=both)

    pre = cut()
    twist(c,(b,u,v),False,power=1)
    post = cut()
    twist(c,(b,u,v),True,power=1)
    # Re-run the same cut with the determinant-preserving scale change.
    gauge(c,b,False)
    at_q(c,False)
    pair = np.stack((c[0]^c[1],c[1]))
    equal(pair, M(pair,I[sq(c[0]) ^ M(c[0],c[1]) ^ Dmul[sq(c[1])]]))
    at_q(c,True)
    twist(c,(b,u,v),False,power=1,unit=True)
    scaled = cut()
    assert scaled['extra_reciprocal'] == 0
    twist(c,(b,u,v),True,power=1,unit=True)
    gauge(c,b,True)
    equal(b,root[d[1::2]])
    equal(u,root[p[::2]])
    equal(v[:17],root[p[1::2]])
    assert not v[-1].any()
    c[1:] ^= b
    equal(c[:18] ^ M(KAPPA,b),root[d[::2]])
    assert not c[-1].any()
    result = dict(sample='First 2048 weighted s=0 inputs, fixed order', last_index=int(ids[-1])-678,
                  DP_sha256=hashlib.sha256(j.canonical_bytes(np.vstack((d,p)))).hexdigest(),
                  before_first_shift=pre, after_first_shift=post, norm_one_after_first_shift=scaled, ceiling=889,
                  scope='Affine recovery of c, shifted b,U,V and both components of (c mod q)^-1. One free constant.')
    print('VERIFIED affine ranks',pre,post,scaled,flush=True)
    return result


def rotation_certificate():
    """Standalone word option for the norm-one pivot. No gate accounting.

    A parameter t holds (a+1)/b with denominator one at b=0. In that case
    norm one forces a=1. The exceptional shear must disappear as well.
    """
    t = np.arange(4096, dtype=Z)
    denom = sq(t) ^ t ^ DELTA
    assert denom.all()
    b = np.append(I[denom], np.int32(0)).astype(Z)
    a = np.append(M(I[denom],t)^1, np.int32(1)).astype(Z)
    assert len(set((a*4096 + b).tolist())) == 4097
    assert ((sq(a) ^ M(a,b) ^ Dmul[sq(b)]) == 1).all()
    nonzero = (b != 0).astype(Z)
    unit = b ^ (1 ^ nonzero)
    t = M(a ^ 1,I[unit])
    equal(M(t,unit) ^ 1, a)
    # Rightmost elementary matrix acts first. For b=0, both coefficients
    # are t and the two upper shears cancel.
    for i in range(2):
        f = zeros(2,len(a))
        f[i] = 1
        g = f.copy()
        field_q(g,a^b,b)
        f[0] ^= M(t,f[1])
        f[1] ^= M(b,f[0])
        f[0] ^= M(t ^ nonzero,f[1])
        equal(f,g)
        f[0] ^= M(t ^ nonzero,f[1])
        f[1] ^= M(b,f[0])
        f[0] ^= M(t,f[1])
        assert (f[i] == 1).all() and not f[1-i].any()
    return dict(units=4097, basis_columns=8194, zero_second_component=1,failed=0,
                scope='Standalone word option. Three shears using t=(a+1)/(b or 1), b, t+[b!=0]. The full passes still use extension products.')

def main():
    proof = rank_proof()
    rotation = rotation_certificate()
    rows, payload = j.dw.data()
    source = j.data6()
    assert all(not x.flags.writeable for x in (rows,payload,source))
    assert rows.shape == (103078,106) and payload.shape == (103078,35)
    cut = affine_cut(rows,payload)
    ref = read_json(LAB/'free_width_arch_24'/'max_twisted'/'receipt.json')['VERIFIED']['cohorts']
    reports, costs = {}, {}
    start = 0
    for name,length in (('historical',14),('directed',664),('weighted',102400)):
        reports[name], costs[name] = common_batch(name,start,length,rows,payload,source,ref[name])
        start += length
    assert start == 103078
    extra = directed_tests()
    proj = accounting(costs)
    ver = dict(license=LICENSE,scope='Fixed public VQCC DQI. Three field-word programs, no gates or phase.',
        interface='D*,P* to D*,canonical K and back from D*,K alone. Independent R10 Bezout and 70 moments.',
        affine_cut=cut, norm_one_rotation=rotation, inputs=start, cohorts=reports, additional=extra, public_rank_certificate=proof,
        comparison='Every literal normal-index and block-length count, both outputs and the five dataset hashes match R24.',
        norm_one=dict(rows=start,same_as_literal=['D,K','L','pivot trace','returned D,P','additional bases'],
                      scale_erased=True, reciprocal_is_conjugate=True),
        stored_r=False,stored_sigma=False,second_payload_pair=False,
        provenance={'arithmetic_and_read_only_data':'../../free_width_arch_11/chair/fold.py',
                    'external_frames':'../../free_width_arch_09/chair/dual35.py',
                    'independent_pair_apply':'../../free_width_arch_10/chair/no_projection.py',
                    'block_Bezout':'../../free_width_arch_10/max_fuse/REPORT.md',
                    'predecessor':'../../free_width_arch_24/max_twisted/REPORT.md',
                    'exception_inputs':'../../free_width_arch_12/receipts/{exceptional,second_support}.json'})
    hand = dict(license=LICENSE,build=False,net_saving=None,new_score=None,
        exact_Q=None,exact_T=None,HMR=None,target_achieved=False,runner=r'python -I -B ..\guard.py check.py',
        technique='Act by inverse Bez(c,b/q^17) on the q^-17 shifted rows, quotient blocks in the old denominator slots. Normalize the q norm by the equal leaders to remove the stored reciprocal, or cancel the twist before elimination.',
        affine_cut=cut,norm_one_rotation=rotation,rows=start,weighted=reports['weighted']['by_route'],weighted_SHA256=reports['weighted']['SHA256'],
        additional=dict(split=45,R12=8,algebraic=235,columns=10080,cells=171),
        projected=proj,obstruction='Only the separate 17 one-place shifts are ruled out at the stated tariff. Coherent variable-width pivots and physical cleanup remain open.')
    for file,value in [('receipt.json',dict(VERIFIED=ver,PROJECTED=proj)),('handoff.json',hand)]:
        Path(file).write_text(json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    for route,info in proj['path_envelopes'].items():
        print('PROJECTED',route,info['tensor']['max_over_compositions'],flush=True)
    print('VERIFIED records saved',flush=True)


if __name__ == '__main__':
    main()
