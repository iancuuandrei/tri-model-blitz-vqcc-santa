# SPDX-License-Identifier: Apache-2.0
r"""A direct projective Padé chart for the fixed 70 public DQI moments.

Only the guard in the parent directory should run this script. The word
algorithm does not call an earlier converter. Old maps are test targets only.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import sys
import hashlib
import json
import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "free_width_arch_11" / "chair"))
import fold as j

N, K, Z = 35, 2048, np.int32
mul, sq, inv = j.mul, j.sq, j.I
kr = mul(K, np.arange(4096, dtype=Z))
R13 = LAB / "free_width_arch_13" / "receipts"


def check(u, v):
    assert u.shape == v.shape and np.array_equal(u, v), (
        u.shape, v.shape, np.argwhere(u != v)[:3])


def zero(k, n):
    return np.zeros((k, n), dtype=Z)


def groups(a):
    for k in np.unique(a):
        yield int(k), np.flatnonzero(a == k)


def first(x):
    if not len(x):
        return np.zeros(x.shape[-1], Z)
    nz = x != 0
    return np.where(nz.any(axis=0), np.argmax(nz, axis=0), len(x))


def ext(c, d):
    a, b = c[..., 0, :], c[..., 1, :]
    u, v = d[..., 0, :], d[..., 1, :]
    au = mul(a, u)
    return np.stack((au ^ kr[mul(b, v)], au ^ mul(a ^ b, u ^ v)), axis=-2)


def recip(c):
    a, b = c
    norm = sq(a) ^ mul(a, b) ^ kr[sq(b)]
    assert norm.all()
    return mul(np.stack((a ^ b, b)), inv[norm])


def prod(a, b):
    if len(b) > len(a):
        return prod(b, a)
    out = zero(len(a) + len(b) - 1, a.shape[-1])
    for h, row in enumerate(b):
        out[h:h+len(a)] ^= mul(a, row)
    return out


def qpow(a, k):
    for _ in range(k):
        t = zero(len(a)+2, a.shape[1])
        t[:-2] ^= kr[a]
        t[1:-1] ^= a
        t[2:] ^= a
        a = t
    return a


def divq(a, k):
    # Exact on the determinant-certified columns. No low word may be lost.
    a = a.copy()
    for _ in range(k):
        for h in range(len(a)-1, 1, -1):
            a[h-1] ^= a[h]
            a[h-2] ^= kr[a[h]]
        assert not a[:2].any()
        a = a[2:]
    return a


def linear(m, x):
    y = zero(len(m), x.shape[1])
    for i, row in enumerate(m):
        ix = np.flatnonzero(row)
        y[i] = np.bitwise_xor.reduce(mul(row[ix, None], x[ix]), axis=0)
    return y


def inverted(m):
    n = len(m)
    y = np.hstack((m, np.eye(n, dtype=Z)))
    for i in range(n):
        k = i + int(np.flatnonzero(y[i:, i])[0])
        y[[i, k]] = y[[k, i]]
        y[i] = mul(y[i], inv[y[i, i]])
        x = y[:, i:i+1].copy()
        x[i] = 0
        y ^= mul(x, y[i])
    check(y[:, :n], np.eye(n, dtype=Z))
    return y[:, n:]


@cache
def h_matrix():
    qn = qpow(np.ones((1, 1), Z), N)[:, 0]
    h = zero(2*N, 2*N)
    for k in range(2*N):
        h[:2*N-k, k] = qn[k+1:]
    return h


@cache
def chart(k):
    # Column j is (theta + bar(theta)t)^j (1+t)^(k-j).
    # In a degree k polynomial coefficients in opposite positions are conjugate.
    if not k:
        return np.array([[1], [0]], dtype=Z)
    old = chart(k-1).reshape(k, 2, k)
    new = np.zeros((k+1, 2, k+1), Z)
    new[:-1, :, :k] ^= old
    new[1:, :, :k] ^= old
    r = old[:, :, -1:]
    p = ext(r, np.array([[0], [1]], Z))
    new[:-1, :, k:] ^= p
    new[1:, :, k:] ^= p ^ r
    return new.reshape(2*k+2, k+1)


def hat(a):
    if not len(a):
        return np.zeros((0, 2, a.shape[1]), Z)
    return linear(chart(len(a)-1), a).reshape(len(a), 2, -1)


@cache
def dmap(h):
    assert h & 1
    return inverted(chart(h)[:h+1])


@cache
def jet_matrix():
    # S=H(X(t))/(1+t). H has grade 69. Divide its homogenization
    # by (1+t)^70, modulo t^35. The inverse represents all 70 moments.
    h = linear(chart(2*N-1)[:2*N], h_matrix()).reshape(N, 2, 2*N)
    for _ in range(2*N):
        h = np.bitwise_xor.accumulate(h, axis=0)
    return h.reshape(2*N, 2*N)


@cache
def unjet():
    return inverted(jet_matrix())


def jets(raw):
    return linear(jet_matrix(), raw).reshape(N, 2, -1)


def unjets(s):
    return linear(unjet(), s.reshape(2*N, -1))


def divseries(num, den, n):
    # Only the output is extended, in increasing degree. Unit input required.
    out = np.zeros((n, 2, den.shape[-1]), Z)
    out[:min(len(num), n)] = num[:n]
    if n:
        scale = recip(den[0])
        for k in range(n):
            out[k] = ext(out[k], scale)
            b = min(len(den), n-k)
            if b > 1:
                out[k+1:k+b] ^= ext(den[1:b], out[k])
    return out


def expansion(d, a, n):
    return divseries(hat(a), hat(d), n)


def clock_defect(dhat, s, k):
    # Coefficient k of Dhat*S+Ahat for k>=grade(D). No Ahat term.
    assert k >= len(dhat)-1
    return np.bitwise_xor.reduce(ext(dhat, s[k-len(dhat)+1:k+1][::-1]), axis=0)


def quotient_at_jump(dhat, s, i, e, lead):
    # A single local polynomial in X, no prefix factor list.
    z = np.zeros((e+1, 2, s.shape[-1]), Z)
    for k in range(e+1):
        r = lead if not k else clock_defect(dhat, s, i+e+k)
        b = min(len(dhat), e+1-k)
        z[k:k+b] ^= ext(dhat[:b], r)
    if not e:
        return linear(dmap(1), recip(z[0]))
    one = np.zeros((1, 2, s.shape[-1]), Z)
    one[0, 0] = 1
    return linear(dmap(2*e+1), divseries(one, z, e+1).reshape(2*e+2, -1))


def grow(d, a, g, b, delta, e):
    """The first column stays in *target* order at every visit."""
    i, w = len(a), d.shape[-1]
    if i:
        nd = prod(d, delta) ^ qpow(g, e+1)
        na = prod(a, delta) ^ qpow(b, e+1)
    else:
        nd = delta.copy()
        na = qpow(np.ones((1, w), Z), e)
    return nd, na, qpow(d, e), qpow(a, e)


def bez_solve(p, r, z):
    """p*y + r*x = z, grade bounds a,b. No q-digit or anticipation.

    Pad ordinary binary operations separately from the F ledger. Never use a
    leading scalar without proving it is nonzero, even for deficient prefixes.
    """
    a, b, w = len(p)-1, len(r)-1, p.shape[-1]
    assert len(z) == a+b and ((p[-1] | r[-1]) != 0).all()
    if not a:
        assert p[0].all()
        return mul(z, inv[p[0]]), zero(0, w)
    if not b:
        assert r[0].all()
        return zero(0, w), mul(z, inv[r[0]])
    # Shorten a deficient column first. For two full columns shorten
    # the taller one. Only the retained column needs a nonzero pivot.
    swap = (r[-1] == 0) | ((a < b) & (p[-1] != 0))
    y, x = zero(b, w), zero(a, w)
    for flip, ix in groups(swap):
        if flip:
            x[:, ix], y[:, ix] = shorten(r[:, ix], p[:, ix], z[:, ix])
        else:
            y[:, ix], x[:, ix] = shorten(p[:, ix], r[:, ix], z[:, ix])
    return y, x


def shorten(p, r, z):
    a, b = len(p)-1, len(r)-1
    assert r[b].all()
    t = inv[r[b]]
    u, v = mul(p[a], t), mul(z[-1], t)
    if a >= b:
        p[a-b:] ^= mul(r, u)
    assert not p[-1].any()
    z[a-1:] ^= mul(r, v)
    assert not z[-1].any()
    y, x = bez_solve(p[:-1], r, z[:-1])
    x = np.vstack((x, v))
    if a >= b:
        x[a-b:] ^= mul(y, u)
    return y, x


def companion(d, a):
    """Unique (G,B) of grades i-1,i-2, with A G + D B = q^(i-1)."""
    i, w = len(a), d.shape[1]
    if not i:
        return zero(0, w), zero(0, w)
    z = qpow(np.ones((1, w), Z), i-1)
    b, g = bez_solve(d.copy(), a.copy(), z.copy())
    check(prod(a, g) ^ prod(d, b), z)
    return g, b


def clear_jump(g):
    # The order at theta equals the q-adic order for F polynomials.
    return first(hat(g).any(axis=1))


def projective(d, a):
    k = d[-1].copy()
    k[k == 0] = a[-1, k == 0] if len(a) else 0
    assert k.all()
    return mul(np.vstack((d, a)), inv[k])


def pack(d, a, tail):
    z = np.vstack((d, a, tail.reshape(2*len(tail), d.shape[-1])))
    assert len(z) == 71
    return z


def read_pair(board, i):
    return board[:i+1], board[i+1:2*i+1]


def at_boundary(log, i, ix, board):
    # Logs are optional CPU assertions and never feed a value to the map.
    if log is None:
        return
    if i not in log:
        log[i] = ([], [])
    log[i][0].append(ix.copy())
    log[i][1].append(board.astype(np.uint16))


def signature(log):
    out = {}
    for i, (indices, states) in log.items():
        ix = np.concatenate(indices)
        order = np.argsort(ix)
        x = np.hstack(states)[:, order].astype(Z)
        d, a = read_pair(x, i)
        check(projective(d, a), x[:2*i+1])
        y = x
        out[i] = (ix[order].tolist(), hashlib.sha256(j.canonical_bytes(y)).hexdigest())
    return out



def norm(x):
    a, b = x
    return sq(a) ^ mul(a, b) ^ kr[sq(b)]


def bar(x):
    return np.stack((x[0] ^ x[1], x[1]))


@cache
def pairmap():
    return inverted(chart(2)[:3])


def two_data(dh, g, s, i, r, sigma):
    # The local rational quotient begins P/sigma^2 + t W/sigma^2.
    # No division and no materialization of the quotient or either digit.
    v = clock_defect(dh, s, i+1)
    if i:
        p = ext(dh[0], r)
        g0 = linear(chart(i-1)[:2], g)
        z = ext(dh[1], r) ^ ext(dh[0], v)
        P = mul(sigma, p)
        W = mul(sigma, z) ^ ext(p, ext(g0, r))
    else:
        p, P, W = r, r, v
    x = bar(P)
    a = ext(P, bar(W)) ^ np.stack((sq(x[0]) ^ kr[sq(x[1])], sq(x[1])))
    c = norm(P) ^ norm(W)
    b = ext(a, P)
    U = linear(pairmap(), mul(sq(sigma), np.vstack((a, c))))
    V = linear(dmap(1), b)
    J = linear(dmap(1), x)
    return a.any(axis=0), U, V, J, norm(p), mul(sigma, norm(a))


def pair_grow(d, a, g, b, u, v, h, k):
    if not len(a):
        return u, v, h, k[None]
    def row(f, y):
        return (prod(f, u) ^ qpow(prod(y, v), 1),
                prod(f, h) ^ qpow(mul(y, k), 1))
    nd, ng = row(d, g)
    na, nb = row(a, b)
    return nd, na, ng, nb


def one_grow(d, a, g, b, dh, r, sigma):
    # One regular projective step. Used after odd boundaries and when
    # a two-place update has a singular high equation.
    p = ext(dh[0], r)
    k = norm(p)
    u = linear(dmap(1), mul(bar(p), sigma))
    if len(a):
        nd = prod(d, u) ^ qpow(mul(g, k), 1)
        na = prod(a, u) ^ qpow(mul(b, k), 1)
    else:
        nd, na = u, k[None]
    return nd, na, d, a, mul(sigma, k)


def pair_step_inverse(d, a, g, b):
    # At even grade, when ord G=0, compute the preceding (scaled)
    # companion instead of a second Bézout solve. Decide if the last
    # two steps are both simple by a unit test on that column.
    assert len(a) >= 2 and len(a) % 2 == 0
    v = linear(chart(len(d)-1)[:2], d)
    t = linear(chart(len(g)-1)[:2], g)
    delta = linear(dmap(1), ext(v, recip(t)))
    c = divq(d ^ prod(g, delta), 1)
    z = divq(a ^ prod(b, delta), 1)
    return clear_jump(c) == 0, c, z


def forward(raw, thin=False, log=None, fused=True, opened=None):
    """The compact path rederives BOTH optional caches at every transition.

    board contains real first-column coefficients followed by *untouched*
    complex moments. Equal branch lengths are gathered only to vectorize.
    """
    if opened is not None:
        assert raw is None and not thin and fused
        y, z, f = opened
        w = y.shape[1]
        a0, b0, c0 = y[2:4], y[:2], y[-1]
        # Only the actual output pins enter here. Expansion of the local
        # chart fills the redundant CPU cache. The regular lane takes
        # D_2,A_2 from the first-column pins without extracting q digits.
        u0 = recip(a0)
        r0 = ext(u0, b0)
        r0[:, f] = 0
        v0 = ext(u0, bar(b0) ^ mul(c0, r0))
        board = np.vstack((np.ones((1, w), Z), r0, v0, y[4:-1]))
    else:
        w = raw.shape[1]
        board = np.vstack((np.ones((1, w), Z), linear(jet_matrix(), raw)))
    if not thin:
        s0 = board[1:].reshape(N, 2, w).copy()
        gc, bc = zero(N, w), zero(N-1, w)
        scales = np.ones(w, Z)
    idx = np.zeros(w, Z)
    out = zero(71, w)
    hist = Counter()
    count = Counter()
    if opened is not None:
        k = np.flatnonzero(~z)
        board[:3, k] = linear(pairmap(), np.vstack((a0, c0))[:, k])
        board[3:5, k] = linear(dmap(1), b0[:, k])
        gc[:2, k] = linear(dmap(1), bar(r0[:, k]))
        bc[0, k] = norm(r0[:, k])
        scales[k] = norm(a0[:, k])
        idx[k] = 2
        hist[1] += 2*len(k)
        count["forward_visits"] += len(k)
        count["direct_pairs"] += len(k)
        count["gate_regular"] += len(k)
        count["gate_bypass"] += w-len(k)
    for i in range(N+1):
        ix = np.flatnonzero(idx == i)
        if not len(ix):
            continue
        x = board[:, ix]
        d, a = read_pair(x, i)
        assert ((d[-1] | (a[-1] if i else 0)) != 0).all()
        count["infinity_deficient_D"] += int((d[-1] == 0).sum())
        count["intermediate_X_factor_D"] += int((d[0] == 0).sum())
        at_boundary(log, i, ix, x)
        if thin:
            g, b = companion(d, a)
            tail = x[2*i+1:].reshape(N-i, 2, len(ix))
            s = np.concatenate((expansion(d, a, i), tail))
            sig = np.ones(len(ix), Z)
        else:
            g, b = gc[:i, ix], bc[:max(i-1, 0), ix]
            s = s0[:, :, ix]
            sig = scales[ix]
            assert sig.all()
        dh = hat(d)
        assert dh[0].any(axis=0).all()
        active = np.arange(len(ix))
        for e in range(N-i):
            if not len(active):
                break
            lead = clock_defect(dh[:, :, active], s[:, :, active], i+e)
            nz = lead.any(axis=0)
            k = active[nz]
            active = active[~nz]
            if not len(k):
                continue
            h = 2*e + 1
            if i+h > N:
                raise ValueError("defect beyond remaining precision")
            def install(take, width, nd, na, ng, nb, new_scale):
                dest = ix[take]
                l = i+width
                board[:2*l+1, dest] = projective(nd, na) if thin else np.vstack((nd, na))
                if not thin:
                    gc[:l, dest] = ng
                    bc[:l-1, dest] = nb
                    scales[dest] = new_scale
                idx[dest] = l
                count["forward_visits"] += len(take)
                count["jump_clocks"] += int(width > 2)*len(take)
                if width == 2:
                    count["direct_pairs"] += len(take)
                    hist[1] += 2*len(take)
                else:
                    hist[width] += len(take)

            r = lead[:, nz]
            if fused and e == 0:
                if i % 2 == 0 and i+2 <= N:
                    ok, u, v, j1, c, scale = two_data(
                        dh[:, :, k], g[:, k], s[:, :, k], i, r, sig[k])
                    m = k[ok]
                    if len(m):
                        install(m, 2, *pair_grow(
                            d[:, m], a[:, m], g[:, m], b[:, m],
                            u[:, ok], v[:, ok], j1[:, ok], c[ok]), scale[ok])
                    k, r = k[~ok], r[:, ~ok]
                    count["singular_second"] += len(k)
                if len(k):
                    install(k, 1, *one_grow(d[:, k], a[:, k], g[:, k], b[:, k],
                                             dh[:, :, k], r, sig[k]))
            else:
                delta = quotient_at_jump(dh[:, :, k], s[:, :, k], i, e, r)
                install(k, h, *grow(d[:, k], a[:, k], g[:, k], b[:, k],
                                     mul(delta, sig[k]), e), sig[k])
        if len(active):
            # All remaining defects are zero. Replace the now predictable
            # raw tail by X padding. A D zero at X=0 is outside the promise.
            if not d[-1, active].all() or not d[0, active].all():
                raise ValueError("locator at zero or infinity")
            dest = ix[active]
            out[N-i:N+1, dest] = d[:, active]
            out[2*N-i+1:, dest] = a[:, active]
            idx[dest] = -1
            count["total_degree"] += i*len(active)
            count["idle_digits"] += (N-i)*len(active)
    assert (idx == -1).all() and out[N].all()
    return (out if thin else mul(out, inv[out[N]])), hist, count


def reverse_thin(out, log=None):
    """Input is the final pair ONLY. No scales, stopping times or flags."""
    w = out.shape[1]
    pad = first(out[:N+1])
    assert (pad <= N).all()
    board = zero(71, w)
    idx = N-pad
    hist = Counter()
    for h, ix in groups(pad):
        n = N-h
        assert not out[N+1:N+1+h, ix].any()
        d, a = out[h:N+1, ix], out[N+1+h:, ix]
        board[:, ix] = pack(d, a, expansion(d, a, N)[n:])
    for n in range(N, 0, -1):
        ix = np.flatnonzero(idx == n)
        if not len(ix):
            continue
        x = board[:, ix]
        at_boundary(log, n, ix, x)
        d, a = read_pair(x, n)
        g, b = companion(d, a)
        for e, loc in groups(clear_jump(g)):
            i = n - (2*e+1)
            assert i >= 0
            old = divq(g[:, loc], e), divq(b[:, loc], e)
            recovered = expansion(d[:, loc], a[:, loc], n)
            hist[2*e+1] += len(loc)
            if not e and n % 2 == 0:
                ok, c, z = pair_step_inverse(d[:, loc], a[:, loc], *old)
                k = ix[loc[ok]]
                board[:2*n+1, k] = np.vstack((projective(c[:, ok], z[:, ok]),
                                                recovered[-2:, :, ok].reshape(4, -1)))
                idx[k] = n-2
                hist[1] += len(k)
                loc, old = loc[~ok], (old[0][:, ~ok], old[1][:, ~ok])
                recovered = recovered[:, :, ~ok]
            k = ix[loc]
            if len(k):
                head = recovered[i:]
                board[:2*n+1, k] = np.vstack((projective(*old), head.reshape(2*(n-i), -1)))
                idx[k] = i
    assert not idx.any() and board[0].all()
    assert (board[0] == 1).all()
    at_boundary(log, 0, np.arange(w), board)
    return unjets(board[1:].reshape(N, 2, w)), hist


def reverse(out):
    # Composition of the inverse charts: all newly exposed fragments are
    # restrictions of the *same* ratio. Cancel common X padding in the jet.
    d, a = out[:N+1], out[N+1:]
    return unjets(expansion(d, a, N))


def synthetic():
    # R12 max_bridge endpoint prescription, sampled directly from residues.
    # Return intended orders for the first/last q jumps as independent tests.
    spec = [(m, e, side) for m in range(1, N+1) for e in range((m+1)//2)
            for side in (0, 1)]
    raw = zero(2*N, len(spec))
    for m, k in groups(np.array([a for a, _, _ in spec], Z)):
        exps = np.array([N-spec[l][1] if not spec[l][2]
                         else N+1-m+spec[l][1] for l in k], Z)
        roots = np.arange(1, m+1, dtype=Z)
        den = np.ones(m, Z)
        for t in roots:
            den = mul(den, np.where(roots == t, 1, roots ^ t))
        q = sq(roots) ^ roots ^ K
        p = np.ones((N+1, m), Z)
        for l in range(N):
            p[l+1] = mul(p[l], q)
        v = inv[mul(den, p[exps])]
        for l in range(2*N):
            raw[l, k] = np.bitwise_xor.reduce(v, axis=1)
            v = mul(v, roots)
    return raw, spec


def missed():
    samples = json.loads((R13 / 'distribution.json').read_text(encoding="utf-8-sig"))
    entries = samples['VERIFIED']['examples']
    raw = zero(2*N, len(entries))
    for k, row in enumerate(entries):
        r = np.array(row['roots'], Z)
        x = np.array(row['amplitudes'], Z)
        for l in range(2*N):
            x = mul(x, r)
            raw[l, k] = np.bitwise_xor.reduce(x)
    return raw


def validate_pair(raw, pair, dd, pp):
    d, a = pair[:N+1], pair[N+1:]
    scale = mul(d[-1], inv[dd[-1]])
    check(d, mul(dd, scale))
    want = qpow(mul(pp, scale), N) ^ prod(linear(h_matrix(), raw), d)
    assert not want[N:].any()
    check(a, want[:N])



@cache
def vandermonde(n):
    v = np.ones((n, n), Z)
    for k in range(1, n):
        v[k] = mul(v[k-1], np.arange(n, dtype=Z))
    return v, inverted(v)


def elin(a, x):
    return linear(a, x.reshape(len(x), -1)).reshape(len(a), 2, -1)


def inverse_middle(pair, ledger):
    # A single denominator solve. The cross blocks are transposed
    # Vandermonde products on F-points, independently of support or jumps.
    d = hat(pair[:N+1])
    out = hat(pair[N+1:])
    c = recip(d[0])
    ledger['IE'] += 1

    def solve(i, n):
        if n == 1:
            out[i] = ext(c, out[i])
            ledger['E'] += 1
            return
        k = n//2
        solve(i, k)
        v, vi = vandermonde(n-1)
        x = elin(v[:k].T, out[i:i+k][::-1])
        y = elin(vi, d[1:n])
        out[i+k:i+n] ^= elin(v[:n-k], ext(x, y))
        ledger['E'] += n-1
        solve(i+k, n-k)

    solve(0, N)
    return unjets(out)


@cache
def local_h(n):
    x = chart(2*n-1)[:2*n].reshape(n, 2, 2*n)
    for _ in range(2*n):
        x = np.bitwise_xor.accumulate(x, axis=0)
    return inverted(x.reshape(2*n, 2*n))


def middle_check(board, i, h=2):
    # Lower bound on high coefficients starts exactly at X^i. The low
    # i positions of H do not enter the product above degree 2i-1.
    d, a = read_pair(board, i)
    n = i+h
    s = np.concatenate((expansion(d, a, i), board[2*i+1:2*n+1].reshape(h, 2, -1)))
    high = linear(local_h(n)[i:], s.reshape(2*n, -1))
    v, vi = vandermonde(2*n)
    z = linear(vi.T, mul(linear(v[:len(d)].T, d), linear(v[:len(high)].T, high)))
    # z represents D*(H div X^i). Restore X^i for long division.
    # The omitted product has degree below 2i and has zero quotient.
    z = np.vstack((zero(i, z.shape[1]), z))
    for _ in range(i):
        for k in range(len(z)-1, 1, -1):
            z[k-1] ^= z[k]
            z[k-2] ^= kr[z[k]]
        z = z[2:]
    # (1+t)^(-i-1) * Z(X(t)), with grade i+2h-1 for Z.
    t = linear(chart(len(z)-1)[:2*h], z).reshape(h, 2, -1)
    for _ in range(2*n):
        t = np.bitwise_xor.accumulate(t, axis=0)
    dh = hat(d)
    for k in range(h):
        check(t[k], clock_defect(dh, s, i+k))
    return 2*n


def f_planes(x):
    return [int.from_bytes(b, 'little') for b in np.packbits(
        ((x[:, None, :] >> np.arange(12, dtype=Z)[None, :, None]) & 1)
        .reshape(12*len(x), -1), axis=1, bitorder='little')]


def rank(columns):
    pivots = {}
    for x in columns:
        while x:
            k = x.bit_length()
            if k not in pivots:
                pivots[k] = x
                break
            x ^= pivots[k]
    return len(pivots)


def rank_check(log, samples):
    # Measurements at canonical 71-word compact boundaries. A linear
    # combination may include the upper raw tail and a constant.
    states = {}
    masks = [(1 << samples)-1]
    mids = {}
    for i, (indices, boards) in log.items():
        ids = np.concatenate(indices)
        assert np.array_equal(ids, np.arange(samples))
        x = np.hstack(boards).astype(Z)
        if i < 34:
            mids[str(i)] = middle_check(x[:, :48], i)
        states[i] = masks + f_planes(x)
    assert sorted(states) == list(range(0, 35, 2))+[35]
    ranks = {k: rank(x) for k, x in states.items()}
    legs = []
    for span in (2, 4):
        path = list(range(0, 35, span)) + [35]
        for i, k in zip(path, path[1:]):
            # rank after eliminating the common suffix appears explicitly.
            u = rank(states[i]+states[k][1:1+12*(2*k+1)])
            legs.append(dict(span=span, i=i, end=k, start_rank=ranks[i], end_rank=ranks[k],
                             joint=u, f=u-ranks[i], r=u-ranks[k]))
    return dict(sample_count=samples, cuts=legs, middle_windows_on_48=mids)


def cut_price(rows, q):
    out = {}
    for span in (2, 4):
        costs = [sum(42*((max(0, r[k]-(q-852))+11)//12)
                     for r in rows if r['span'] == span) for k in ('f', 'r')]
        out[str(span)] = dict(forward=costs[0], reverse=costs[1], both=sum(costs))
    return out


def numbers(counts):
    return {str(k): int(v) for k, v in sorted(counts.items())}


def audited_compact(x, expected, ranks=False):
    f, r = {}, {}
    y, hist, c = forward(x, True, f)
    check(y, expected)
    back, reverse_hist = reverse_thin(y, r)
    check(back, x)
    assert hist == reverse_hist and signature(f) == signature(r)
    arithmetic = Counter()
    check(inverse_middle(y, arithmetic), x)
    info = dict(rows=x.shape[1], exact_board_matches=x.shape[1]+c['forward_visits'],
                jumps=numbers(hist), return_middle_count=numbers(arithmetic),
                all_canonical=True)
    if ranks:
        info['rank'] = rank_check(f, x.shape[1])
    return info


def singular():
    # Raw synthetics outside the promised interpolation chart. No claim
    # that the tests below recognize all invalid support sets.
    outcomes = {}
    for name in ('late', 'zero_root', 'infinity'):
        if name == 'late':
            s = np.zeros((N, 2, 1), Z)
            s[-1, 0] = 1
        else:
            d = np.array([[0], [1]], Z) if name == 'zero_root' else np.array([[1], [0]], Z)
            s = expansion(d, np.array([[1]], Z), N)
        x = unjets(s)
        for thin in (False, True):
            try:
                forward(x, thin)
            except ValueError as exc:
                assert outcomes.setdefault(name, str(exc)) == str(exc)
            else:
                raise AssertionError(name)
    return outcomes


def unpack_port(pins, offset, w):
    mask = (1 << w)-1
    stream = b''.join(((x >> offset) & mask).to_bytes((w+7)//8, "little") for x in pins)
    bits = np.unpackbits(np.frombuffer(stream, np.uint8).reshape(854, -1),
                         axis=1, bitorder='little')[:, :w]
    words = zero(71, w)
    for k in range(12):
        words ^= bits[k:852:12].astype(Z) << k
    return words, bits[852].astype(bool), bits[853].astype(bool)


def evaluate(pins):
    moment = j.data6()
    rows, p = j.dw.data()
    assert rows.shape == (103078, 106) and p.shape == (103078, 35)
    ref = json.loads((R13 / 'odd.json').read_text(encoding="utf-8-sig"))['VERIFIED']['cohorts']
    out, start, compact = {}, 0, {}
    rank_info = None
    offset = 0
    for name in ('historical', 'directed', 'weighted', 'synthetic', 'missed_draws'):
        real = name in ('historical', 'directed', 'weighted')
        if real:
            src = moment[j.COHORTS[name]]
        elif name == 'synthetic':
            generated, spec = synthetic()
            src = generated.T
        else:
            src = missed().T
        hist, counts = Counter(), Counter()
        hashes = {k: hashlib.sha256() for k in ('raw', 'monic', 'return')}
        held, pairs = [], []
        for lo in range(0, len(src), 2048):
            hi = min(len(src), lo+2048)
            raw = src[lo:hi, :70].T.astype(Z)
            opened = unpack_port(pins, offset, hi-lo)
            offset += hi-lo
            pair, hh, cc = forward(None, opened=opened)
            hist.update(hh)
            counts.update(cc)
            assert (pair[N] == 1).all()
            s_back = expansion(pair[:N+1], pair[N+1:], N)
            for k, item in zip(opened, expected_open(s_back), strict=True):
                check(k, item)
            back = unjets(s_back)
            check(back, raw)
            for k, matrix in zip(hashes, (raw, pair, back)):
                hashes[k].update(j.canonical_bytes(matrix))
            if real:
                sl = slice(start+lo, start+hi)
                validate_pair(raw, pair, rows[sl, :36].T.astype(Z), p[sl].T.astype(Z))
            if name == 'weighted':
                if sum(t.shape[1] for t in held) < 1856:
                    take = np.flatnonzero(pair[0])
                    held.append(raw[:, take])
                    pairs.append(pair[:, take])
            else:
                held.append(raw)
                pairs.append(pair)
        if real:
            start += len(src)
        sha = {k: y.hexdigest() for k, y in hashes.items()}
        assert sha['raw'] == sha['return'] == ref[name]['hashes']['raw']
        assert numbers(hist) == ref[name]['histogram']
        out[name] = dict(rows=len(src), counts=numbers(counts), jumps=numbers(hist),
                         sha256=sha, checked_D_and_twist=real, word_errors=0)
        print('direct', name, len(src), dict(counts), flush=True)
        a, b = np.hstack(held), np.hstack(pairs)
        if name == 'weighted':
            a, b = a[:, :1856], b[:, :1856]
            assert a.shape[1] == 1856
        if name == 'synthetic':
            first_events = first(jets(a).any(axis=1))
            end_events = np.zeros(a.shape[1], Z)
            for pad, idx in groups(first(b[:N+1])):
                g, _ = companion(b[pad:N+1, idx], b[pad+N+1:, idx])
                end_events[idx] = clear_jump(g)
            for i, (m, e, side) in enumerate(spec):
                assert int((end_events if side else first_events)[i]) == e
                assert int(first(b[:N+1, i:i+1])[0]) == N-m
            out[name]['first_orders_verified'] = out[name]['last_orders_verified'] = len(spec)//2
        plain, ph, _ = forward(a, fused=False)
        check(b, plain)
        compact[name] = audited_compact(a, b, name == 'weighted')
        assert numbers(ph) == compact[name]['jumps']
        if name == 'weighted':
            rank_info = compact[name].pop('rank')
        print('compact', name, compact[name]['rows'], flush=True)
    assert start == 103078 and offset == 103732
    return dict(cohorts=out, compact=compact, ranks=rank_info, rejected=singular())



# Standalone gate realization of the first TWO degrees. There are no
# sample-dependent circuit choices. r0, v0 denote the first two jet digits.
# On exceptional inputs this local reversible interface carries two selectors.
sys.path.insert(0, str(LAB / "free_width_arch_12" / "chair"))
import deferred as gt
pt = gt.pt


@cache
def rows_to_jets():
    a = jet_matrix().copy()
    ops = []
    for i in range(2*N):
        k = i + int(np.flatnonzero(a[i:, i])[0])
        if i != k:
            a[[i, k]] = a[[k, i]]
            ops.append(('swap', i, k, 0))
        c = int(a[i, i])
        if c != 1:
            a[i] = mul(a[i], inv[c])
            ops.append(('scale', i, i, c))
        for k in np.flatnonzero(a[:, i]):
            if i != k:
                c = int(a[k, i])
                a[k] ^= mul(a[i], c)
                ops.append(('add', i, int(k), c))
    check(a, np.eye(2*N, dtype=Z))
    return ops[::-1]


def jet_gates(s, w, back=False):
    for op, i, k, c in reversed(rows_to_jets()) if back else rows_to_jets():
        if op == 'swap':
            s.swap(w[i], w[k])
        elif op == 'scale':
            v = gt.linear_ops(c)
            s.apply_linear(w[i], v[::-1] if back else v)
        else:
            gt.axpy(s, w[i], w[k], c)


def mask_add(s, flag, x, y):
    for a, b in zip(x, y, strict=True):
        s.ccx(flag, a, b)


def gbar(s, x):
    gt.add(s, x[1], x[0])


def bar_squared(s, x, back=False):
    if not back:
        gbar(s, x)
        gt.sqrt_words(s, x, True)
    gt.axpy(s, x[1], x[0], K)
    if back:
        gt.sqrt_words(s, x)
        gbar(s, x)


def norm_xor(s, x, z, erase=False):
    if erase:
        pt.payprod(s, x[0], x[1], z)
    else:
        gt.xorprod(s, x[0], x[1], z)
    for y, t in zip(x, pt.norm_columns(), strict=True):
        pt.linear(s, y, z, t, erase)


def divide_gates(s, a, x):
    old = gt.mul_digit(s, a, x, True)
    pt.narrow(s, a, [(x, (old[:12], old[12:]), False, True)], False)


def start_gates(s, r, v):
    # z and f travel with the chart. The raw first digit is a unit iff !f.
    f, z = s.alloc(1), s.alloc(1)
    t = s.alloc(24)
    a = [t[:12], t[12:]]
    gt.zero(s, gt.both(r), f)
    gbar(s, v)
    s.emit_bipartite(gt.both(r), gt.both(v), t, gt.tensor())
    gbar(s, v)
    bar_squared(s, r)
    gt.add(s, gt.both(r), t)
    gt.zero(s, t, z)
    mask_add(s, z, gt.both(r), t)
    bar_squared(s, r, True)
    s.cx(f, t[0])
    c = pt.norm(s, r)
    norm_xor(s, v, c)
    gbar(s, v)
    mask_add(s, f, gt.both(v), gt.both(r))
    gbar(s, v)
    s.swap(t, gt.both(v))
    old_v = s.hmr(t)
    old_r = gt.mul_digit(s, v, r, False)
    return c, z, f, old_r, old_v


def return_gates(s, r, a, book):
    c, z, f, old_r, old_v = book
    divide_gates(s, a, r)
    pt.pay(s, old_r, gt.both(r))
    t = s.alloc(24)
    v = [t[:12], t[12:]]
    # v holds b for the masked correction. It will next hold bar(b)+c*r.
    s.emit_bipartite(gt.both(a), gt.both(r), t, gt.tensor())
    mask_add(s, f, t, gt.both(r))
    gbar(s, v)
    for x, y in zip(r, v, strict=True):
        gt.xorprod(s, c, x, y)
    c_debt = s.hmr(c)
    gt.zero(s, gt.both(r), f)
    s.release(f)
    divide_gates(s, a, v)
    pt.pay(s, old_v, t)
    norm_xor(s, r, c_debt, True)
    norm_xor(s, v, c_debt, True)
    s.settle(c_debt)
    gt.zero(s, gt.both(r), a[0][0])
    bar_squared(s, r)
    mask_add(s, z, gt.both(r), gt.both(a))
    gt.zero(s, gt.both(a), z)
    s.release(z)
    gt.add(s, gt.both(r), gt.both(a))
    bar_squared(s, r, True)
    s.swap(t, gt.both(a))
    debt = s.hmr(t)
    gbar(s, a)
    s.pay_bipartite_hmr(gt.both(r), gt.both(a), debt, gt.tensor())
    s.settle(debt)
    gbar(s, a)


def expected_open(s):
    r, v = s[:2]
    base = bar(ext(r, r))
    a = base ^ ext(r, bar(v))
    z = ~a.any(axis=0)
    f = ~r.any(axis=0)
    a[:, z] ^= base[:, z]
    a[0, f] ^= 1
    assert a.any(axis=0).all()
    x = r.copy()
    x[:, f] ^= bar(v[:, f])
    b = ext(a, x)
    c = norm(r) ^ norm(v)
    # Check that the ordinary side actually encodes V/U and is usable
    # by the first-column map. The two bypasses are tested separately.
    k = ~z
    check(ext(a[:, k], r[:, k]), b[:, k])
    check(ext(a[:, k], v[:, k]) ^ mul(r[:, k], c[k]), bar(b[:, k]))
    return np.vstack((b, a, s[2:].reshape(66, -1), c)), z, f


def bit(x):
    return int.from_bytes(np.packbits(x, bitorder='little'), 'little')


def gate_inputs(short=False):
    # Join packed binary columns, never a dense 840 x shots bit matrix.
    allx, ally, allz, allf = [0]*840, [0]*852, 0, 0
    m, hh, cohorts = 0, hashlib.sha256(), {}
    src = j.data6()
    for name in ('historical', 'directed', 'weighted', 'synthetic', 'missed_draws'):
        if name == 'synthetic':
            rows = synthetic()[0].T
        elif name == 'missed_draws':
            rows = missed().T
        else:
            rows = src[j.COHORTS[name]]
        if short:
            rows = rows[:128]
        report = Counter()
        for lo in range(0, len(rows), 1024):
            x = rows[lo:lo+1024, :70].T.astype(Z)
            y, z, f = expected_open(jets(x))
            hh.update(j.canonical_bytes(x))
            for dst, batch in ((allx, x), (ally, y)):
                for k, u in enumerate(f_planes(batch)):
                    dst[k] |= u << m
            allz |= bit(z) << m
            allf |= bit(f) << m
            m += x.shape[1]
            report['rows'] += x.shape[1]
            report['zero_first'] += int(f.sum())
            report['singular_second_only'] += int((z & ~f).sum())
        cohorts[name] = dict(report)
    return allx, ally, allz, allf, m, hh.hexdigest(), cohorts


def gate_test(short=False):
    x, y, z0, f0, n, sha, cohorts = gate_inputs(short)
    regs = [list(range(12*i, 12*i+12)) for i in range(2*N)]
    s = gt.g.ExactGateSim(x, n, 49, 840)
    before = s.v.copy()
    jet_gates(s, regs)
    linear_ops = dict(s.ops)
    assert s.t_count() == 0
    book = start_gates(s, regs[:2], regs[2:4])
    c, z, f = book[:3]
    assert s.live == 854 and not any(s.v[i] for i in s.spare)
    assert all(s.v[k] == y[i] for i, k in enumerate(list(range(840))+c))
    assert s.v[z if isinstance(z, int) else z[0]] == z0
    assert s.v[f if isinstance(f, int) else f[0]] == f0
    port = tuple(s.v[k] for k in list(range(840))+c) + (
        s.v[z if isinstance(z, int) else z[0]], s.v[f if isinstance(f, int) else f[0]])
    mid, ops, a = s.next_mid, s.ops.copy(), s.t_count()
    pending = len(s.hmr_targets)
    phase = gt.ag.phase_probe(s, 840)
    after = s.ops.copy()
    return_gates(s, regs[:2], regs[2:4], book)
    jet_gates(s, regs, True)
    ans = gt.ag.measurement(s, before, phase, ops, mid, n, a, s.t_count()-a, after)
    ans.update(input_sha256=sha, linear_ops=linear_ops, pending_at_probe=pending,
               cohorts=cohorts, live_at_probe=854, probe_data_bits=840)
    print('opening', ans, flush=True)
    return ans, port



def tri(n):
    if n < 2:
        return n
    return (n-1)+tri(n//2)+tri(n-n//2)


def price(m=0, e=0, i=0, j=0):
    return Counter(F=m, E=e, IF=i, IE=j)


def priced(c):
    return dict(numbers(c), T=int(42*c['F']+99*c['E']+102*c['IF']+228*c['IE']))


def scheduled(thin):
    """Fixed arithmetic slots. All branches issue, including the dead ones.

    At each possible starting degree a padded unit is substituted for
    disabled denominators. No discount for zero coefficients or short
    jumps. Selection, moves and measurement circuits are not priced.
    """
    ledger = {k: Counter() for k in ('bezout', 'rebuild_raw_prefix', 'defect',
              'direct_two', 'all_odd_including_one', 'grow_first_column',
              'carry_other_column', 'normalize')}
    for k in range(N):
        left = N-k
        m = (left+1)//2
        if thin and k:
            w = 2*k-1
            # One possible shortening per remaining Sylvester row.
            ledger['bezout'] += price(sum(3*(t-1)+4 for t in range(1, w+1)), i=w)
            ledger['rebuild_raw_prefix'] += price(e=tri(k), j=1)
        if k:
            # H reduced modulo q^N. Drop H[0:k] below degree 2k.
            ledger['defect'] += price(2*N)
        if k % 2 == 0 and left >= 2:
            if k:
                ledger['direct_two'] += price(2 if thin else 12, 7)
            else:
                ledger['direct_two'] += price(2 if thin else 3, 2)
        # One selected lead e and m-slot triangular inverse, computed
        # even if a pair won. Disabled leads use a unit in the divider.
        z_count = sum(min(k+1, t) for t in range(1, m+1)) if k else 0
        ledger['all_odd_including_one'] += price(0 if thin else 2*m, z_count+tri(m), j=1)
        if k:
            # Full products with both multipliers padded to L+1,L.
            ledger['grow_first_column'] += price((N+1) + (N-1) + N + (N-2 if k>1 else 0))
            if not thin:
                # The ordinary/odd companion is a q-shift. On even clocks
                # issue also the direct two-place companion and its scale.
                if k % 2 == 0 and left >= 2:
                    ledger['carry_other_column'] += price((k+2)+k+(k+1)+(k-1))
        if thin:
            ledger['normalize'] += price(71, i=1)
    if not thin:
        ledger['normalize'] += price(70, i=1)
    f = sum(ledger.values(), Counter())
    b = price(e=tri(N), j=1)
    t = priced(f+b)['T']
    return dict(clock_slots=N, slots_by_task={k:priced(v) for k,v in ledger.items()},
                forward=priced(f), inverse_quotient=priced(b), combined=priced(f+b),
                excess_over_80330_T=t-80330, compute_copy_uncompute_roundtrip_T=4*t)


def regular_raw():
    # Counterfactual all-regular, degree 35, with raw prefix and second
    # column retained unpriced as inputs to each local update.
    kinds = {k:Counter() for k in ('defect','factors','first','other','terminal')}
    for i in range(0, 34, 2):
        kinds['defect'] += price(2*i+4 if i else 0)
        kinds['factors'] += price(12, 7) if i else price(3, 2)
        if i:
            kinds['first'] += price(4*i+6)
            kinds['other'] += price(4*i+2)
    # Last ordinary one-step factor J=sigma*conj(D_0*r), K=N(D_0*r).
    kinds['terminal'] += price(70+3+(36+34+35+33)+70, 1, 1)
    f = sum(kinds.values(), Counter())
    b = price(e=tri(N), j=1)
    return dict(full_degree_only=True, costs={k:priced(v) for k,v in kinds.items()},
                retained=priced(f+b), ignoring_other_updates=priced(f+b-kinds['other']),
                terminal_inverse=priced(b))


def estimates(v):
    assert all(c['return_middle_count'] == dict(E=tri(35), IE=1)
               for c in v['compact'].values())
    return dict(build=False, new_score=None, net_saving=None, full_T=None, full_Q=None,
        scope='F/E arithmetic slots only. These are not circuit prices or a score.',
        unit_T=dict(F=42, E=99, IF=102, IE=228),
        budget_889Q_at_300B_strict=80330.858,
        budget_917Q_at_300B_strict=82804.537,
        canonical_fixed=scheduled(True), cached_fixed=scheduled(False),
        regular_diagnostic=regular_raw(),
        rank_hypothesis='Each nonlinear primitive creates at most 12 dimensions at >=42 T. Both paths expose the indicated canonical cuts. Credit Q-852 hidden bits per cut.',
        rank_min_T={str(q):cut_price(v['ranks']['cuts'], q) for q in (877,889,917)},
        gaps=['Selection, variable shifts, erasure, wiring and sign settlement after the first gate block.',
              'The two projective bypass flags at the gate opening have no physical continuation here.',
              'The direct terminal quotient is a composed mathematical inverse. In-place gate erasure is unbuilt.',
              'No integration with the terminal kernel or phase scan.'])


def main():
    physical, port = gate_test()
    v = evaluate(port)
    del port
    v.update(scope='Fixed public DQI. Monic X-padded D and A, from the raw moments only.',
             license='Apache-2.0', direct_two_gates=physical,
             live_words=dict(canonical=71, cached_max_boundary_including_terminal=211),
             fixed_public_linear_rank=70, digit_tape=False, full_gates=False)
    proj = estimates(v)
    receipt = dict(VERIFIED=v, PROJECTED=proj)
    hand = dict(name='max_directpair', license='Apache-2.0', build=False, net_saving=None,
        new_score=None, full_T=None, full_Q=None, runner=r'python -I -B ..\guard.py check.py',
        result='Two interpolation defects to a projective first column. No 35-digit tape.',
        gate_scope='Initial two-place block only. Unnormalized homogeneous pair plus two bypass flags.',
        opening={k:physical[k] for k in ('rows', 'peak_Q','forward_T','return_T','sign_lane_pairs',
                                         'pending_at_probe','live_at_probe')},
        weighted=v['cohorts']['weighted'], compact={k:u['rows'] for k,u in v['compact'].items()},
        rank_min_T_889=proj['rank_min_T']['889'], fixed_projected_T={
            k:proj[k]['combined']['T'] for k in ('canonical_fixed','cached_fixed')},
        missing=proj['gaps'])
    for name, value in (('receipt.json', receipt), ('handoff.json', hand)):
        Path(name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                              sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')
    print('arithmetic', hand['fixed_projected_T'], 'rank 889', hand['rank_min_T_889'], flush=True)


if __name__ == '__main__':
    main()

