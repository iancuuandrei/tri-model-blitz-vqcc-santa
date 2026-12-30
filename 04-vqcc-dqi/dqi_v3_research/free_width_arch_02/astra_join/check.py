# SPDX-License-Identifier: Apache-2.0
"""A moving normal cut for the fixed 70-moment RS benchmark.

Only an algebraic, in-place field-word test and conditional prices. No gate,
mask, or coherent control simulator. Inputs and independent references via
shared.py (Apache-2.0; council arithmetic incl. Asad Ali / Liston / Arena).
"""
from pathlib import Path
import collections
import hashlib
import json
from functools import cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import shared as sh

np, mul, I = sh.np, sh.mul, sh.I
HERE = Path(__file__).resolve().parent
N, CUT = 35, 18
FULL = slice(None)


def eq(a, b):
    assert np.array_equal(a, b), (a.shape, b.shape)


def groups(labels):
    for k in np.unique(labels):
        pick = labels == k
        yield int(k), FULL if pick.all() else pick


def first(row):
    """1-based order of the first nonzero coefficient, zero if exhausted."""
    if len(row) == 0:
        return np.zeros(row.shape[1], np.int32)
    return np.where(row.any(axis=0), np.argmax(row != 0, axis=0) + 1, 0)


@cache
def wiring(i, h):
    # [D R zeros t y_1 y_2..y_h] -> [y_1 zeros R y_2..y_h t D]
    # The unconsumed suffix never moves. No element of this static table
    # depends on the field values except through the two public sizes.
    j = i+h
    target = ([2*i+h] + list(range(2*i, 2*i+h-1)) + list(range(i, 2*i))
              + list(range(2*i+h+1, 2*j)) + [2*i+h-1] + list(range(i)))
    wire = list(range(2*j))
    moves = []
    for a, slot in enumerate(target):
        b = wire.index(slot)
        if a != b:
            wire[a], wire[b] = wire[b], wire[a]
            moves.append((a, b))
    assert wire == target and sorted(wire) == list(range(2*j))
    return tuple(moves)


def permute(z, i, h, back):
    seq = wiring(i, h)
    for a, b in reversed(seq) if back else seq:
        z[a] ^= z[b]
        z[b] ^= z[a]
        z[a] ^= z[b]


def boundary(R, pack):
    """Raw Q <-> [zero^(g-1), rho, monic previous row without the 1]."""
    if len(R):
        for g, k in groups(first(R)):
            assert g > 0
            rho = R[g-1, k]
            R[g:, k] = mul(R[g:, k], I[rho] if pack else rho)


def scale_old(R, t, back):
    """Packed R <-> t*Q. In the reverse direction read g only AFTER
    the contribution of the current D has been removed."""
    for g, k in groups(first(R)):
        assert g > 0
        if back:
            R[g:, k] = mul(R[g:, k], I[R[g-1, k]])
            R[g-1, k] = mul(R[g-1, k], I[t[k]])
        else:
            R[g-1, k] = mul(R[g-1, k], t[k])
            R[g:, k] = mul(R[g:, k], R[g-1, k])


def triangular(T, poly, divide):
    """In-place multiplication/division by a unit with nonconstant part poly."""
    if not len(poly):
        return
    n = len(T)
    for a in range(n-1) if divide else range(n-2, -1, -1):
        m = min(n-a-1, len(poly))
        T[a+1:a+1+m] ^= mul(T[a], poly[:m])


def reciprocal_pairs(src, dst, clear):
    # Unit series; src[0] and dst[0] are the SAME slot for z^1.
    # All other destinations were zeros, or must become zeros.
    assert len(src) == len(dst) and np.shares_memory(src[0], dst[0])
    h = len(src)
    for a in range(h-1, 0, -1) if clear else range(1, h):
        dst[a][:] ^= src[a]
        for j in range(a):
            dst[a][:] ^= mul(src[j], dst[a-1-j])
    if clear:
        assert all(not x.any() for x in dst[1:])


def high_row(D, C, R):
    """XOR floor(bD/z^(h+1)) into R. Restore c=bD mod z^(h+1).
    D,C omit their constant ones. No quotient archive."""
    i, h = len(D), len(C)
    if not i:
        return
    size = min(i, h)
    C[:size] ^= D[:size]
    triangular(C, D, True)
    if i > h:
        R[:i-h] ^= D[h:]
    for k in range(min(i, h)):
        R[:i-k] ^= mul(C[-1-k], D[k:])
    triangular(C, D, False)
    C[:size] ^= D[:size]


def carry(T, A, t, Y):
    """XOR the high part of t*A*y, for y=1+z Y and A omitting its one.
    This includes the overflow of the product of the two short heads."""
    h = len(Y)
    for a in range(h+1):
        size = min(len(T), len(A)-h+a)
        if size:
            T[:size] ^= mul(t if a == 0 else mul(t, Y[a-1]), A[h-a:h-a+size])


def cell(z, i, h, back=False):
    """One reversible word step. Only the 70 indexed field slots persist.
    Batch indices, CPU array expressions and routing are not quantum gates."""
    j = i+h
    assert 2*j <= len(z) <= 2*N and 0 <= i < j <= N
    if not back:
        permute(z, i, h, False)
    A, B, T = z[:j], z[j:2*j], z[2*j:]
    C, R = A[:h], A[h:]
    t, D = B[h-1], B[h:]
    Y = [C[0], *B[:h-1]]
    assert len(D) == len(R) == i and t.all()
    if back:
        assert not B[:h-1].any()
        t[:] = I[t]
        reciprocal_pairs(C, Y, False)
        triangular(T, D, False)
        carry(T, A, t, Y)
        triangular(T, A, True)
        high_row(D, C, R)
        if i:
            scale_old(R, t, True)
        reciprocal_pairs(Y, C, True)
        for y in Y:
            y[:] = mul(y, t)
        permute(z, i, h, True)
        assert not z[2*i:2*i+h-1].any()
    else:
        assert not C[1:].any()
        for y in Y:
            y[:] = mul(y, I[t])
        reciprocal_pairs(Y, C, False)
        if i:
            scale_old(R, t, False)
        high_row(D, C, R)
        triangular(T, A, False)
        carry(T, A, t, Y)
        triangular(T, D, True)
        reciprocal_pairs(C, Y, True)
        t[:] = I[t]
        assert not B[:h-1].any()


def add_slice(T, P, start, factor):
    """XOR factor * P[start:...] on occupied targets. P[0] is implicit."""
    if start < 0:
        T = T[-start:]
        start = 0
    if start == 0 and len(T):
        T[0] ^= factor
        T = T[1:]
        start = 1
    if len(T) and start <= len(P):
        m = min(len(T), len(P)+1-start)
        T[:m] ^= mul(factor, P[start-1:start-1+m])


def two_step(z, i, back):
    """Two ordinary jumps while only two words of the intermediate residual
    are ever opened. B remains factored during the bulk tail operations."""
    j = i+2
    assert CUT <= i <= N-2 and i%2 == 0
    prefix = z[:2*j]
    T = z[2*j:]
    cell(prefix, i+int(back), 1, back)
    A = z[:i+1]
    rho = z[i+1]
    D = z[i+2:2*i+2]
    g, b = z[2*i+2:2*i+4]
    assert rho.all() and g.all()
    # Temporarily (s, E'_1) -> (s/t, b_2). No stored full row B.
    b[:] = A[0] ^ mul(b, I[g])
    g[:] = mul(g, rho)

    def add_B(dst, start, x):
        add_slice(dst, A, start, x)
        add_slice(dst, A, start-1, mul(b, x))
        add_slice(dst, D, start-2, mul(g, x))

    def mix(divide):
        for p in range(len(T)-1) if divide else range(len(T)-2, -1, -1):
            add_B(T[p+1:], 1, T[p])

    def head():
        # Reconstruct each of the four consumed words separately at use.
        # These are scalar control expressions, not another vector of moments.
        c = A[0]
        add_B(T, 4, I[rho])
        add_B(T, 3, mul(c, I[rho]))
        add_B(T, 2, mul(g ^ A[1] ^ mul(c, c), I[rho]))
        add_B(T, 1, mul(mul(g, b ^ D[0]) ^ A[2] ^ mul(c, mul(c, c)), I[rho]))

    if back:
        triangular(T, D, False)
        head()
        mix(True)
    else:
        mix(False)
        head()
        triangular(T, D, True)
    g[:] = mul(g, I[rho])
    b[:] = mul(b ^ A[0], g)
    cell(prefix, i+int(not back), 1, back)


def paired(z, i, back):
    """Called after testing that the current jump is one in this direction."""
    if back:
        # B_2 + A_2 + (B_1 + A_1) A_1 = s Q'_0.
        c = z[i+1]
        return (z[1] ^ z[i+2] ^ mul(z[0] ^ c, c)) != 0
    t, u, v = z[2*i:2*i+3]
    assert t.all()
    c = mul(u, I[t])
    # s/t = E_2/t + A_2 + c^2. R_0 is exactly Q_0, even when zero.
    return (mul(v, I[t]) ^ z[1] ^ mul(z[0] ^ c, z[0]) ^ mul(t, z[i]) ^ mul(c, c)) != 0


def visit(z, ids, i, back, cut, ledger=None, pairs=None):
    """Single frontier at degree i. Route only on current words, never on a tape."""
    if back:
        step = first(z[i:2*i])
        assert (step > 0).all() if i else (step == 0).all()
    else:
        step = first(z[2*i:])
    for h, k in groups(step):
        sub = ids[k]
        part = z[:, k]
        if not h or (back and i <= cut):
            yield None, part, sub
            continue
        lo, hi = (i-h, i) if back else (i, i+h)
        assert 0 <= lo < hi <= N
        if ledger is not None and not back:
            gaps = first(part[i:2*i])
            for g, which in groups(gaps):
                ledger[lo, g, h] += len(sub[which])
        can_pair = (h == 1 and i % 2 == 0 and
                    (i >= CUT+2 if back else CUT <= i <= N-2))
        if not can_pair:
            cell(part, lo, h, back)
            yield lo if back else hi, part, sub
            continue
        for both, mask in groups(paired(part, i, back)):
            z1 = part[:, mask]
            if both:
                start = i-2 if back else i
                if ledger is not None and not back:
                    ledger[i+1, 1, 1] += z1.shape[1]
                    pairs[i] += z1.shape[1]
                two_step(z1, start, back)
                yield start if back else start+2, z1, sub[mask]
            else:
                cell(z1, lo, 1, back)
                yield lo if back else hi, z1, sub[mask]


def sweep(frame, limits, back=False, stop=CUT, ledger=None, pairs=None):
    """Batch partitions are classical. No input trace enters the inverse.
    On a terminal output k is visible from max(deg A, 1+deg Q)."""
    terminal = back and limits is None
    if terminal:
        a, b = frame[:N], frame[N:]
        limits = np.maximum(sh.degree(a)+1, sh.degree(b)+1)
    else:
        assert limits is not None
    ids = np.arange(frame.shape[1])
    pending = collections.defaultdict(list)
    for i, mask in groups(limits):
        z = frame[:, mask].copy()
        if terminal:
            assert not z[i:N].any() and not z[N+i:].any()
            # [A, zeros, Q, zeros] -> [A, Q, all zeros]
            z = np.vstack([z[:i], z[N:N+i], z[i:N], z[N+i:]])
        boundary(z[i:2*i], True)
        pending[i].append((z, ids[mask]))
    out = np.full_like(frame, -1)
    label = np.full(len(ids), -1, np.int32)
    for i in range(N, -1, -1) if back else range(N+1):
        if i not in pending:
            continue
        batch = pending.pop(i)
        z, index = batch[0] if len(batch) == 1 else tuple(np.hstack(x) for x in zip(*batch))
        for dest, part, sub in visit(z, index, i, back, stop, ledger, pairs):
            if dest is not None:
                pending[dest].append((part, sub))
                continue
            assert np.all(label[sub] == -1)
            boundary(part[i:2*i], False)
            if not back:
                # The only terminal suffix accepted is zero. Its words become padding.
                assert not part[2*i:].any()
                part = np.vstack([part[:i], part[2*i:N+i], part[i:2*i], part[N+i:]])
            out[:, sub] = part
            label[sub] = i
    assert not pending and (out >= 0).all() and (label >= 0).all()
    return out, label


def fsum(poly, length):
    """Resize for a reference identity, never for a live transition."""
    return sh.resize(poly, length)


def refs(s, contract, m, stats):
    """Build the entry fixture and two checks separately from the candidate."""
    ref = np.zeros_like(s)
    labels = np.full(s.shape[1], -1, np.int32)
    for ids, n, d, p, q in sh.convergents(s, N):
        i = len(q)
        labels[ids] = i
        ref[:i, ids] = d[1:]
        ref[N:N+i, ids] = q
        if i:
            bez = sh.prod(n, q)
            if i > 1:
                bez ^= sh.prod(d, p)
            bez[2*i-2] ^= 1
            assert not bez.any()
        assert np.array_equal(sh.series(n, d, 2*N), s[:, ids])
    assert (labels >= 0).all()
    for ids, unused_n, d, unused_p, q, e in sh.packets(s):
        i = len(q)
        contract[:, ids] = np.vstack([d[1:], q, e])
        m[ids] = i
        stats["zero_E"] += sh.pop(~e.any(axis=0))
        stats["zero_first_but_active"] += sh.pop((e[0] == 0) & e.any(axis=0))
        if i:
            stats["zero_Q0"] += sh.pop(q[0] == 0)
            stats["zero_high_D"] += sh.pop(d[-1] == 0)
        # Comparison only: the candidate cannot see these arrays.
        u, v = sh.right_reference(d, q, e)
        aa = sh.prod(d, v)
        if i:
            aa[2:] ^= sh.prod(q, u)
        eq(aa[1:], ref[:N, ids])
        eq(sh.prod(aa, e)[:len(e)], fsum(u, len(e)))
    assert (m >= 0).all() and (contract >= 0).all()
    return ref, labels


def hist(a):
    return {str(k): int(n) for k, n in sorted(a.items())}


def hash_more(obj, a):
    obj.update(a.T.astype("<u2").tobytes())


def recover(out):
    # The split is discovered at run time, no initial m or log.
    back, origin = sweep(out, None, back=True)
    raw, zero = sweep(back, origin, back=True, stop=0)
    assert not zero.any()
    return back, origin, raw


def check(src, name, size=1024):
    merged = collections.Counter()
    pairs = collections.Counter()
    diag = collections.Counter()
    cuts = collections.Counter()
    terms = collections.Counter()
    boundary_jobs = collections.Counter()
    hashes = [hashlib.sha256() for _ in range(4)]
    for offset in range(0, len(src), size):
        s = src[offset:offset+size].T.astype(np.int32)
        f = np.full_like(s, -1)
        m = np.full(s.shape[1], -1, np.int32)
        wanted, k = refs(s, f, m, diag)
        out, end = sweep(f, m, ledger=merged, pairs=pairs)
        eq(out, wanted)
        eq(end, k)
        back, origin, raw = recover(out)
        eq(origin, m)
        eq(back, f)
        eq(raw, s)
        cuts.update(map(int, m))
        terms.update(map(int, k))
        for i, mask in groups(m):
            active = k[mask] > i
            first_q = first(f[i:2*i, mask])
            for g, count in collections.Counter(map(int, first_q[active])).items():
                boundary_jobs["pack", i, g] += count
        active = k > m
        end_q = first(out[N:])
        for (i, g), count in collections.Counter(zip(map(int, k[active]), map(int, end_q[active]))).items():
            boundary_jobs["unpack", i, g] += count
        for dig, a in zip(hashes, [f, out, back, s]):
            hash_more(dig, a)
        if offset % (25*size) == 0:
            print("VERIFIED through", name, offset+len(m), flush=True)
    jumps = collections.Counter()
    activity = collections.Counter()
    for (i, g, h), count in merged.items():
        jumps[h] += count
        activity[i] += count
    assert sum(h*c for h, c in jumps.items()) == sum(j*c for j, c in terms.items())-sum(i*c for i, c in cuts.items())
    digests = [a.hexdigest() for a in hashes]
    assert digests[0] == digests[2]
    result = dict(rows=len(src), cuts=hist(cuts), terminal_degrees=hist(terms),
                  jumps=hist(jumps), visits=hist(activity), **dict(diag),
                  total_cells=sum(jumps.values()), highest_jump=max(jumps, default=0),
                  peak_prefix_inverse_words=max([h+1 for i, g, h in merged if i] or [0]),
                  sum_prefix_inverse_words=sum((h+1)*v for (i, g, h), v in merged.items() if i),
                  initial_only_full_jump=sum(v for (i, g, h), v in merged.items() if i and i <= CUT and i+h == N),
                  packed_input_sha256=digests[0], parent_A_Q_sha256=digests[1],
                  restored_input_sha256=digests[2], S_sha256=digests[3],
                  whole_moments_inverse_rows=len(src), paired_starts=hist(pairs),
                  paired_blocks=sum(pairs.values()), skipped_intermediate_words=sum(cnt*(68-2*i) for i, cnt in pairs.items()),
                  errors=dict(parent=0, input=0, cut=0, dirty_zero_slots=0))
    return result, merged, boundary_jobs, pairs




def cell_shapes():
    # Deliberately nonphysical local states, including length-zero suffixes.
    # No assumption of coprimality is needed for reversibility of a single step.
    rng = np.random.default_rng(20261228)
    rows = shapes = 0
    fp = hashlib.sha256()
    for i in range(N):
        for h in range(1, N-i+1):
            j = i+h
            z = rng.integers(0, 4096, (2*N, 3), dtype=np.int32)
            z[:i, 0] = 0
            if i:
                for a, g in enumerate((1, (i+1)//2, i)):
                    z[i:i+g-1, a] = 0
                    z[i+g-1, a] |= 1
            z[2*i:2*i+h-1] = 0
            z[2*i+h-1] |= 1
            z[2*i+h-1, 0] = 1
            z[2*i+h:, 0] = 0
            before = z.copy()
            cell(z, i, h)
            measured = z.copy()
            boundary(measured[j:2*j], False)
            # Direct reference using a fresh quotient and whole-polynomial products.
            u = np.ones((1, 3), np.int32)
            d = np.vstack([u, before[:i]])
            q = before[i:2*i].copy()
            boundary(q, False)
            x = before[2*i+h-1:]
            t = x[0]
            div = mul(sh.prod(d, x[:h+1])[:h+1], I[t])
            b = sh.series(u, div, h+1)
            a = sh.prod(b, d)
            if i:
                a[h+1:] ^= mul(t, q)
            v = sh.prod(a, x)
            v[0] ^= t
            assert not v[:h+1].any()
            suffix = sh.series(v[h+1:], d, 2*(N-j))
            exp = np.vstack([a[1:], np.zeros((h-1, 3), np.int32), mul(d, I[t]), suffix])
            eq(measured, exp)
            hash_more(fp, measured)
            cell(z, i, h, True)
            eq(z, before)
            shapes += 1
            rows += 3
    return dict(shapes=shapes, rows=rows, min_h=1, max_h=N, sha256=fp.hexdigest(), errors=0)


def pair_shapes():
    # Compare against two ordinary steps and also test both rejection predicates.
    rng = np.random.default_rng(20261227)
    hits = 0
    fp = hashlib.sha256()
    for i in range(CUT, N-1, 2):
        j = i+2
        before = rng.integers(0, 4096, (70, i), dtype=np.int32)
        for g in range(1, i+1):
            before[i:i+g-1, g-1] = 0
            before[i+g-1, g-1] |= 1
        before[2*i] |= 1
        standard = before.copy()
        cell(standard, i, 1)
        # Change E2 so s=0 (or 1) since the map has diagonal one.
        before[2*i+2] ^= standard[2*i+2]
        assert not paired(before, i, False).any()
        before[2*i+2] ^= 1
        assert paired(before, i, False).all()
        standard = before.copy()
        cell(standard, i, 1)
        cell(standard, i+1, 1)
        candidate = before.copy()
        two_step(candidate, i, False)
        eq(standard, candidate)
        assert paired(candidate, j, True).all()
        hash_more(fp, candidate)
        two_step(candidate, i, True)
        eq(before, candidate)
        # A previous gap of two gives s Q'_0=0 and must disable pairing.
        candidate[i+1:2*i+2] = 0
        candidate[i+2] = 1
        candidate[2*i+2] |= 1
        cell(candidate, i+1, 1)
        assert not paired(candidate, j, True).any()
        hits += i
    return dict(rows=hits, forward_reject=hits, reverse_reject=hits, sha256=fp.hexdigest(), errors=0)


def rank_unit(n, k):
    return n+k-1 if k and n else 0


def tariff(counts, edges, cases, pairs=None):
    # Model only. Independently supplied control forms and data. A field
    # product is priced at 42 T. Waive the entire high/low carry and controls.
    sums = collections.Counter()
    for (i, g, h), count in counts.items():
        j = i+h
        length = 2*(N-j)
        n = max(0, length-1)
        assert i >= g and (i == g == 0 or g > 0)
        high = 2*i-g
        sums['high'] += count * high
        sums['unit_A'] += count * rank_unit(n, min(n, j))
        sums['unit_D'] += count * rank_unit(n, min(n, i))
        # One alternative direct map T -> W*T+const, W=A/D. First n
        # nonconstant coefficients form a space of dimension at least k.
        k = min(h, n) + (min(i-g+1, max(0, n-h-g+1)) if i else 0)
        assert k <= n
        sums['ratio'] += count * rank_unit(n, k)
        sums['inverse_ratio'] += count * rank_unit(n, n)
        # Exact number of multiplications in the literal strict triangles,
        # before the carry. The rank screens are alternatives, not additions.
        sums['schoolbook_triangles'] += count * sum(sum(min(b, m) for b in range(1, length)) for m in (j, i))
    for (role, i, g), count in edges.items():
        sums[role] += count * (i-g)
    sums["paired_unit_A"] = sums["unit_A"]
    sums["paired_unit_D"] = sums["unit_D"]
    for i, count in (pairs or {}).items():
        # Replace two consecutive whole tail updates by one on 2(N-i-2)
        # positions, together with a two-word prefix at the intermediate cut.
        # The second jump then writes only the adjacent rows.
        first_n = 2*(N-i-1)-1
        final_n = max(0, first_n-2)
        def price(n, k):
            return rank_unit(n, min(n, k))
        sums["paired_unit_A"] += count*(price(1, i+1)-price(first_n, i+1))
        sums["paired_unit_D"] += count*(price(1, i)+price(final_n, i)
                                        -price(first_n, i)-price(final_n, i+1))
        sums["pair_prefix"] += 2*count
    scale = sums["pack"] + sums["unpack"]
    base = sums["high"] + scale
    def twice(value):
        return 84*value/cases
    return dict(cases=cases, products_per_direction_sum=dict(sorted(sums.items())),
                high_only_T=twice(sums['high']), scale_only_T=twice(scale),
                paired_T=twice(base+sums['paired_unit_A']+sums['paired_unit_D']),
                paired_free_prefix_T=twice(base+sums['paired_unit_A']+sums['paired_unit_D']-sums['pair_prefix']),
                paired_free_edges_T=twice(base+sums['paired_unit_A']+sums['paired_unit_D']-scale),
                high_and_two_T=twice(base+sums['unit_A']+sums['unit_D']),
                high_two_free_edges_T=twice(sums['high']+sums['unit_A']+sums['unit_D']),
                high_and_ratio_T=twice(base+sums['ratio']),
                high_ratio_free_edges_T=twice(sums['high']+sums['ratio']),
                high_and_asymmetric_ratio_T=42*(2*base+sums["ratio"]+sums["inverse_ratio"])/cases,
                literal_triangles_only_T=twice(sums['schoolbook_triangles']))


def screen(weighted):
    # Retain exactly left, E and refresh. Grant the old D,N merge in full
    # despite the present output orientation. No cost for Q_parent -> N.
    merge = (3*34+33)*84
    residual = (18+34-1)*84
    refresh = 44016-merge-residual
    assert (merge, residual, refresh) == (11340, 4284, 28392)
    others = sh.COST+sh.S3
    rows = []
    for q in range(889, 1151):
        info = sh.entry_budget(q)
        budget = info['DN_exclusive_T'] - info['left_T'] - residual - refresh
        budget290 = 290e9/sh.R0/q**2 - others - info['left_T'] - residual - refresh
        entries = dict(Q=q, left_T=info['left_T'], cap_front_300_T=info['DN_exclusive_T'],
                       exclusive_300_T=budget, exclusive_290_T=budget290,
                       exclusive_300_no_refresh_T=budget+refresh)
        for tag in ('paired', 'paired_free_prefix', 'paired_free_edges',
                    'high_and_two', 'high_two_free_edges', 'high_and_ratio', 'high_ratio_free_edges',
                    'high_and_asymmetric_ratio'):
            tf = weighted[tag+'_T'] + info['left_T'] + residual + refresh
            entries[tag+'_front_T'] = tf
            entries[tag+'_B'] = sh.score(q, tf+others)
            entries[tag+'_gap_T'] = weighted[tag+'_T']-budget
        rows.append(entries)
    best = max(rows, key=lambda x:x["exclusive_300_T"])
    assert abs(rows[0]['exclusive_300_T']-90860.054) < .001
    out = dict(widths=len(rows), retained_external_T=others, R0=sh.R0,
               withheld_refresh_T=refresh, retained_E_T=residual,
               waived_merge_T=merge, replaced_right_T=56332, replaced_E_F_T=60324,
               old_model_replaced_T=merge+56332+60324, best_300=best,
               best_290=max(rows, key=lambda x:x['exclusive_290_T'])['Q'],
               min_B={k: min((w[k], w["Q"]) for w in rows) for k in rows[0] if k.endswith("_B")},
               Q_table={str(q): rows[q-889] for q in (889,906,936,960,1008,1100,1150)},
               all_rows_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())
    return out


def save(name, value):
    (HERE/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)+'\n',
                           encoding='utf-8')


def main():
    src = sh.source()
    directed = sh.directed()
    assert src.shape == (102414, 70) and directed.shape == (631, 70)
    extra = pair_shapes()
    print('VERIFIED pair tests', extra, flush=True)
    samples = {}
    models = {}
    stamps = {}

    for name, a in [('directed', directed), ('historical', src[102400:]), ('weighted', src[:102400])]:
        test, counts, edges, pairs = check(a, name)
        samples[name] = test
        models[name] = tariff(counts, edges, len(a), pairs)
        stamps[name] = {'cells_i_g_h': [[*key, cnt] for key, cnt in sorted(counts.items())],
                        'edges': [[*key, cnt] for key, cnt in sorted(edges.items())]}
        print('VERIFIED', name, test['rows'], test['cuts'], test['jumps'], flush=True)
        print('PROJECTED', name, models[name], flush=True)
    assert samples['weighted']['cuts'] == {'17':38,'18':102362}
    shapes = cell_shapes()
    ordinary = tariff(collections.Counter({(i, 1, 1):1 for i in range(18, 35)}),
                      collections.Counter({('pack',18,1):1,('unpack',35,1):1}), 1,
                      collections.Counter({i:1 for i in range(18,34,2)}))
    prices = screen(models['weighted'])
    print('VERIFIED', shapes, flush=True)
    print('PROJECTED full normal', ordinary, flush=True)
    print('PROJECTED best', prices['best_300'], flush=True)
    verified = dict(scope='Field words only. Adjacent monic rows and a shrinking residual, both directions.',
                    local_source_sha256=sh.sha(src), directed_source_sha256=sh.sha(directed),
                    active_words=70, data_bits=840, full_F_buffers=0, quotient_tape_words=0,
                    reference_only='sh.packets, sh.convergents and sh.right_reference outside both sweeps',
                    sample=samples, local_shapes=shapes, local_pairs=extra, counts=stamps, input_errors=0,
                    circuit=False, hmr_checks=None, high_word_zero_errors=0,
                    code_sha256=sh.digest(HERE/'check.py'), shared_sha256=sh.digest(HERE.parent/'shared.py'))
    projected = dict(build=False, net_saving=None, peak_Q=None, HMR=None, forward_T=None, return_T=None,
                     score_B=None, family='Generic, separate bilinear kernels. 42 T per product, free routing/heads/carry.',
                     full_regular=ordinary, per_path_models=models, budget=prices,
                     missing=['entry cut, coherent routing, variable jumps, normalization and masks',
                              'in-place bilinear schedules, pivot and HMR lowering, Q_parent to N',
                              'left circuit, S3 and downstream integration'])
    save('receipt.json', dict(VERIFIED=verified, PROJECTED=projected))
    save('handoff.json', dict(track='astra_join', input='D1[1:m+1], Q1[:m], E[:70-2m] in z, classical cut m',
                              output='A[1:36], Q_parent[:35] normalized, with zero high padding',
                              compatible_with='normal z chart, determinant-one adjacent rows, cofactor-oriented consumer',
                              forward_T=None, return_T=None, peak_Q=None, HMR=None, build=False, net_saving=None,
                              scope=verified['scope'],
                              verified=dict(weighted=102400,historical=14,directed=631,full_inverse_rows=103045,
                                            errors=0, extra_local=shapes, data_words=70, quotient_tape_words=0),
                              projected=dict(conditional_weighted=models['weighted'], best_300=prices['best_300']),
                              missing=projected['missing']))


if __name__ == "__main__":
    main()
