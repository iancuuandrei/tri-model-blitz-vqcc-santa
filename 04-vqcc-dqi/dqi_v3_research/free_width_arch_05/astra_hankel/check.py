# SPDX-License-Identifier: Apache-2.0
"""Word-level characteristic-two Hankel projection and restricted rank witnesses."""
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import five as j
import numpy as np

HERE = Path(__file__).resolve().parent
TS = tuple(k-18 for k in j.CUTS)
CUT = {i: 2*t for t in TS for i in range(2*t, 2*t+j.WIDTH[t+18])}
TAGS = ('weighted', 'historical', 'directed')


class Meter(Counter):
    """Variable GF products for one active case. Test machinery and fixed maps are separate."""
    def m(self, label, a, b):
        p = j.mul(a, b)
        self[label] += math.prod(p.shape[:-1])
        return p


def dot(m, tag, a, b):
    return np.bitwise_xor.reduce(m.m(tag, a, b), axis=0)


def apply(L, v):
    """Fixed GF matrix on values, last axis for cases."""
    return np.bitwise_xor.reduce(j.mul(L[:, :, None], v[None, :, :]), axis=1)


@lru_cache(None)
def transform(t):
    x = np.arange(t+1, dtype=np.int32)
    V = np.ones((t+1, t+1), dtype=np.int32)
    for i in range(1, t+1):
        V[i] = j.mul(V[i-1], x)
    M = np.column_stack((V, np.eye(t+1, dtype=np.int32)))
    for i in range(t+1):
        s = i + np.flatnonzero(M[i:, i])[0]
        M[[s, i]] = M[[i, s]]
        M[i] = j.mul(M[i], j.I[M[i, i]])
        c = M[:, i].copy()
        c[i] = 0
        M ^= j.mul(c[:, None], M[i])
    U = M[:, t+1:]
    j.eq(apply(V, U), np.eye(t+1, dtype=np.int32))
    return U, V[:t].T.copy(), x


def prepare(d, q, e, m):
    """Compute H=(E+z^2 q E^2)/D. Tap K during the D solve, without charging writes."""
    assert np.all(d[0] == 1) and e.shape[0] == 34
    L = np.zeros_like(e)
    es = j.sq(e[:16])
    for i in range(18):
        view = L[2+i::2]
        view ^= m.m('qE2', q[i], es[:len(view)])
    H, K = e ^ L, L.copy()
    for i in range(1, 34):
        b = min(i, 18)
        terms = m.m('solve_D', d[1:b+1], H[i-b:i][::-1])
        H[i] ^= np.bitwise_xor.reduce(terms, axis=0)
        if i >= 8:
            K[i] ^= np.bitwise_xor.reduce(terms[i-CUT[i]:], axis=0)
    # K[:8] is unused. It carries no interface promise.
    return H, K


def unprepare(d, q, H, m):
    """Reverse triangular substitution and then remove qE^2 from low to high."""
    e = H.copy()
    for i in range(33, 0, -1):
        b = min(i, 18)
        e[i] ^= dot(m, 'solve_D', d[1:b+1], e[i-b:i][::-1])
    for i in range(16):
        b = min(18, 32-2*i)
        e[2+2*i:2+2*i+b] ^= m.m('qE2', q[:b], j.sq(e[i]))
    return e


def triangular(v, a, step, inv, divide, m, tag):
    """a(z^step) with a[0]=1 if inv is None. Inputs not overwritten."""
    out = np.empty_like(v)
    for i in range(len(v)):
        w = (v[i].copy() if divide or inv is None else m.m(tag, a[0], v[i]))
        b = i//step
        if b:
            prev = out if divide else v
            w ^= dot(m, tag, a[1:b+1], prev[i-b*step:i:step][::-1])
        if divide and inv is not None:
            w = m.m(tag, w, inv)
        out[i] = w
    return out


def correction(a, hp, n, m):
    """Coefficient of A^2 times the consumed H prefix at h..h+n-1."""
    t = len(hp)//2
    W = np.empty_like(hp[:n])
    if n == 2:
        products = m.m('W', j.sq(a[1:t+1])[:, None, :],
                       hp.reshape(t, 2, -1)[::-1])
        W[:] = np.bitwise_xor.reduce(products, axis=0)
        return W
    assert n == 4
    L, R, x = transform(t)
    kernel = apply(L, j.sq(a[1:t+2]))
    for p in (0, 1):
        z = m.m('W', kernel, apply(R, hp[p::2][::-1]))
        W[p] = np.bitwise_xor.reduce(z, axis=0)
        W[p+2] = np.bitwise_xor.reduce(j.mul(x[:, None], z), axis=0)
    return W


def forward(a, d, hp, K, T, m):
    inv = j.I[a[0]]
    P = triangular(T ^ K, d, 1, None, True, m, 'D_bridge')
    W = correction(a, hp, len(T), m)
    X = W ^ triangular(P, j.sq(a[:2]), 2, j.sq(inv), False, m, 'A2')
    Y = triangular(X, a, 1, inv, True, m, 'A')
    return Y, P, W


def reverse(a, d, hp, K, Y, m):
    inv = j.I[a[0]]
    W = correction(a, hp, len(Y), m)
    X = W ^ triangular(Y, a, 1, inv, False, m, 'A')
    P = triangular(X, j.sq(a[:2]), 2, j.sq(inv), True, m, 'A2')
    return K ^ triangular(P, d, 1, None, False, m, 'D_bridge')


def lookahead(a4, a5, H, m):
    """Two 2x2 Strassen blocks and a leftover pair. Requires a5 before Y_4."""
    w = np.zeros_like(H[:4])
    for r in (0, 2):
        a, b = j.sq(a4[3-r:5-r][::-1])
        c, d = j.sq(a5[4-r:6-r][::-1])
        e, f, g, h = H[2*r:2*r+4]
        p = m.m('lookahead', np.stack((a^d, c^d, a, d, a^b, c^a, b^d)),
                np.stack((e^h, e, f^h, g^e, h, e^f, g^h)))
        u, v, s, q, r5, r6, r7 = p
        w ^= np.stack((u^q^r5^r7, s^r5, v^q, u^v^s^r6))
    w[2:] ^= m.m('lookahead', j.sq(a5[1]), H[8:10])
    return w


def state_rows(u):
    a, b = u['d'], u['q']
    yield -1, b
    yield 0, a
    for t, f in enumerate(u['f'][:15], 1):
        a, b = j.prod(f, a) ^ j.sh(b, 2), a
        yield t, a


def binary_columns(x):
    for bit in range(12):
        v = (x >> bit) & 1
        v ^= v[:, :1].copy()
        for row in np.packbits(v, axis=1, bitorder='little'):
            yield int.from_bytes(row.tobytes(), 'little')


def extend(base, x):
    space = base.copy()
    for mask in binary_columns(x):
        while mask:
            i = mask.bit_length()
            if i not in space:
                space[i] = mask
                break
            mask ^= space[i]
    return space


def wire_witness(u):
    H, K = prepare(u['d'], u['q'], u['e'], Meter())
    ans = {}
    for k in j.CUTS:
        t, n = k-18, j.WIDTH[k]
        h = 2*t
        a, b, _, _ = j.site(u, k)
        W = correction(a, H[:h], n, Meter())
        pair = extend({}, np.vstack((a, b, j.I[a[0]])))
        rec = {}
        for tag, tail in [('raw', u['e'][h:]), ('transformed', H[h:])]:
            base = extend(pair, tail)
            rec[tag] = dict(state_with_reciprocal=len(base),
                            with_H3=len(extend(base, H[:3])),
                            with_Hprefix=len(extend(base, H[:h])),
                            with_W=len(extend(base, W)),
                            with_K_and_W=len(extend(extend(base, W), K[h:h+n])))
        ans[str(k)] = rec
    return ans

def regularity(u):
    """Check that the 512 seeds satisfy the formal regular equations used by grading."""
    d, q, e = u['d'], u['q'], u['e']
    s = np.zeros_like(e)
    s[2::2] = j.sq(e[:16])
    H = j.ag.solve(e ^ j.prod(q, s)[:34], d, 34)
    j.eq(H, prepare(d, q, e, Meter())[0])
    cols = list(state_rows(u))
    prev = e
    for t in range(1, 16):
        a, b = cols[t+1][1], cols[t][1]
        assert np.all(a[0]) and np.all(prev[0])
        z = j.prod(a, prev)[:len(prev)]
        z[0] ^= 1
        assert not z[:2].any()
        prev = j.ag.solve(z[2:], b, len(z)-2)
        h = 2*t
        dy = j.prod(a, e)[h:34]
        j.eq(j.prod(d, prev)[:34-h], dy)
        j.eq(j.prod(a, prev)[:4],
             np.stack([j.prod(j.sq(a), H[p::2])[t:t+2]
                                     for p in (0, 1)], axis=1).reshape(4, -1))
        if t < 15:
            j.eq(prev[0], j.I[cols[t+2][1][0]])
    return cols


def pivot_flags(vectors):
    """Exact column elimination in the given order; nuisance columns go first."""
    m = len(vectors)
    M = np.ascontiguousarray(np.array(vectors, dtype=np.int32).T[:m+4])
    k = 0
    for i in range(m):
        r = np.flatnonzero(M[k:, i])
        if not len(r):
            yield 0
            continue
        ii = k+r[0]
        M[[k, ii], i:] = M[[ii, k], i:]
        if i+1 < m:
            row = j.mul(M[k, i+1:], j.I[M[k, i]])
            M[k+1:, i+1:] ^= j.mul(M[k+1:, i, None], row)
        k += 1
        yield 1


def graded(u, rows, mode):
    """Dependence test on orbits of honest unit trajectories, not independent A rows."""
    H, K = prepare(u['d'], u['q'], u['e'], Meter())
    # (name, generation, index, lambda exponent, mu exponent, values on the seeds).
    X, Y, Z = [], [], []
    for t, a in rows:
        X.extend(('A', t, i, i-t, t%2, x) for i, x in enumerate(a))
        if t >= 1:
            X.append(('V', t, 0, t, -(t%2), j.I[a[0]]))
            X.extend(('f', t, i, i-1, 2*(t%2)-1, x)
                     for i, x in enumerate(u['f'][t-1]))
    for b, values in [('E', u['e']), ('H', H)]:
        Y.extend((b, 0, i, i+1, -1, x) for i, x in enumerate(values))
    Z.extend(('K', 0, i, i+1, -1, K[i]) for i in range(8, 34))
    grades = defaultdict(list)
    for b, t, i, l, p, x in X+Y+Z:
        for d in (1, 2):
            # In E mode a later free V_{t+1} is substituted by the numerator
            # diagonal of t. The triangular certificate handles these terms.
            if mode == 'E' and b == 'V' and t-1 in TS and d == 1:
                continue
            grades[l*d, p*d].append((0, (b, t, i, d), x if d == 1 else j.sq(x)))
    for b, t, i, l, p, x in X:
        d = 1 if mode == 'E' else 2
        xx = x if d == 1 else j.sq(x)
        for c, _, r, w, q, y in Y:
            if c != mode:
                continue
            critical = False
            if b == 'A' and t in TS:
                n = j.WIDTH[t+18]
                if mode == 'E':
                    critical = (i < 2*t+n and i+r >= 2*t)
                else:
                    critical = (i <= t+n//2-1)
            grades[l*d+w, p*d+q].append((int(critical), (b, t, i, c, r), j.mul(xx, y)))
    assert len({(l % 4095, p % 4095) for l, p in grades}) == len(grades)
    blocks, summary = [], Counter()
    digest = hashlib.sha256()
    for g, V in sorted(grades.items()):
        if not any(w for w, _, _ in V):
            continue
        V = sorted(V, key=lambda a: a[0])
        assert len(V)+4 <= len(u['level'])
        flags = list(pivot_flags([x for _, _, x in V]))
        for (c, nm, _), ok in zip(V, flags):
            if c:
                assert ok, (mode, g, nm)
        hits = sum(c for c, _, _ in V)
        summary.update(groups=1, columns=len(V), pivots=sum(flags), critical=hits)
        blocks.append([*g, len(V), sum(flags), hits])
        digest.update(str((g, flags)).encode('ascii'))
    return dict(**summary, max_columns=max(b[2] for b in blocks),
                all_grades=len(grades), pivot_sha256=digest.hexdigest(),
                blocks_sha256=hashlib.sha256(str(blocks).encode('ascii')).hexdigest())


def triangle(projection):
    """Certificate supports arbitrary low diagonal perturbations and later V_{t+1}."""
    start = int(projection == 'bias')
    bank = [(t, i) for t in TS for i in range(start, 2*t+j.WIDTH[t+18])]
    bank.sort(key=lambda p: (-max(0, 2*p[0]-p[1]), p[0], p[1]))
    for row, (s, i) in enumerate(bank):
        for col, (t, l) in enumerate(bank):
            r, ell = max(l-2*t, 0), max(2*t-l, 0)
            assert ell < 2*t+j.WIDTH[t+18] and (not start or ell < 2*t)
            exact = (s == t and i+ell == 2*t+r)
            assert exact == (row == col)
            unknown = (i+ell < 2*s or (i+ell == 2*s and t > s))
            assert not unknown or row < col
    return len(bank)

def validate():
    route = j.rec5('route')['VERIFIED']
    bank = j.bank()
    assert j.sha(bank) == route['hash']
    aligned = np.flatnonzero(bank[:, 0] >= 33)
    ix = aligned[np.arange(2048)*17333 % len(aligned)]
    assert len(np.unique(ix)) == 2048
    take = np.sort(ix)
    order = np.searchsorted(take, ix)
    pieces = []
    counts = {k: Counter() for k in j.CUTS}
    meters = {}
    digests = {k: hashlib.sha256() for k in j.CUTS}
    all_cases, offline_cases = 0, 0
    for pos, v in j.batches5():
        N = len(v['level'])
        all_cases += N
        sel = take[(take >= pos) & (take < pos+N)] - pos
        if len(sel):
            pieces.append(j.subset(v, sel))
        union = v['level'] >= 22
        H, K = np.zeros_like(v['e']), np.zeros_like(v['e'])
        if np.any(union):
            u = j.subset(v, union)
            mf, mr = Meter(), Meter()
            hu, ku = prepare(u['d'], u['q'], u['e'], mf)
            j.eq(unprepare(u['d'], u['q'], hu, mr), u['e'])
            H[:, union], K[:, union] = hu, ku
            assert meters.setdefault('prepare', dict(mf)) == mf == mr
        cases = np.arange(pos, pos+N)
        w22 = np.zeros_like(v['e'][:2])
        for k in j.CUTS:
            t, n = k-18, j.WIDTH[k]
            h = 2*t
            T0 = v['e'][h:h+n]
            out, back = T0.copy(), T0.copy()
            ref = T0.copy()
            sel = v['level'] >= k
            for tag in TAGS:
                sl = j.COHORTS[tag]
                counts[k][tag] += int(np.count_nonzero(sel & (cases >= sl.start) & (cases < sl.stop)))
            if np.any(sel):
                u = j.subset(v, sel)
                a, b, T, Y = j.site(u, k)
                hp, off = H[:h, sel], K[h:h+n, sel]
                mf, mr = Meter(), Meter()
                out[:, sel], P, W = forward(a, u['d'], hp, off, T, mf)
                ref[:, sel] = Y
                j.eq(P, H[h:h+n, sel])
                back[:, sel] = reverse(a, u['d'], hp, off, out[:, sel], mr)
                assert meters.setdefault(str(k), dict(mf)) == mf == mr
                # Independently recover the *original* raw correction, not just Y.
                raw = np.stack([np.bitwise_xor.reduce(
                    j.mul(a[r+1:h+r+1], u['e'][:h][::-1]), axis=0) for r in range(n)])
                recovered = j.prod(u['d'][:n], j.ag.solve(W, a, n))[:n] ^ j.prod(a[:n], off)[:n]
                j.eq(raw, recovered)
                j.eq(j.ag.solve(j.prod(u['d'][:n], Y)[:n] ^ raw, a, n), T)
                if k == 22:
                    w22[:, sel] = W
                if k == 23:
                    ma = Meter()
                    both = lookahead(b, a, hp, ma)
                    j.eq(both, np.vstack((w22[:, sel], W)))
                    assert meters.setdefault('offline_first_two', dict(ma)) == ma
                    j.eq(j.I[a[0]], u['Y'][0])
                    offline_cases += len(T[0])
            j.eq(out, ref)
            j.eq(back, T0)
            digests[k].update(j.canonical_bytes(np.vstack((out, back)).T))
    assert all_cases == 103078
    sites = {}
    total = Counter()
    for k in j.CUTS:
        active = sum(counts[k].values())
        for tag in TAGS:
            assert counts[k][tag] == route['counts'][tag][str(k)]
        assert active == route['counts']['all'][str(k)]
        sites[str(k)] = dict(active=active, by_cohort=dict(counts[k]),
                             disabled_identity=all_cases-active,
                             output_restored_sha256=digests[k].hexdigest(),
                             M_each_direction=meters[str(k)])
        total.update(meters[str(k)])
    assert offline_cases == sites['23']['active']
    assert meters['offline_first_two'] == {'lookahead': 16}
    assert meters['prepare'] == {'qE2': 216, 'solve_D': 441}
    assert total == {'D_bridge': 33, 'W': 150, 'A2': 36, 'A': 59}
    sample = {k: np.concatenate([p[k] for p in pieces], axis=-1)[..., order] for k in pieces[0]}
    assert np.all(sample['level'] >= 33)
    return dict(route_sha256=route['hash'], cases=all_cases, level_ge_33=len(aligned),
                active_joins=sum(s['active'] for s in sites.values()),
                disabled_joins=sum(s['disabled_identity'] for s in sites.values()),
                sites=sites, mismatches=0,
                prepare_M_each_direction=meters['prepare'],
                joins_M_each_direction=dict(total), offline_first_two_cases=offline_cases,
                offline_first_two_M=meters['offline_first_two']['lookahead'],
                aligned_indices_le32_sha256=hashlib.sha256(ix.astype('<u4').tobytes()).hexdigest(),
                rank_seeds_le32_sha256=hashlib.sha256(ix[:512].astype('<u4').tobytes()).hexdigest()), sample


def save(name, value):
    body = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    (HERE/name).write_text(body+'\n', encoding='utf-8', newline='\n')


def main():
    v, sample = validate()
    print('VALUES', v['active_joins'], v['disabled_joins'], v['joins_M_each_direction'], flush=True)
    wire = wire_witness(sample)
    print('AFFINE', wire['25'], flush=True)
    seeds = j.subset(sample, slice(0, 512))
    rows = regularity(seeds)
    grades = {mode: graded(seeds, rows, mode) for mode in ('E', 'H')}
    assert grades['E']['critical'] == 4130 and grades['H']['critical'] == 2822
    print('GRADED', grades, flush=True)
    raw, full = triangle('bias'), triangle('full')
    assert (raw, full) == (158, 166)
    causal = sum(2*t + 2*(j.WIDTH[t+18] == 4) for t in TS)
    assert causal == v['joins_M_each_direction']['W']
    v.update(level='GF(4096) words, not gates', gate_T=None, peak_Q=None,
             binary_affine=dict(seeds=2048, control_excluded=True, ranks=wire),
             graded=dict(seeds=512, field_order=4096, tests=grades,
                         domain='Regular unit recurrences closed under the two nonzero scalings. '
                                'The 512 real seeds are not claimed to contain the entire orbits.'),
             restricted_rank=dict(raw_bias=raw, raw_numerator=full, H_causal_bias=causal,
                                  H_offline_bias_lower=causal//2,
                                  scope='Separate one-layer GF-bilinear models as defined in REPORT.md.'))
    missing = ['H prefix and K lifetimes, or a charged online replacement',
               'controls, masking, phase, scratch, cleanup, non-unit paths and early stops',
               'gate synthesis, resource totals and end-to-end verification']
    p = dict(build=False, net_saving=None, new_score=None, gate_T=None, peak_Q=None,
             grant_M_per_direction_if_7752_T_retained=math.ceil((j.room5(290)-7752)/84)-1,
             offline_H_bias_M_if_future_A5_supplied=causal-18+16,
             conditional_only='Different homogeneous actions. No subtraction from the existing tree.',
             missing=missing)
    assert p['grant_M_per_direction_if_7752_T_retained'] == 59
    hand = dict(track='astra_hankel',
                scope='Hankel series for all eight correlated joins. Word identities and restricted ranks.',
                verified=dict(active=v['active_joins'], disabled=v['disabled_joins'], errors=0,
                              raw_bias_rank=raw, raw_numerator_rank=full,
                              causal_H_bias_M=causal, prepare_M=657, joins_with_taps_M=278,
                              k25_affine=wire['25'], gate_T=None, peak_Q=None),
                projected=p, missing=missing, build=False, net_saving=None)
    save('receipt.json', dict(VERIFIED=v, PROJECTED=p))
    save('handoff.json', hand)
    print('VERIFIED astra_hankel', raw, full, causal, 'build=false net_saving=null', flush=True)


if __name__ == '__main__':
    main()

