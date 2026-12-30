# SPDX-License-Identifier: Apache-2.0
"""A two-column dual projection. All arithmetic tests use the fixed council tape."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import six as j

import json
import hashlib
import numpy as np

M, sq, I = j.mul, j.sq, j.I
SITES = tuple(range(5, 34, 2))
HERE = Path(__file__).resolve().parent


def rank(rows):
    a = rows.astype(np.int32)
    p = 0
    for col in range(a.shape[1]):
        hits = np.flatnonzero(a[p:, col])
        if not len(hits):
            continue
        k = p + hits[0]
        if k != p:
            a[[k, p]] = a[[p, k]]
        a[p, col:] = M(a[p, col:], I[a[p, col]])
        if p + 1 < len(a):
            a[p+1:, col:] ^= M(a[p+1:, col:col+1], a[p, col:])
        p += 1
        if p == len(a):
            break
    return p


def mm(a, b):
    # Constant GF-linear maps are free in the word product count only.
    return np.bitwise_xor.reduce(M(a[:, :, None], b[None, :, :]), axis=1)


def inverse(v):
    n = len(v)
    a = np.hstack((v, np.eye(n, dtype=np.int32)))
    for k in range(n):
        h = k + np.flatnonzero(a[k:, k])[0]
        if h != k:
            a[[h, k]] = a[[k, h]]
        a[k] = M(a[k], I[a[k, k]])
        coeff = a[:, k:k+1].copy()
        coeff[k] = 0
        a ^= M(coeff, a[k])
    j.eq(a[:, :n], np.eye(n, dtype=np.int32))
    return a[:, n:]


def plans():
    """Recover (M I + L shift) b with n products once L b_1 is paid."""
    out = {}
    for n in range(2, 33):
        x = np.arange(1, n+1, dtype=np.int32)
        v = np.ones((n, n), dtype=np.int32)
        for k in range(1, n):
            v[:, k] = M(v[:, k-1], x)
        iv = inverse(v)
        rx = I[x][:, None]
        shift = M(rx, v)
        shift[:, 0] ^= rx[:, 0]
        j.eq(mm(iv, v), np.eye(n, dtype=np.int32))
        j.eq(mm(iv, shift), np.eye(n, k=1, dtype=np.int32))
        out[n] = v, iv, rx
    return out


class Count:
    """Count variable field operations, excluding reference tests."""
    def __init__(self):
        self.products = 0
        self.inverses = 0

    def mul(self, a, b):
        self.products += 1 if a.ndim == b.ndim == 1 else max(
            x.shape[0] if x.ndim > 1 else 1 for x in (a, b))
        return M(a, b)

    def inv(self, a):
        self.inverses += 1
        return I[a]


def strassen(a, b, e, f, c, d, g, h, prod):
    # [[a,e],[b,f]] @ [[c,d],[g,h]], output in column-major order
    v1 = prod(a ^ f, c ^ h)
    v2 = prod(b ^ f, c)
    v3 = prod(a, d ^ h)
    v4 = prod(f, g ^ c)
    v5 = prod(a ^ e, h)
    v6 = prod(a ^ b, c ^ d)
    v7 = prod(e ^ f, g ^ h)
    return np.stack((v1 ^ v4 ^ v5 ^ v7, v2 ^ v4,
                     v3 ^ v5, v1 ^ v2 ^ v3 ^ v6))


def tail(b, l, d, lb1, maps, prod):
    v, iv, rx = maps[len(b)]
    return mm(iv, prod(d ^ M(rx, l), mm(v, b)) ^ M(rx, lb1))


def frame(a, b, packet, maps, cnt, trace=None, interpolate=True):
    """Only live rows and the supplied masked inverse. No moments or f tape."""
    prod = cnt.mul
    m = len(b)
    r = a[1:]  # k_m*x^m mod a_m, as coefficients from x^(m-1) down
    prev = None
    alpha = packet
    rest = j.blank(4, len(packet))
    for i in range(m, 0, -1):
        u = prod(alpha, r[0])
        if i > 1:
            beta = cnt.inv(b[0])
            l = prod(a[0], beta)
            lb1 = prod(l, b[1])
            d = prod(a[1] ^ lb1, beta)
            t = prod(r[0], beta)
            if i == m:
                w = prod(alpha, r[1]) ^ sq(u)
            else:
                w = prod(alpha, r[1] ^ prod(u, a[1]) ^ prod(prev, b[0]))
            rn = r[1:] ^ prod(t, b[1:])
            if i == 2:
                # The last row is the known constant D_0 = 1.
                bn = np.ones_like(b[:1])
            elif interpolate:
                bn = a[2:] ^ tail(b[1:], l, d, lb1, maps, prod)
            else:
                # Diagonals of the exact same linear maps, for batch checking.
                bn = a[2:] ^ prod(d, b[1:])
                bn[:-1] ^= prod(l, b[2:])
            if trace is not None:
                trace['inv'].append(beta)
                trace['states'].extend((rn, bn) if i > 2 else (rn,))
                trace['lt'].extend((l, d, t))
                if 'tail' in trace:
                    trace['tail'][i] = (np.vstack((a, b, r, alpha, beta, l, d, lb1, t, u, w)),
                                        np.vstack((rn, bn)) if i > 2 else rn)
        else:
            l, d = a
            w = prod(alpha, prod(u, a[1]) ^ prev)
        if trace is not None:
            trace['dot'].append((l, d, u, w))
        if i == m:
            top = (np.stack((l, d)), u, w, a[0], b[0])
        elif i % 2 == 0:
            parked = (l, d, sq(u), sq(w))
        else:
            l0, d0, u0, w0 = parked
            rest ^= strassen(l0, d0, l, d, u0, w0, sq(u), sq(w), prod)
        if i > 1:
            a, b, r, alpha, prev = b, bn, rn, beta, u
    return top, rest, sq(packet)


def apply(frame0, value, prod, reverse=False, fused=True):
    (f, u, w, a0, b0), rest, mask = frame0
    lower = value[:2] ^ prod(mask, rest[:2] ^ prod(f, sq(u)))
    if fused:
        x = value[0] if reverse else lower[0]
        w = w ^ prod(a0, prod(b0, x))
    upper = value[2:] ^ prod(mask, rest[2:] ^ prod(f, sq(w)))
    return np.vstack((lower, upper))


def cost(m):
    # n tail products twice except for the known D_0.
    parts = dict(tails=m*(m-1)-1, quotients=3*(m-1), dual=5*m-4,
                 dot=7*((m-1)//2)+4, scale=4, fold_H=2)
    return dict(parts=parts, M=sum(parts.values()), I=m-1,
                M_delta_only=sum(parts.values())-2, formal_separate_lower_M=m*(m+2))


def rank_test(p, active7, maps):
    # A true subset of the weighted trajectories. Codes here are GF elements.
    idx = np.flatnonzero(active7[p['sel']])[:512]
    assert len(idx) == 512
    a, b, val = (p[key][:, idx] for key in ('A', 'B', 'T'))
    z = {'tail': {}, 'dot': [], 'inv': [], 'states': [], 'lt': []}
    cnt = Count()
    f = frame(a, b, I[a[0]], maps, cnt, trace=z)
    h = apply(f, val, cnt.mul)
    j.eq(h, p['H'][:, idx])
    common = np.vstack((np.ones_like(a[0]), a, b, val, I[a[0]]))
    tails = {}
    for i, (live, results) in z['tail'].items():
        linear = np.vstack((common, live))
        r0, r1 = rank(linear), rank(np.vstack((linear, results)))
        tails[i] = dict(linear=r0, augmented=r1, increase=r1-r0)
    ld = np.vstack([v[:2] for v in z['dot']])
    uw = np.vstack([v[2:] for v in z['dot']])
    uw[1] ^= M(a[0], M(b[0], h[0]))
    cols = sq(uw)
    base = np.vstack((common, ld, uw, cols))
    cross = M(ld[:, None, :], cols[None, :, :]).reshape(100, -1)
    r0, r1 = rank(base), rank(np.vstack((base, cross)))
    return dict(samples=len(idx), tails=tails,
                dot=dict(linear=r0, augmented=r1, increase=r1-r0),
                M=cnt.products, I=cnt.inverses)


def binary_test(p, raw_tail, maps):
    # Every signal is a vector over actual test lanes. Count dimension
    # across time, not simultaneously resident registers.
    a, b, val = (p[key] for key in ('A','B','T'))
    m, n = b.shape
    assert n == 2048 and p['sel'].all()
    z = {'dot': [], 'inv': [], 'states': [], 'lt': []}
    cnt = Count()
    f = frame(a, b, I[a[0]], maps, cnt, trace=z, interpolate=False)
    h = apply(f, val, cnt.mul)
    j.eq(h, p['H'])
    start = np.vstack((a, b, raw_tail, I[a[0]]))
    assert len(start) == 72
    piv = {}
    def absorb(words):
        for row in np.vstack(words):
            if len(piv) == n:
                break
            assert row.min() >= 0 and row.max() < 4096
            for bit in range(12):
                pack = np.packbits((row >> bit) & 1, bitorder='little')
                w = int.from_bytes(pack.tobytes(), 'little')
                while w:
                    r = w.bit_length()
                    if r not in piv:
                        piv[r] = w
                        break
                    w ^= piv[r]
        return len(piv)
    base = absorb([np.ones_like(a[0]), start])
    granted = absorb(z['inv'])
    chain = absorb(z['states'])
    ratios = absorb(z['lt'])
    dual = absorb([v[2:] for v in z['dot']])
    out = absorb(h)
    # Same union of required signals for either direction. A uniform
    # dimension ceiling grants the packet and every scalar pivot inverse.
    maximum = 1 + 12*(72 + m - 1)
    assert granted <= maximum and out <= n
    return dict(samples=n, base=base, free_pivots=granted, with_states=chain,
                with_quotients_and_t=ratios, with_dual=dual, with_H=out,
                free_upper=maximum, gain_bits_at_least=out-maximum,
                lower_M=(out-maximum+11)//12)


def evaluate(v, m, p, maps):
    # Active rows match site6. Inactive rows carry occupied input data.
    sel = p['sel']
    n = len(sel)
    source = v['S']
    a = source[:m+1].copy()
    b = np.vstack((source[m+1:2*m], np.ones_like(source[0])))
    a[:, sel] = p['A']
    b[:, sel] = p['B']
    val = source[2*m:2*m+4]
    j.eq(val[:,sel], p['T'])
    packet = np.zeros(n, dtype=np.int32)
    packet[sel] = I[a[0,sel]]
    cnt = Count()
    f = frame(a, b, packet, maps, cnt, interpolate=(m == 5))
    h = apply(f, val, cnt.mul)
    x = apply(f, val, M, fused=False)
    j.eq(x[:,sel], p['X'])
    j.eq(h[:,sel], p['H'])
    j.eq(x[:,~sel], val[:,~sel])
    j.eq(h[:,~sel], val[:,~sel])
    j.eq(apply(f, h, M, reverse=True), val)
    j.eq(apply(f, x, M, reverse=True, fused=False), val)
    assert cnt.inverses == m-1
    if m == 5:
        assert cnt.products == cost(m)['M']
    else:
        assert cnt.products == cost(m)['M'] + (m-2)*(m-1)//2
    return h, x ^ val


def reference_sites(v):
    # Reuse the forward row walk in the oracle only. Equivalent to site6
    # at each degree, including a possibly empty set of active lanes.
    n = len(v['level'])
    a = np.ones((1, n), dtype=np.int32)
    b = a[:0]
    for m, f in enumerate(v['f'][:33], start=1):
        next_a = j.blank(m+1, n)
        next_a[:-1] = M(a, f[0])
        next_a[1:] ^= M(a, f[1])
        if len(b):
            next_a[2:] ^= b
        a, b = next_a, a
        if m not in SITES:
            continue
        sel = v['level'] >= m
        aa, bb = a[:, sel], b[:, sel]
        s = v['S'][:, sel]
        x, h, e = j.head6(s, m, aa, bb)
        yield m, dict(sel=sel, A=aa, B=bb, T=s[2*m:2*m+4], X=x, H=h, e=e)


def witnesses(data, maps):
    # Same full ordinary paths at all fifteen cuts. Check the counted
    # interpolation on actual inputs as well as on both coefficient maps.
    ranks = {}
    audit = None
    for m, p in reference_sites(data):
        a, b, t = (p[key][:, :64] for key in ('A', 'B', 'T'))
        cnt = Count()
        f = frame(a, b, I[a[0]], maps, cnt)
        h = apply(f, t, cnt.mul)
        j.eq(h, p['H'][:, :64])
        j.eq(apply(f, t, M, fused=False), p['X'][:, :64])
        j.eq(apply(f, h, M, reverse=True), t)
        assert (cnt.products, cnt.inverses) == (cost(m)['M'], m-1)
        if m == 5:
            audit = rank_test(p, data['level'] >= 7, maps)
            assert [r['increase'] for r in audit['tails'].values()] == [8, 6, 4, 1]
            assert audit['dot']['increase'] == 100
        ranks[m] = binary_test(p, data['S'][2*m:], maps)
    assert ranks[5]['lower_M'] == 45
    return ranks, audit


def main():
    maps = plans()
    runs = {m: dict(active=[0, 0, 0], inactive=0, zero_top_A=0, zero_top_B=0) for m in SITES}
    streams = {m: (hashlib.sha256(), hashlib.sha256()) for m in SITES}
    sample, indices = [], []
    total = used = 0
    limits = ((0, 102400), (102400, 102414), (102414, 103078))
    for pos, v in j.batches6():
        assert pos == total
        n = len(v['level'])
        total += n
        where = np.arange(pos, pos+n)
        if used < 2048:
            take = np.flatnonzero((v['level'] == 35) & (where < 102400))[:2048-used]
            if len(take):
                sample.append(j.subset(v, take))
                indices.extend(where[take].tolist())
                used += len(take)
        for m, p in reference_sites(v):
            if pos == 0:
                direct = j.site6(v, m)
                for k, arr in p.items():
                    assert np.array_equal(direct[k], arr)
            h, delta = evaluate(v, m, p, maps)
            counts = runs[m]
            sel = p['sel']
            for k, (lo, hi) in enumerate(limits):
                counts['active'][k] += int(np.count_nonzero(sel & (where >= lo) & (where < hi)))
            counts['inactive'] += int(np.count_nonzero(~sel))
            counts['zero_top_A'] += int(np.count_nonzero(p['A'][-1] == 0))
            counts['zero_top_B'] += int(np.count_nonzero(p['B'][-1] == 0))
            for dig, arr in zip(streams[m], (delta, h)):
                dig.update(j.canonical_bytes(arr.T))
    assert total == 103078 and used == 2048
    for m in SITES:
        info = runs[m]
        assert sum(info['active']) + info['inactive'] == total
        info['delta_sha256'], info['H_sha256'] = [d.hexdigest() for d in streams[m]]
    paths = {k: np.concatenate([r[k] for r in sample], axis=-1) for k in sample[0]}
    ranks, audit = witnesses(paths, maps)
    active = [sum(r['active'][k] for r in runs.values()) for k in range(3)]
    inactive = sum(r['inactive'] for r in runs.values())
    counts = {m: cost(m) for m in SITES}
    whole = dict(M=sum(v['M'] for v in counts.values()), I=sum(v['I'] for v in counts.values()),
                 lower_M=sum(v['lower_M'] for v in ranks.values()))
    later = {k: whole[k] - (ranks[5] if k == 'lower_M' else counts[5])[k] for k in whole}
    # Remove the old third join and both assumptions for the other fourteen
    # exactly once. These numbers set ceilings, not gate estimates.
    cap = j.room6()
    fixed = 180582 - 65016 - 12768 - 2*4161
    assert fixed == 102798 - 2*4161 == 94476
    budget = dict(reference_only_T=180582, fixed_after_replacing_15_T=fixed,
                  assumed_T_per_M=42, cap_5_M=int((cap-(180582-2*4161))/84),
                  cap_15_M=int((cap-fixed)/84))
    assert budget['cap_5_M'] == 34 and budget['cap_15_M'] == 960
    assert whole['lower_M'] > budget['cap_15_M']
    checks = dict(cohorts=['weighted', 'historical', 'directed'], cases=total,
                  per_site=runs, active_site_cases=active, inactive_site_cases=inactive,
                  site_cases=total*len(SITES), mismatches=0,
                  checks=['delta=X+T', 'T to H', 'X to T', 'H to T', 'occupied bypass'],
                  reference='Incremental rows6 walk plus head6. Compared with site6 on the first 4096 at every cut.',
                  hashes='SHA256 per site, canonical_bytes of transposed output in tape order, including inactive lanes.')
    ver = dict(track='astra_dual', arithmetic='GF(4096), word level only', validation=checks,
               rank_cases='First 2048 weighted paths with level=35. Modular test uses first 512 of these.',
               rank_indices_sha256=hashlib.sha256(np.asarray(indices, dtype='<u4').tobytes()).hexdigest(),
               binary_ranks=ranks, rank_5_separate_modules=audit,
               exact_per_direction_word_counts=counts, sites_7_to_33=later, sites_5_to_33=whole,
               scope='lower_M counts 12-bit product outputs when the indicated row, residual, quotient and dual signals are formed, even at different times. Each cut starts fresh. Every pivot inverse in the algorithm is granted.',
               interpolation='All n=2..32 coefficient maps checked. Counted schedule on all m=5 lanes and 64 active per other cut. Remaining validation uses identical diagonals.',
               gate_T=None, Q=None)
    missing = ['Circuit reversibil în 889 Q, temporare, curățare și faze HMR.',
               'Costul fizic al inverselor, controlului, salturilor și interfeței S3.',
               'O metodă care evită materializarea stărilor duale testate.']
    proj = dict(conditional_word_budget=budget, build=False, net_saving=None,
                gate_T=None, Q=None, new_score=None, missing=missing)
    hand = dict(track='astra_dual', scope='T → H din A, B și c/A0 la m impar 5…33, control furnizat.',
                verified=dict(site_cases=checks['site_cases'], active=sum(active), inactive=inactive,
                              mismatches=0, m5=counts[5], lower_M_5=ranks[5]['lower_M'],
                              all_15=whole, Q=None, gate_T=None),
                projected=proj, missing=missing, build=False, net_saving=None)
    for name, obj in [('receipt.json', dict(VERIFIED=ver, PROJECTED=proj)), ('handoff.json', hand)]:
        (HERE/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('VERIFIED', runs[5], active, inactive, audit, ranks[5], whole, later, budget, flush=True)


if __name__ == '__main__':
    main()
