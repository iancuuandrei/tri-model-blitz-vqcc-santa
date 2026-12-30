# SPDX-License-Identifier: Apache-2.0
r"""Two bordering columns of the order-nine moment matrix.
Run in this directory using python -I -B ..\guard.py check.py.
This is a fixed word program, not a reversible gate implementation.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import seven as j
import hashlib
import json
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
ZERO = ("M", "I", "S", "add", "const_mul", "mask12")
assert j.I[0] == 0


def mm(a, b):
    return np.bitwise_xor.reduce(j.mul(a[:, :, None], b[None, :, :]), axis=1)


def points(count):
    # Constant nonzero nodes. Include as many roots of unity as possible.
    order = max(q for q in (1, 3, 5, 7) if q <= count)
    a = np.arange(1, 4096, dtype=np.int32)
    b = a.copy()
    for _ in range(order-1):
        b = j.mul(b, a)
    roots = a[b == 1]
    assert len(roots) == order
    return np.concatenate((roots, a[b != 1][:count-order]))


def plan(n, tail):
    """Fixed projective evaluations. Infinity is always the last node."""
    x = points(n-1) if tail else np.r_[np.int32(0), points(n-2)]
    def value(dim):
        z = np.zeros((n, dim), np.int32)
        z[:-1, 0] = 1
        z[-1, -1] = 1
        for k in range(1, dim):
            z[:-1, k] = j.mul(z[:-1, k-1], x)
        return z
    v = value(n)
    a = np.hstack((v, np.eye(n, dtype=np.int32)))
    for k in range(n):
        l = k + np.flatnonzero(a[k:, k])[0]
        if k != l:
            a[[k, l]] = a[[l, k]]
        a[k] = j.mul(a[k], j.I[a[k, k]])
        col = a[:, k:k+1].copy()
        col[k] = 0
        a ^= j.mul(col, a[k])
    iv = a[:, n:]
    j.eq(mm(iv, v), np.eye(n, dtype=np.int32))
    if tail:
        left = np.ones((n, 2), np.int32)
        left[:-1, 0], left[-1, 0] = j.I[x], 0
        extra = mm(iv, left[:, :1])
        shift = mm(iv, j.mul(left[:, :1], v))
        shift[:, :1] ^= extra
        j.eq(shift, np.eye(n, k=1, dtype=np.int32))
        return left, v, np.hstack((iv, extra))
    left, right = value(2), value(n-1)
    for k in (0, 1):
        j.eq(mm(iv, j.mul(left[:, k:k+1], right)), np.eye(n, n-1, k=-k, dtype=np.int32))
    return left, right, iv


PLANS = {(n, 1): plan(n, 1) for n in range(2, 9)}
PLANS.update({(n, 0): plan(n, 0) for n in (9, 10)})


class Program:
    """Scalar counts per lane (sums of lists of words count all entries)."""
    def __init__(self):
        self.by = {}
        self.inv_outputs = []
        self.signals = {}

    def stage(self, name):
        self.cnt = self.by.setdefault(name, Counter())

    def book(self):
        tot = Counter()
        for v in self.by.values():
            tot.update(v)
        return dict(total={k: tot[k] for k in ZERO}, parts=self.by)

    def m(self, a, b):
        z = j.mul(a, b)
        self.cnt['M'] += len(z) if z.ndim == 2 else 1
        return z

    def inv(self, a):
        self.cnt['I'] += 1
        b = j.I[a]
        self.inv_outputs.append(b)
        return b

    def sq(self, a):
        self.cnt['S'] += len(a) if a.ndim == 2 else 1
        return j.sq(a)

    def add(self, *args):
        z = args[0]
        for a in args[1:]:
            z = z ^ a
            self.cnt['add'] += len(z) if z.ndim == 2 else 1
        return z

    def mask(self, c, a):
        self.cnt['mask12'] += len(a) if a.ndim == 2 else 1
        return np.where(c, a, 0)

    def lin(self, mat, a):
        # Dense fixed map. Bypass zero coefficients and copies of weight 1.
        nz = np.count_nonzero(mat, axis=1)
        self.cnt['const_mul'] += int(np.count_nonzero(mat > 1))
        self.cnt['add'] += int(np.maximum(nz-1, 0).sum())
        return mm(mat, a)

    def times_linear(self, f, a):
        # len(a)+1 evaluations including zero and infinity.
        lf, la, vi = PLANS[len(a)+1, 0]
        return self.lin(vi, self.m(self.lin(lf, f), self.lin(la, a)))

    def div(self, a, b, inv_b, last=False):
        # a = (l + d z) b + z^2 h. Only the known D_0 = 1 may be skipped.
        l = self.m(a[0], inv_b)
        t = self.m(l, b[1])
        d = self.m(self.add(a[1], t), inv_b)
        f = np.stack((l, d))
        if last:
            return f, None
        lf, lb, vi = PLANS[len(b)-1, 1]
        pointwise = self.m(self.lin(lf, f), self.lin(lb, b[1:]))
        tail = self.lin(vi, np.vstack((pointwise, t)))
        return f, self.add(a[2:], tail)

    def pair(self, f, g, x, y, z, t):
        # Columns f,g times [[x,y],[z,t]]. Seven products, 18 additions.
        a, b = f
        c, d = g
        m, add = self.m, self.add
        p = m(add(a, d), add(x, t))
        q = m(add(b, d), x)
        r = m(a, add(y, t))
        s = m(d, add(z, x))
        u = m(add(a, c), t)
        v = m(add(b, a), add(x, y))
        w = m(add(c, d), add(z, t))
        return (np.stack((add(p, s, u, w), add(q, s))),
                np.stack((add(r, u), add(p, q, r, v))))

    def border(self, A, B, inv_a):
        """One Schur RHS p=A0*y^7. Its shifted column needs only two heads.
        No past moments. Keep the last column open for the two new pivots.
        """
        m, add, sq = self.m, self.add, self.sq
        a, b, p = A, B, A[1:]
        inv_k, f, u, w = inv_a, {}, {}, {}
        rows, rhs = [], []
        for i in range(7, 0, -1):
            self.stage('column')
            u[i] = m(p[0], inv_k)
            if i == 1:
                f[i] = a
                w[i] = m(add(m(u[i], a[1]), u[2]), inv_k)
                break
            if i < 7:
                w[i] = m(add(p[1], m(u[i], a[1]), m(u[i+1], b[0])), inv_k)
            self.stage('old_divisions')
            inv_h = self.inv(b[0])
            f[i], r = self.div(a, b, inv_h, last=(i == 2))
            if r is not None:
                rows.append(r)
            self.stage('column')
            t = m(p[0], inv_h)
            p = add(p[1:], m(t, b[1:]))
            rhs.append(p)
            a, b, inv_k = b, r, inv_h
        self.signals.update(rows=rows, rhs=rhs, quotients=[f[i] for i in range(2, 8)],
                            coordinates=list(u.values()))
        self.stage('two_moment_pairs')
        low = m(f[7], sq(u[7]))
        high = None
        for i in (1, 3, 5):
            l, h = self.pair(f[i], f[i+1], sq(u[i]), sq(w[i]), sq(u[i+1]), sq(w[i+1]))
            low = add(low, l)
            high = h if high is None else add(high, h)
        return f[7], u[7], low, high

    def high_column(self, A, B, inv_a, f7, u7, f8, sig, residuals):
        # sig = (alpha,beta). Fold both displacements before squaring.
        self.stage('border_shift')
        m, add, sq = self.m, self.add, self.sq
        alpha, beta = sig
        w8 = add(beta, m(alpha, u7))
        high = m(f8, sq(w8))
        if not residuals:
            w7 = add(sq(u7), m(inv_a, add(A[2], m(alpha, B[0]))))
            return add(high, m(f7, sq(w7))), None
        # The alternative also returns all four E_j, so keep the two
        # contributions to row 7 separate and share E0 with that displacement.
        e0 = m(inv_a, alpha)
        a2 = m(A[2], inv_a)
        plain = m(f7, sq(add(sq(u7), a2)))
        high = add(high, m(f7, sq(m(B[0], e0))))
        return add(high, plain), (plain, w8, e0, a2)

    def incoming(self, A, inv_a, u7, sig, top, aux):
        # top + plain = A0^2 X[2:4]. E = A X (mod z^4).
        if aux is None:
            return None
        self.stage('return_E')
        plain, w8, e0, a2 = aux
        m, add = self.m, self.add
        beta = sig[1]
        gamma, eta = add(top, plain)
        e1 = m(inv_a, w8)
        e2 = m(inv_a, add(gamma, m(u7, beta), m(a2, sig[0])))
        e3 = m(inv_a, add(eta, m(u7, gamma), m(a2, beta), m(A[3], e0)))
        return np.stack((e0, e1, e2, e3))

    def forward(self, A, B, T, c, inv_a, residuals):
        f7, u7, low, high = self.border(A, B, inv_a)
        self.stage('new_pivots')
        m, add, sq = self.m, self.add, self.sq
        scaled = m(sq(A[0]), T)
        sig = add(scaled[:2], low)
        l = self.mask(c, self.inv(sig[0]))
        f8 = np.stack((l, m(sq(l), sig[1])))
        inc, aux = self.high_column(A, B, inv_a, f7, u7, f8, sig, residuals)
        self.stage('new_pivots')
        top = add(scaled[2:], high)
        tau = add(top, inc)
        v = m(sig[0], self.mask(c, self.inv(tau[0])))
        f9 = m(sq(v), tau)
        self.stage('new_rows')
        Q = self.times_linear(f8, A)
        Q[2:] = add(Q[2:], B)
        D = self.times_linear(f9, Q)
        D[2:] = add(D[2:], A)
        inv_d = self.inv(D[0])
        self.stage('occupied_bypass')
        Q[:2] = add(Q[:2], self.mask(~c, T[:2]))
        D[:2] = add(D[:2], self.mask(~c, T[2:]))
        return D, Q, inv_d, f8, f9, self.incoming(A, inv_a, u7, sig, top, aux)

    def backward(self, D, Q, c, inv_d, residuals):
        # The only arguments are physical outputs and a compile-time choice.
        self.stage('undo_rows')
        m, add, sq = self.m, self.add, self.sq
        inv_q = self.mask(c, self.inv(Q[0]))
        f9, A = self.div(D, Q, inv_q)
        inv_a = self.mask(c, self.inv(A[0]))
        f8, B = self.div(Q, A, inv_a)
        self.stage('undo_pivots')
        alpha = m(A[0], inv_q)
        sig = np.stack((alpha, m(f8[1], sq(alpha))))
        tau = m(f9, sq(m(A[0], inv_d)))
        f7, u7, low, high = self.border(A, B, inv_a)
        inc, aux = self.high_column(A, B, inv_a, f7, u7, f8, sig, residuals)
        self.stage('undo_pivots')
        top = add(tau, inc)
        raw = m(sq(inv_a), np.vstack((add(sig, low), add(top, high))))
        self.stage('occupied_bypass')
        T = add(raw, self.mask(~c, np.vstack((Q[:2], D[:2]))))
        return A, B, T, inv_a, f8, f9, self.incoming(A, inv_a, u7, sig, top, aux)


# All remaining routines are proof oracles and tests. They never supply a
# missing state to Program. The constants for layout follow rows35.wire_layout.
def layout():
    rows = {}
    a, b, t = [0], [], list(range(1, 71))
    for k in range(10):
        rows[k] = (a, b, t)
        a, b, t = t[:2]+b, a, t[2:]
    A, B, T = rows[7]
    D, Q, rest = rows[9]
    assert Q == T[:2]+B and D == T[2:4]+A and rest == list(range(19, 71))
    return A, B, T[:4], D, Q


def bez(a, b):
    """Upper triangle of (a(x)b(y)+b(x)a(y))/(x+y), x ascending."""
    x = a[::-1]
    y = np.vstack((b[::-1], np.zeros_like(b[:1])))
    n = len(b)
    c = j.blank(n*n, x.shape[1]).reshape(n, n, -1)
    for i in range(1, n+1):
        for k in range(i):
            z = j.mul(x[i], y[k]) ^ j.mul(x[k], y[i])
            for t in range(i-k):
                c[i-1-t, k+t] ^= z
    j.eq(c, c.swapaxes(0, 1))
    return c


def include(basis, *items):
    """Dimension over GF(2), columns are the real sample lanes."""
    for arr in items:
        for word in arr.reshape(-1, arr.shape[-1]):
            bits = np.packbits((word >> np.arange(12)[:, None]) & 1, axis=1, bitorder='little')
            for packed in bits:
                value = int.from_bytes(packed.tobytes(), 'little')
                while value:
                    pivot = value.bit_length()
                    if pivot not in basis:
                        basis[pivot] = value
                        break
                    value ^= basis[pivot]
    return len(basis)


def witness(src, dst, c, U, W, f8, f9, E, pf, pb):
    ix = np.flatnonzero(c)[:3840]
    assert len(ix) == 3840
    ai, bi, ti, di, qi = layout()
    A, B = src[ai][:, ix], src[bi][:, ix]
    D, Q = dst[di][:, ix], dst[qi][:, ix]
    z7, z8, z9 = bez(A, B), bez(Q, A), bez(D, Q)
    for small, big, row, scale in ((z7, z8, A, f8[0, ix]), (z8, z9, Q, f9[0, ix])):
        x = row[::-1]
        delta = j.mul(j.mul(x[:, None], x[None, :]), scale)
        delta[:-1, :-1] ^= small
        j.eq(delta, big)
    C = {len(a): a[np.triu_indices(len(a))] for a in (z7, z8, z9)}
    assert [len(x) for x in C.values()] == [28, 36, 45]
    # Give both senses all inverse outputs in both programs, even the output
    # packets, without charging them. No other arbitrary nonlinear advice.
    gifts = np.vstack(pf.inv_outputs + pb.inv_outputs + [U, W])[:, ix]
    one = np.ones_like(gifts[0])
    table = {}
    sig = {k: np.vstack(a)[:, ix] for k, a in pf.signals.items()}
    for key in sig:
        j.eq(sig[key], np.vstack(pb.signals[key])[:, ix])
    for name, a, b, packet in [('forward', src, dst, U), ('backward', dst, src, W)]:
        base = {}
        original = include(base, one, a[:, ix], packet[ix])
        bare = base.copy()
        with_packet = include(bare, b[:, ix], (W if name == 'forward' else U)[ix])
        granted = include(base, gifts)
        both = base.copy()
        finished = include(both, b[:, ix])
        assert (original, with_packet, granted, finished) == (865, 1105, 985, 1213)
        record = dict(input=original, with_final_data_and_packet_no_gifts=with_packet,
                      with_free_inverses=granted, with_final_data=finished)
        # Test the entire union, once with all gifted reciprocals and once
        # without. Full rank modulo the data ports proves every subset rank.
        full = include(both.copy(), *C.values(), *sig.values())
        assert full == finished+169*12
        assert include(bare, *C.values(), *sig.values()) == with_packet+169*12
        def record_cost(title, *values):
            final = finished + 12*sum(len(a) for a in values)
            record[title] = dict(rank=final, gain_bits=final-granted,
                                 min_M=(final-granted+11)//12)
        for i, k in ((7, 8), (7, 9), (8, 9)):
            record_cost('C%d_C%d_and_data' % (i, k), C[i], C[k])
        record_cost('C7_C8_C9_and_data', *C.values())
        record_cost('rows_rhs_and_data', sig['rows'], sig['rhs'])
        record_cost('rows_rhs_old_quotients_and_data',
                    sig['rows'], sig['rhs'], sig['quotients'])
        record_cost('rows_rhs_old_quotients_coordinates_and_data', *sig.values())
        record_cost('C7_C8_C9_and_Schur_and_data', *C.values(), *sig.values())
        assert record['C7_C8_C9_and_data']['rank'] == finished+109*12
        assert record['C7_C8_C9_and_Schur_and_data']['rank'] == finished+(109+60)*12
        table[name] = record
    # An additional *separate* model: the new-row circuit is unchanged.
    # Both sides of the residual projection use A,B and the same packet.
    mid = src[:, ix].copy()
    mid[ti] = E[:, ix]
    for name, a, b in [('T_to_E', src[:, ix], mid), ('E_to_T', mid, src[:, ix])]:
        base = {}
        original = include(base, one, a, U[ix])
        granted = include(base, gifts)
        bz = base.copy()
        middle = include(bz, C[7])
        final = include(bz, b)
        table[name] = dict(input=original, with_free_inverses=granted, with_C7=middle,
                           rank=final, gain_bits=final-granted, min_M=(final-granted+11)//12)
    floors = {}
    for key, row in table['forward'].items():
        if isinstance(row, dict):
            floors[key] = 42*(row['min_M']+table['backward'][key]['min_M'])
    separate = 1890+1914+42*(table['T_to_E']['min_M']+table['E_to_T']['min_M'])
    # The 109 upper-triangle words + 60 Schur words have full binary
    # dimension even modulo both ports and the inverse gifts.
    assert 42*(2*19+108) == 6132 and 42*(2*19+107) == 6090
    assert 42*(2*20+128-22) == 6132
    return dict(joint_witness=dict(C_words=109, Schur_words=60, added_bits=169*12,
                    added_bits_from_C_only=109*12, combined_projection_words_sufficient=108,
                    conditional_42T_at_108_words=6132,
                    conditional_42T_one_direction_all_three_C=42*(2*19+109),
                    conditional_42T_two_smallest_C_each_with_any_22_other_words_total=6132),
                first_active_weighted=len(ix), lanes_sha256=j.sha(ix.astype('<u4')),
                granted='Union of inverse outputs, including both packets, in the two counted programs.',
                ranks=table, conditional_42T_roundtrip_lower=floors,
                conditional_42T_separate_C7_plus_fixed_pivots=separate)


def verify():
    ai, bi, ti, di, qi = layout()
    nall, off, a7, b6 = 0, 0, 0, 0
    by_group = dict(weighted=0, historical=0, directed=0)
    active = 0
    ledger, ranks = {}, None
    streams = {k: hashlib.sha256() for k in ('control', 'input', 'E', 'pivots', 'output', 'inpacket', 'outpacket')}
    for pos, v, hit, A, B, T, D, Q in j.batches7():
        n = len(hit)
        assert pos == nall
        nall += n
        off += j.pop(~hit)
        a7 += j.pop(A[7] == 0)
        b6 += j.pop(B[6] == 0)
        for key in by_group:
            sl = j.COHORTS[key]
            by_group[key] += j.pop(hit & (np.arange(pos, pos+n) >= sl.start) & (np.arange(pos, pos+n) < sl.stop))
        active += j.pop(hit)
        # Only prepare the actual incoming state. A literal (1,S) on bypass.
        src = np.vstack((np.ones(n, dtype=np.int32), v['S']))
        src[np.ix_(ai, hit)] = A
        src[np.ix_(bi, hit)] = B
        j.eq(src[ti][:, hit], T)
        U = np.zeros(n, dtype=np.int32)
        U[hit] = j.I[A[0]]
        # Independent comparison state and tape f data used only after calls.
        expected = src.copy()
        expected[np.ix_(di, hit)] = D
        expected[np.ix_(qi, hit)] = Q
        expected_W = np.zeros_like(U)
        expected_W[hit] = j.I[D[0]]
        control = hit.copy()
        for explicit in (False, True):
            tag = 'with_E' if explicit else 'folded'
            pf = Program()
            d, q, W, f8, f9, e = pf.forward(src[ai], src[bi], src[ti], control, U.copy(), explicit)
            out = src.copy()
            out[di], out[qi] = d, q
            j.eq(out, expected)
            j.eq(W, expected_W)
            j.eq(control, hit)
            j.eq(out[:, ~hit], src[:, ~hit])
            j.eq(W[~hit], np.zeros_like(W[~hit]))
            j.eq(np.vstack((f8, f9))[:, hit], v['f'][7:9][:, :, hit].reshape(4, -1))
            assert not np.any(f8[:, ~hit]) and not np.any(f9[:, ~hit])
            pb = Program()
            a, b, t, u, g8, g9, e_back = pb.backward(out[di], out[qi], control, W.copy(), explicit)
            back = out.copy()
            back[ai], back[bi], back[ti] = a, b, t
            j.eq(back, src)
            j.eq(control, hit)
            j.eq(u, U)
            j.eq(f8, g8)
            j.eq(f9, g9)
            record = dict(forward=pf.book(), backward=pb.book())
            assert record == ledger.setdefault(tag, record)
            if not explicit:
                assert e is None and e_back is None
                if pos == 0:
                    fast_f, fast_b = pf, pb
                continue
            j.eq(e, e_back)
            assert not e[:, ~hit].any()
            # Independent E reference from all 70 moments, inaccessible in Program.
            E = np.stack([np.bitwise_xor.reduce(j.mul(A, v['S'][7+i:15+i, hit][::-1]), axis=0)
                          for i in range(4)])
            j.eq(e[:, hit], E)
            if pos == 0:
                ranks = witness(src, out, control, U, W, f8, f9, e, fast_f, fast_b)
            for k, x in (('control', control[None, :]), ('input', src), ('E', e),
                         ('pivots', np.vstack((f8, f9))), ('output', out),
                         ('inpacket', U[None, :]), ('outpacket', W[None, :])):
                streams[k].update(j.canonical_bytes(x))
    assert (nall, active, off, a7) == (103078, 102209, 869, 28)
    hashes = {k: v.hexdigest() for k, v in streams.items()}
    prior = j.rec6('recent')['VERIFIED']['sites']['7']
    assert hashes['control'] == prior['control_sha'] and by_group == prior['active_cohorts']
    assert hashes['output'] == prior['rows_E']['output_hash']
    tests = dict(rows=nall, active=active, bypass=off, active_cohorts=by_group,
                 active_A7_zero=a7, active_B6_zero=b6, mismatches=0,
                 checks=['All 71 physical words, packet and supplied c forward and backward in both schedules.',
                         'The two 2-word quotients against reference on active and zero on bypass.',
                         'Four incoming E words in each sense in with_E, zero on bypass.',
                         'Displacement C8-C7 and C9-C8 on the rank witness.'],
                 sha256_u16le_per_case=hashes, matched_recent_control_and_output=True)
    return tests, ledger, ranks


def write(filename, data):
    path = HERE / filename
    doc = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if '--replay' in sys.argv:
        assert path.read_text(encoding='utf-8') == doc
    else:
        path.write_text(doc, encoding='utf-8')


def main():
    tests, ledger, ranks = verify()
    prices = {}
    for kind, sens in ledger.items():
        total = {key: sum(v['total'][key] for v in sens.values()) for key in ZERO}
        prices[kind] = dict(roundtrip=total, only_M_at_42T=42*total['M'],
                            M_and_masks_at_42T_12T=42*total['M']+12*total['mask12'])
    assert [prices[k]['only_M_at_42T'] for k in ('folded', 'with_E')] == [12390, 13314]
    assert [tuple(ledger[k][d]['total'][key] for key in ('M', 'I'))
            for k in ('folded', 'with_E') for d in ('forward', 'backward')] == [
                (146, 9), (149, 8), (157, 9), (160, 8)]
    assert ranks['conditional_42T_separate_C7_plus_fixed_pivots'] == 6450
    scope = ('7→9 pe traseul regulat cu bit furnizat. Din (A,B,T,c/A₀) la (D,Q,c/D₀) '
             'și înapoi. Cele 52 de cuvinte rămase și ramura oprită sunt păstrate.')
    track = 'astra_direct'
    nulls = dict(gates=None, gate_T=None, HMR=None, phase=None, scratch=None, Q=None,
                 global_Q=None, complete_T=None, new_score=None)
    summary = dict(rows=tests['rows'], active=tests['active'], off=tests['bypass'],
                   A7_zero=tests['active_A7_zero'], mismatches=tests['mismatches'],
                   output_sha256=tests['sha256_u16le_per_case']['output'],
                   word_totals={k: {d: x['total'] for d, x in item.items()} for k, item in ledger.items()},
                   rank_samples=ranks['first_active_weighted'], joint_independent_bits=169*12,
                   **nulls)
    ver = dict(track=track, scope=scope, level='GF(4096) words only', checks=tests,
               exact_per_lane=ledger, rank_witness=ranks,
               counting=('M variable products, I reciprocals extended by zero, S squares, '
                         'add field XORs, const_mul fixed scalings other than 0 and 1, mask12 '
                         'a supplied bit or its complement applied to a field word. '
                         'Static interpolation plans, references and rank tests are outside the map.'),
               **nulls)
    missing = ['Un calcul care evită suficienți coeficienți independenți din martorul de rang.',
               'Implementarea reversibilă a inversărilor și a registrelor temporare în limita de 889 Q.',
               'Porțile, semnele HMR, faza, curățarea, controlul, salturile și integrarea globală.']
    proj = dict(build=False, net_saving=None, target_internal_T_exclusive=6120,
                max_products_at_42T_ignoring_all_else=145, schedules=prices,
                no_go_scope=('Model pe cuvinte cu operații afine binare, inversele din martor acordate '
                             'gratuit și produse la 42 T. În cele două sensuri, 108 cuvinte independente '
                             'din familia testată impun cel puțin 146 M, adică 6132 T. '
                             'Limita nu se aplică porților arbitrare.'),
                masks_only_at_12T_each=144,
                no_build_reason='Produsele singure depășesc pragul. Inversările nu au primit un tarif.',
                missing=missing, **nulls)
    hand = dict(track=track, scope=scope, verified=summary, projected=proj,
                missing=missing, build=False, net_saving=None)
    write('receipt.json', dict(VERIFIED=ver, PROJECTED=proj))
    write('handoff.json', hand)
    print('VERIFIED', summary, flush=True)
    print('PROJECTED', prices, 'build=false net_saving=null', flush=True)


if __name__ == '__main__':
    main()
