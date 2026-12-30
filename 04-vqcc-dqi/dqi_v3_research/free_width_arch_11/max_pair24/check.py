# SPDX-License-Identifier: Apache-2.0
r"""A reversible, two-row DQI quadratic-place kernel. Run in max_pair24 via
python -I -B ..\guard.py check.py with the CPU prefix in the assignment.
Only the arithmetic digit itself is charged. The inputs come from m=17.
"""
from pathlib import Path
from functools import cache
import hashlib
import importlib.util
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
R9 = LAB / 'free_width_arch_09'
R10 = LAB / 'free_width_arch_10'
sys.path.insert(0, str(R10 / 'chair'))
import no_projection as j

M, sq, inv, root = j.mul, j.sq, j.I, j.ref.sqrt_table
D = 2048
# M = multiplication, D = division, T = M^T, IT = (M^-1)^T.
MODES = {'forward_down': ('D', 'D'), 'forward_up': ('M', 'IT'),
         'return_down': ('D', 'T'), 'return_up': ('M', 'M')}
INVERSE = {'D': 'M', 'M': 'D', 'T': 'IT', 'IT': 'T'}


def read_place():
    spec = importlib.util.spec_from_file_location('dqi_place_pair24', HERE.parent/'max_place'/'check.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def add(s, src, dest):
    for i, k in zip(src, dest, strict=True):
        s.cx(i, k)


def linear(s, src, dest, columns, phase=False):
    """XOR a public binary map into wires, or pay its HMR coefficients."""
    for q, x in zip(src, columns, strict=True):
        for k, dst in enumerate(dest):
            if (int(x) >> k) & 1:
                if phase:
                    s.pay_z(dst, q)
                else:
                    s.cx(q, dst)


@cache
def phase_terms(k):
    """Reuse each pair of input parities across all requested HMR outputs."""
    # Get the exact public tensor used by xorprod at this width.
    def bits(v):
        return tuple(i for i in range(k) if (v >> i) & 1)

    class Tensor:
        def emit_bipartite(self, left, right, dest, tensor):
            self.terms = tuple((bits(l), bits(r), bits(out)) for l, r, out in tensor)

    collector = Tensor()
    j.xorprod(collector, list(range(k)), list(range(k, 2*k)), list(range(2*k, 3*k)))
    terms = collector.terms
    assert len(terms) == {3: 6, 6: 15, 12: 42}[k]
    return terms


def payprod(s, x, y, marks):
    """Sign of a product, with just one compute/uncompute per tensor term."""
    assert len(x) == len(y) == len(marks)
    for left, right, outputs in phase_terms(len(x)):
        a, b = x[left[0]], y[right[0]]
        for k in left[1:]:
            s.cx(x[k], a)
        for k in right[1:]:
            s.cx(y[k], b)
        for k in outputs:
            s.pay_cz(marks[k], a, b)
        for k in reversed(right[1:]):
            s.cx(y[k], b)
        for k in reversed(left[1:]):
            s.cx(x[k], a)


def pay(s, marks, value):
    for m, i in zip(marks, value, strict=True):
        s.pay_z(m, i)
    s.settle(marks)


@cache
def norm_columns():
    squares = sq(1 << np.arange(12, dtype=np.int32))
    return tuple(squares.tolist()), tuple(M(D, squares).tolist())


def norm(s, c, erase=None):
    """Compute N=a^2+ab+D b^2 or erase it via the held denominator."""
    if erase is None:
        w = s.alloc(12)
        j.xorprod(s, *c, w)
    else:
        w = s.hmr(erase)
        payprod(s, *c, w)
    for x, cols in zip(c, norm_columns(), strict=True):
        linear(s, x, w, cols, erase is not None)
    if erase is not None:
        s.settle(w)
    return w


def raw(s, c, row, op):
    """Multiply by C or its conjugate; measure both OLD coordinates.

    Transposition is conjugation surrounded by J (public word reversal).
    Return the debts in J coordinates and the inverse's conjugation flag.
    """
    div, tr = op in ('D', 'IT'), op in ('T', 'IT')
    z = row[::-1] if tr else row
    a, b = c
    x, y = z
    u, v = s.alloc(12), s.alloc(12)
    conjugated = tr ^ div
    if conjugated:
        add(s, b, a)
    # v=a*x, u=v+D*b*y, then v+= (a+b)*(x+y).
    j.xorprod(s, a, x, v)
    add(s, v, u)
    dy, restore = j.hold(s, [y], [D])
    j.xorprod(s, b, dy, u)
    restore()
    add(s, b, a)
    add(s, y, x)
    j.xorprod(s, a, x, v)
    add(s, y, x)
    if not conjugated:
        add(s, b, a)
    s.swap(x, u)
    s.swap(y, v)
    return z, (s.hmr(u), s.hmr(v)), not conjugated, div


def pay_component(s, item, k, factor):
    """HMR for one coefficient of the inverse map. No factor is measured here."""
    (x, y), (mx, my), conj, _ = item
    if k == 0:
        payprod(s, factor, x, mx)
        payprod(s, factor, y, my)
    else:
        # x_old += factor * (D*y + conj*x)
        # y_old += factor * (x + (1+conj)*y)
        dy, restore = j.hold(s, [y], [D])
        if conj:
            add(s, x, dy)
        payprod(s, factor, dy, mx)
        if conj:
            add(s, x, dy)
        restore()
        if not conj:
            add(s, y, x)
        payprod(s, factor, x, my)
        if not conj:
            add(s, y, x)


def act(s, c, items, p):
    """p=1/N. All pending scale signs will use N after it becomes available."""
    scale_debt = []
    for z, _, _, div in items:
        if div:
            for x in z:
                y = s.alloc(12)
                j.xorprod(s, p, x, y)
                s.swap(x, y)
                scale_debt.append((s.hmr(y), x))
    for k, component in enumerate(c):
        for item in items:
            if item[-1]:
                pay_component(s, item, k, component)
        if any(not item[-1] for item in items):
            coeff = s.alloc(12)
            j.xorprod(s, p, component, coeff)
            for item in items:
                if not item[-1]:
                    pay_component(s, item, k, coeff)
            mask = s.hmr(coeff)
            payprod(s, p, component, mask)
            s.settle(mask)
    for _, pair, _, _ in items:
        for mask in pair:
            s.settle(mask)
    return scale_debt


def pay_scale(s, n, debt):
    for mask, x in debt:
        payprod(s, n, x, mask)
        s.settle(mask)


def wide(s, c, items):
    n = norm(s, c)
    p = j.make(s, n, False)
    debt = act(s, c, items, p)
    pay_scale(s, n, debt)
    j.clear(s, n, p, False)
    norm(s, c, n)


def tower(s, w, back=False):
    s.apply_linear(w, j.g.quad_basis(len(w))['from_ops' if back else 'to_ops'])


@cache
def small_cols(k):
    """Fixed columns in the base fields of the 6- and 12-bit tower levels."""
    delta = j.g.quad_basis(2*k)['delta']
    modulus = {3: j.g.MOD3, 6: j.g.MOD6}[k]

    def product(x, y):
        v = 0
        for _ in range(k):
            if y & 1:
                v ^= x
            y >>= 1
            x <<= 1
            if x >> k:
                x ^= modulus
        return v

    squares = tuple(product(1 << i, 1 << i) for i in range(k))
    return squares, tuple(product(delta, x) for x in squares)


def subnorm(s, w, mask=None):
    """w is already in its tower basis. Return Norm(w) or repay it."""
    k = len(w)//2
    a, b = w[:k], w[k:]
    if mask is None:
        out = s.alloc(k)
        j.xorprod(s, a, b, out)
    else:
        out = mask
        payprod(s, a, b, out)
    for x, cols in zip((a, b), small_cols(k), strict=True):
        linear(s, x, out, cols, mask is not None)
    if mask is not None:
        s.settle(out)
    return out


def cut(s, w, reciprocal):
    """Compute conjugate(w)*reciprocal in halves, measuring each consumed input.

    The first half measured is a+b. Restore this same orientation on repayment.
    """
    m = len(reciprocal)
    a, b = w[:m], w[m:]
    add(s, b, a)
    out, debts = [], []
    for z in (a, b):
        part = s.alloc(m)
        j.xorprod(s, z, reciprocal, part)
        debts.extend(s.hmr(z))
        out.extend(part)
    return out, debts


def replay_cut(s, w, debts):
    m = len(w)//2
    add(s, w[m:], w[:m])
    pay(s, debts, w)
    add(s, w[m:], w[:m])


def inverse_sign(s, w, reciprocal, signs):
    """Repay conjugate(w)*reciprocal on the still-live original coordinates."""
    m = len(reciprocal)
    a, b = w[:m], w[m:]
    add(s, b, a)
    payprod(s, a, reciprocal, signs[:m])
    add(s, b, a)
    payprod(s, b, reciprocal, signs[m:])
    s.settle(signs)


def narrow(s, c, items, keep3):
    # N is 12 bits. t=Norm(N), q=1/Norm(t), u=1/t, p=1/N.
    n = norm(s, c)
    tower(s, n)
    t = subnorm(s, n)
    tower(s, t)
    q = subnorm(s, t)
    j.g.emit_inv3_inplace(s, q)
    u, t_signs = cut(s, t, q)
    if not keep3:
        # q=Norm(u) so even this inverse can leave before the next stage.
        subnorm(s, u, s.hmr(q))
    tower(s, u, True)
    p, n_signs = cut(s, n, u)
    subnorm(s, p, s.hmr(u))
    tower(s, p, True)
    debt = act(s, c, items, p)
    tower(s, p)
    if not keep3:
        u = subnorm(s, p)
    p_signs = s.hmr(p)
    n = norm(s, c)
    pay_scale(s, n, debt)
    tower(s, n)
    replay_cut(s, n, n_signs)
    if not keep3:
        inverse_sign(s, n, u, p_signs)
        tower(s, u)
        u_signs = s.hmr(u)
    t = subnorm(s, n)
    tower(s, t)
    replay_cut(s, t, t_signs)
    if keep3:
        # t and q still live. Rebuild u in six wires and pay the p signs.
        u = s.alloc(6)
        add(s, t[3:], t[:3])
        j.xorprod(s, t[:3], q, u[:3])
        add(s, t[3:], t[:3])
        j.xorprod(s, t[3:], q, u[3:])
        tower(s, u, True)
        inverse_sign(s, n, u, p_signs)
        tower(s, u)
        inverse_sign(s, t, q, s.hmr(u))
        # q=1/Norm(t) is a quadratic function of the three norm bits.
        q_signs = s.hmr(q)
        e = subnorm(s, t)
        pay_inv3(s, e, q_signs)
    else:
        e = subnorm(s, t)
        q = s.alloc(3)
        add(s, e, q)
        j.g.emit_inv3_inplace(s, q)
        inverse_sign(s, t, q, u_signs)
        pay_inv3(s, e, s.hmr(q))
    subnorm(s, t, s.hmr(e))
    tower(s, t, True)
    subnorm(s, n, s.hmr(t))
    tower(s, n, True)
    norm(s, c, n)


def pay_inv3(s, e, signs):
    """ANF of inversion in the 3-bit field, including inv(0)=0."""
    v = [int(j.g.INV3[i]) if i else 0 for i in range(8)]
    for bit in (1, 2, 4):
        for i in range(8):
            if i & bit:
                v[i] ^= v[i ^ bit]
    assert v[0] == v[7] == 0
    for i, mask in enumerate(v):
        for h, mid in enumerate(signs):
            if (mask >> h) & 1:
                ids = [w for k, w in enumerate(e) if (i >> k) & 1]
                if len(ids) == 1:
                    s.pay_z(mid, *ids)
                else:
                    s.pay_cz(mid, *ids)
    s.settle(signs)


def pair24(s, c, b, f, op_b, op_f, spare=24):
    """Callable with 3 pairs of disjoint little-endian 12-wire words, C!=0.

    For max_place pass *MODES[name]. C is restored. The other occupied words
    and any unrelated pending HMR signs are left alone. All choices are public.
    """
    assert op_b in INVERSE and op_f in INVERSE and spare in (24, 27, 36)
    assert len(c) == len(b) == len(f) == 2
    assert all(len(z) == 12 for v in (c, b, f) for z in v)
    assert len({i for v in (c, b, f) for z in v for i in z}) == 72
    live = s.live
    t0 = s.t_count()
    items = [raw(s, c, b, op_b), raw(s, c, f, op_f)]
    t1 = s.t_count()
    if spare == 36:
        wide(s, c, items)
    else:
        narrow(s, c, items, spare == 27)
    assert s.live == live
    return {'extension_T': t1-t0, 'normalize_and_repay_T': s.t_count()-t1}


# The physical layout is a choice of public word labels at the first Q clock.
# All 65 spectator words are occupied, including tau, eta and the through-word T.
CIX, BIX, FIX = [0, 1], [17, 18], [35, 36]
PORTS = CIX + BIX + FIX
REST = [k for k in range(71) if k not in PORTS]


def sha(words):
    return hashlib.sha256(np.ascontiguousarray(words, dtype='<u2').tobytes()).hexdigest()


def reduce_q(z):
    """Horner evaluation at X^2=X+2048, independent of max_place's grid."""
    a = np.zeros(z.shape[1], dtype=np.int32)
    b = a.copy()
    for w in z[::-1]:
        a, b = w ^ M(D, b), a ^ b
    return np.vstack((a, b))


def clock17(mp, d, p):
    """Only the fixed entrance to homogeneous(..., ret=False), before stops."""
    x = root[d]
    a, b = x[::2], x[1::2]
    s = root[p]
    assert np.all(b[17])
    t = M(s[34], inv[b[17]])
    u, v = s[:34:2] ^ M(b[:17], t), s[1:34:2]
    tau = M(a[17], inv[b[17]])
    c = a[:17] ^ M(b[:17], tau)
    # Use the caller's public pack, top and grid changes. F mod Q is V mod Q
    # because W=Q^8 divides every term that was added to V.
    w = mp.const('pack', np.vstack((u, v)), False, False)
    w = mp.const('top', w, False, False)
    eta = M(w[-1], inv[b[17]])
    f = w[:-1] ^ mp.lin(mp.TOP, M(eta, b[:17]))
    digits = [mp.const('grid', z, False, False) for z in (c, b, f)]
    for grid, z in zip(digits, (c, b, v), strict=True):
        assert np.array_equal(grid[:2], reduce_q(z))
    z = np.vstack((*digits, eta, tau, t))
    assert z.shape == (71, d.shape[1])
    stop = ~np.any(c, axis=0)
    zero = ~np.any(z[:2], axis=0)
    assert np.array_equal(zero, stop)  # no exceptional pivot in this fixture
    return z[:, ~zero].T, int(zero.sum())


def directed():
    """Every nonzero axis scale and a+b=0. Also all 48 bit directions."""
    scale = np.arange(1, 4096, dtype=np.uint16)
    z = np.zeros_like(scale)
    cases = [np.column_stack(v) for v in (
        (scale, z, z, scale, scale, z),
        (z, scale, scale, z, z, scale),
        (scale, scale, scale, scale, z, z))]
    basis = np.eye(4, dtype=np.uint16)[np.arange(48)//12] << (np.arange(48)%12)[:, None]
    pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (D, 0), (0, D), (174, 2991)]
    probe = np.vstack((basis, [[*b, *f] for b in pairs for f in pairs]))
    for c in [(1, 0), (0, 1), (1, 1), (D, 1), (4095, 0), (0, 4095)]:
        cases.append(np.column_stack((np.tile(c, (len(probe), 1)), probe)))
    data = np.vstack(cases)
    assert np.all(np.any(data[:, :2], axis=1))
    out = np.random.default_rng(240017).integers(0, 4096, (len(data), 71), dtype=np.uint16)
    out[:, PORTS] = data
    return out


def describe(src):
    z = src[:, PORTS].T.astype(np.int32)
    a, b = z[:2]
    n = sq(a) ^ M(a, b) ^ M(D, sq(b))
    assert np.all(n)
    return dict(rows=len(src), six_words_sha256=sha(z.T), all_71_words_sha256=sha(src),
                norm_values=len(np.unique(n)), C0_zero=int((a == 0).sum()),
                C1_zero=int((b == 0).sum()), C0_eq_C1=int((a == b).sum()),
                B_zero=int((~np.any(z[2:4], axis=0)).sum()),
                F_zero=int((~np.any(z[4:6], axis=0)).sum()),
                zeros_by_word=[int((w == 0).sum()) for w in z])


def sources(mp):
    rows, p = j.dw.data()
    note = j.read(R9/'receipts'/'terminal35.json')['VERIFIED']
    expected = j.read(HERE.parent/'max_place'/'receipt.json')['VERIFIED']
    pins = dict(rows=note['fixture_sha256'], P=note['P_sha256'], max_place=j.digest(Path(mp.__file__)))
    for k in ('rows', 'P'):
        assert pins[k] == expected['input_sha256'][k]
    assert pins['max_place'] == expected['script_sha256']
    assert len(rows) == len(p) == 103078 and not rows.flags.writeable and not p.flags.writeable
    probes = directed()
    src = np.empty((len(rows)+len(probes), 71), dtype=np.uint16)
    begin = end = 0
    cohorts = {}
    for key, size in [('historical', 14), ('directed', 664), ('weighted', 102400)]:
        start = end
        h = hashlib.sha256()
        for pos in range(begin, begin+size, 1024):
            sl = slice(pos, min(pos+1024, begin+size))
            d, r = rows[sl, :36].T.astype(np.int32), p[sl].T.astype(np.int32)
            h.update(np.ascontiguousarray(np.vstack((d, r)).T, dtype='<u2').tobytes())
            z, excluded = clock17(mp, d, r)
            assert len(z)+excluded == d.shape[1]
            src[end:end+len(z)] = z
            end += len(z)
        begin += size
        assert h.hexdigest() == expected['cohorts'][key]['hashes']['input_D_P']
        cohorts[key] = dict(**describe(src[start:end]), first=start,
                            input_D_P_sha256=h.hexdigest(), excluded_CmodQ_zero=size-(end-start))
        print('VERIFIED m=17', key, end-start, 'excluded', size-(end-start), flush=True)
    assert begin == len(rows) and cohorts['weighted']['rows'] == 102400
    src[end:end+len(probes)] = probes
    cohorts['axis_and_basis'] = dict(**describe(probes), first=end, excluded_CmodQ_zero=0)
    assert cohorts['axis_and_basis']['norm_values'] == 4095
    return src[:end+len(probes)], cohorts, pins


def expected_rows(mp, port, op_b, op_f):
    """Independent 2x2 matrix oracle; cross-check both results with max_place."""
    a, b = port[:2]
    n = sq(a) ^ M(a, b) ^ M(D, sq(b))
    assert np.all(n)
    result = []
    for z, op in [(port[2:4], op_b), (port[4:], op_f)]:
        tr, div = op in ('T', 'IT'), op in ('D', 'IT')
        x, y = z
        p, q, r, t = a, M(D, b), b, a ^ b
        if div:
            p, q, r, t = (M(k, inv[n]) for k in (t, q, r, p))
        if tr:
            q, r = r, q
        w = np.vstack((M(p, x) ^ M(q, y), M(r, x) ^ M(t, y)))
        c = mp.reciprocal(port[:2]) if div else port[:2]
        assert np.array_equal(w, mp.ext(c, z, tr))
        result.append(w)
    return np.vstack(result)


def extract(s, indices):
    return [s.v[12*k+i] for k in indices for i in range(12)]


def exercise(mp, src, cohorts):
    """All four mode pairs start at the same m=17 port, each followed by its inverse."""
    n = len(src)
    w = [list(range(12*i, 12*i+12)) for i in range(71)]
    regs = [[w[i] for i in ix] for ix in (CIX, BIX, FIX)]
    initial = j.pack(src.T)
    z = src[:, PORTS].T.astype(np.int32)
    assert len(initial) == 852
    summaries, outputs = {}, {}
    samples = cohorts['weighted']
    sl = slice(samples['first'], samples['first']+samples['rows'])
    for name, modes in MODES.items():
        dest = expected_rows(mp, z, *modes)
        dest_bits = j.pack(dest)
        assert np.array_equal(expected_rows(mp, np.vstack((z[:2], dest)),
                                            *(INVERSE[k] for k in modes)), z[2:])
        outputs[name] = dict(B_F_sha256=sha(dest.T), weighted_B_F_sha256=sha(dest.T[sl]))
        for ix, label in ((slice(0, 2), 'B'), (slice(2, 4), 'F')):
            outputs[name][label+'_zero_coordinates'] = [int((row == 0).sum()) for row in dest[ix]]
        for spare in (24, 27, 36):
            s = j.g.ExactGateSim(initial.copy(), n, spare, 852)
            before = s.v.copy()
            old_c = extract(s, CIX)
            old_rest = extract(s, REST)
            ledger = pair24(s, *regs, *modes, spare=spare)
            s.check_clean()
            assert s.live == 852 and s.peak == 852+spare and s.phase == 0
            assert not s.hmr_targets and not s.hmr_paid
            assert extract(s, CIX) == old_c and extract(s, REST) == old_rest
            assert extract(s, BIX+FIX) == dest_bits
            mid, ops, cost = s.next_mid, s.ops.copy(), s.t_count()
            assert s.hmr_checked_lanes == mid*n and sum(ledger.values()) == cost
            phase = j.ag.phase_probe(s, 852)
            after = s.ops.copy()
            reverse = tuple(INVERSE[op] for op in modes)
            inv_ledger = pair24(s, *regs, *reverse, spare=spare)
            assert s.v == before and s.phase == phase and s.live == 852
            s.check_clean()
            assert not s.hmr_targets and not s.hmr_paid
            assert s.hmr_checked_lanes == s.next_mid*n and sum(inv_ledger.values()) == s.t_count()-cost
            assert s.peak == 852+spare and s.v[:852] == initial
            rec = dict(operations=list(modes), T=cost, ledger=ledger, gates=dict(ops),
                       peak_Q=s.peak, spare_Q=s.peak-852, HMR=mid,
                       sign_lane_pairs=mid*n, inverse_operations=list(reverse),
                       inverse_T=s.t_count()-cost, inverse_gates=dict(s.ops-after),
                       inverse_HMR=s.next_mid-mid, inverse_sign_lane_pairs=(s.next_mid-mid)*n)
            assert rec['T'] == rec['gates']['CCX'] and rec['inverse_T'] == rec['inverse_gates']['CCX']
            assert rec['HMR'] == rec['gates']['HMR'] and rec['inverse_HMR'] == rec['inverse_gates']['HMR']
            summaries.setdefault(str(spare), {})[name] = rec
            print('VERIFIED', spare, name, n, cost, rec['inverse_T'], s.peak, s.hmr_checked_lanes, flush=True)
    reports = {}
    for spare, data in summaries.items():
        idx = {tuple(v['operations']): v for v in data.values()}
        for entry in data.values():
            other = idx[tuple(entry['inverse_operations'])]
            assert entry['inverse_gates'] == other['gates'] and entry['inverse_T'] == other['T']
        signs = sum(v['sign_lane_pairs']+v['inverse_sign_lane_pairs'] for v in data.values())
        reports[spare] = dict(modes=data, peak_Q=852+int(spare),
                              one_call_per_mode_T=sum(v['T'] for v in data.values()),
                              tested_sign_lane_pairs=signs,
                              weighted_sign_lane_pairs=signs//n*samples['rows'])
    return reports, outputs


def write_json(name, data):
    (HERE/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                           encoding='utf-8')


def main():
    mp = read_place()
    assert int(mp.trace(np.array(D, dtype=np.int32))) == 1
    src, cohorts, pins = sources(mp)
    reports, outputs = exercise(mp, src, cohorts)
    totals = {k: v['one_call_per_mode_T'] for k, v in reports.items()}
    assert totals == {'24': 2352, '27': 2328, '36': 2172}
    signs = sum(v['tested_sign_lane_pairs'] for v in reports.values())
    verified = dict(
        spdx='Apache-2.0', scope='Local pair of quadratic-place digits only. No global trajectory.',
        code_sha256=j.digest(HERE/'check.py'), input_sha256=pins,
        place_ascending=[D, 1, 1], absolute_trace=1, field='GF(4096)',
        public_clock='max_place m=17 forward descent before tails and role changes',
        promise='C mod Q != 0. Exclude every zero divisor, including stops, before the kernel.',
        layout='C[0:17], B[0:18], F[0:33], eta, tau, T. Grid order 1,X,Q,XQ,...',
        digit_words=PORTS, data_Q=852, spectator_Q=len(REST)*12,
        sample_policy='Every mode is applied to the same actual digit pairs, then its inverse after an external phase probe.',
        sha_format='Row-major little-endian uint16. Digits C0,C1,B0,B1,F0,F1. Outputs B0,B1,F0,F1.',
        rows=len(src), cohorts=cohorts, outputs=outputs,
        operations={'D': 'M(C)^-1', 'M': 'M(C)', 'T': 'M(C)^T', 'IT': 'M(C)^-T'},
        cost_unit='T is the simulator Toffoli count. Gate ledgers exclude the independent external phase probe.',
        by_spare_Q=reports, tested_sign_lane_pairs=signs,
        failed_values=0, failed_phases=0, failed_reversal=0, failed_cleanup=0, pending_signs=0)
    missing = ['coherent stop and pivot selection', 'integration with tails, centre, outer frames and tape preparation']
    projected = dict(build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
                     missing=missing)
    handoff = dict(spdx='Apache-2.0', owner='max_pair24', status='VERIFIED_LOCAL_GATES',
                   build=False, net_saving=None, program='check.py', receipt='receipt.json',
                   report='REPORT.md', entry='pair24(s,c,b,f,*MODES[name],spare=24|27|36)',
                   required='C mod Q != 0, c b f each two disjoint little-endian 12-wire words',
                   clock=17, weighted=cohorts['weighted']['rows'], historical=cohorts['historical']['rows'],
                   directed=cohorts['directed']['rows'], synthetic=cohorts['axis_and_basis']['rows'],
                   mode_order=list(MODES), operations={k:list(v) for k,v in MODES.items()},
                   T_by_spare_Q={k:[a['T'] for a in v['modes'].values()] for k,v in reports.items()},
                   sum_four_modes_T_by_spare_Q=totals, peak_Q={k:v['peak_Q'] for k,v in reports.items()},
                   sign_lane_pairs=signs, failed=0, missing=missing)
    write_json('receipt.json', dict(VERIFIED=verified, PROJECTED=projected))
    write_json('handoff.json', handoff)
    print('VERIFIED per four modes', totals, 'sign-lanes', signs, flush=True)


if __name__ == '__main__':
    main()

