# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
TOP = Path("../..")
def read(name):
    return (TOP / name).read_text(encoding="utf-8-sig")
import json
from hashlib import sha256
from collections import Counter
import numpy as np

# Apache-2.0. Only the pinned field, tensor, and #76 synthesis definitions.
# No entrypoint, archive, generated circuit, or previous main is loaded.
BRIDGE = TOP / "free_width_arch_30/neon_bridge/check.py"
BRIDGE_SHA = "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
assert sha256(BRIDGE.read_bytes()).hexdigest() == BRIDGE_SHA
lines = read("free_width_arch_30/neon_bridge/check.py").splitlines()
ref = dict(__name__="bridge76", __file__=str(BRIDGE.resolve()))
exec(compile("\n".join(lines[:341] + lines[392:821]), str(BRIDGE), "exec"), ref)
mul, sq, rt, inv, run76, tables, tensor = [
    ref[s] for s in ("mul", "SQ", "SQRT", "INV", "run_76_batch", "build_76_tables", "tensor")]
TENSOR = tensor(12)
assert len(TENSOR) == 42
N = 17
SLOTS = 35
FIELD = 4096
TAPE = TOP / "free_width_arch_06/tmp/tape.npy"
data = np.load(TAPE, mmap_mode="r", allow_pickle=False)
assert data.shape == (103078, 141) and data.dtype == np.uint16


def eq(u, v):
    assert np.array_equal(u, v), (u.shape, v.shape, np.argwhere(u != v)[:3])


def nz(f):
    return int(np.count_nonzero(np.any(f != 0, axis=0)))


def z(*shape):
    return np.zeros(shape, np.int32)


def degree(f):
    return np.max(np.where(f, np.arange(len(f))[:, None], -1), axis=0)


def product(f, g):
    a = z(len(f) + len(g) - 1, f.shape[1])
    for i, t in enumerate(f):
        a[i:i + len(g)] ^= mul(t, g)
    return a


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<u2").tobytes()).hexdigest()


def distribution(c):
    return {str(k): int(c[k]) for k in sorted(c)}


def samples(lo, hi, size=4096):
    for i in range(lo, hi, size):
        yield np.ascontiguousarray(data[i:min(hi, i + size), :70].T, dtype=np.int32)


def labels(state):
    # Physical words: A17, A0..16, B0..17, U17, U0,V0,..,U16,V16.
    assert state.shape[0] == 71 and state.flags.c_contiguous
    return state[1:18], state[18:36], state[37:].reshape(17, 2, -1)


def pack_input(D, P):
    state = z(71, D.shape[1])
    state[0] = rt[D[34]]
    state[1:18] = rt[D[:34:2]]
    state[18:36] = rt[D[1::2]]
    state[36] = rt[P[34]]
    state[37:] = rt[P[:34]]
    return state


def swap_rows(u, v, ix):
    # All in-place tensor updates below are simultaneous classical lane
    # simulations of word operations, including swaps of disjoint slots.
    u[..., ix], v[..., ix] = v[..., ix], u[..., ix]


def outer(state, payload, undo):
    e, h, Y = labels(state)
    assert h[N].all()
    for head, low in [(state[0], e)] + ([(state[36], Y[:, 0])] if payload else []):
        if not undo:
            head[:] = mul(head, inv[h[N]])
        low ^= mul(h[:N], head)
        if undo:
            head[:] = mul(head, h[N])


def blocks(e, h, order, reduced):
    # Only for vectorizing the mathematical rule. Controls depend entirely
    # on the CURRENT head and on the CURRENT visible remainder/marker row.
    for m in order:
        ix = np.flatnonzero(h[m])
        if not len(ix):
            continue
        v = degree((h if reduced else e)[:m, ix])
        assert (v >= 0).all(), "nonconstant gcd outside this branch"
        for k in np.unique(v):
            yield m, int(k), ix[v == k]


def euclid(state, payload, undo, stats=None):
    e, h, Y = labels(state)
    maximum = z(state.shape[1])
    order = range(1, N + 1) if undo else range(N, 0, -1)
    for m, v, ix in blocks(e, h, order, undo):
        d = m - v
        if stats is not None:
            stats[d] += len(ix)
            maximum[ix] = np.maximum(maximum[ix], d)
        if undo:
            swap_rows(e[:m], h[:m], ix)
        # h is the dividend, e the divisor and Y holds the payload pair.
        pivot = e[v, ix]
        assert pivot.all()
        for j in (range(d + 1) if undo else range(d, -1, -1)):
            top = j + v
            if not undo:
                h[top, ix] = mul(h[top, ix], inv[pivot])
            h[j:top, ix] ^= mul(h[top, ix], e[:v, ix])
            if undo:
                h[top, ix] = mul(h[top, ix], pivot)
            if payload and j < d:
                if not undo:
                    Y[top][:, ix] = mul(Y[top][:, ix], inv[pivot])
                Y[j:top, :, ix] ^= mul(Y[top][:, ix], e[:v, ix][:, None])
                if undo:
                    Y[top][:, ix] = mul(Y[top][:, ix], pivot)
        if not undo:
            swap_rows(e[:m], h[:m], ix)
            assert not h[v + 1:m, ix].any() and h[v, ix].all()
    if not undo:
        assert h[0].all()
    return maximum


def previous(m, h, ix, count):
    # Find the first or second earlier nonzero prefix. Missing prefixes
    # have value one. No list of degrees or leading coefficients is saved.
    if m == N:
        return 1
    tags = h[m + 1:, ix] != 0
    pos = np.argmax(tags, axis=0)
    if count == 1:
        return h[m + 1 + pos, ix]
    tags[pos, np.arange(len(ix))] = False
    return np.where(tags.any(axis=0), h[m + 1 + np.argmax(tags, axis=0), ix], 1)


def normalize(state, payload, undo):
    e, h, Y = labels(state)
    increasing, decreasing = range(1, N + 1), range(N, 0, -1)

    def digits():
        for m, v, ix in blocks(e, h, increasing if undo else decreasing, True):
            c = previous(m, h, ix, 1)
            if undo:
                h[m, ix] = mul(h[m, ix], inv[c])
            a = h[m, ix]
            e[v:m, ix] = mul(e[v:m, ix][::-1], a if undo else inv[a])
            if payload:
                Y[v:m, :, ix] = mul(Y[v:m, :, ix][::-1], inv[c] if undo else c)
            if not undo:
                h[m, ix] = mul(a, c)

    def slopes():
        # h[m] = c_(i+1) <-> b_i = c_(i-1)/c_(i+1).
        for m in (decreasing if undo else increasing):
            ix = np.flatnonzero(h[m])
            if len(ix):
                h[m, ix] = mul(previous(m, h, ix, 2), inv[h[m, ix]])

    def rotate():
        for m in (decreasing if undo else increasing):
            ix = np.flatnonzero(h[m])
            swap_rows(h[0], h[m], ix)

    def reorder():
        h[1:] = h[1:][::-1]
        e[:] = e[::-1]
        if payload:
            Y[:] = Y[::-1]

    if undo:
        reorder()
        rotate()
        slopes()
        digits()
    else:
        digits()
        slopes()
        rotate()
        reorder()


def fraction(D, P, trace, gcd_hist):
    state = pack_input(D, P)
    outer(state, True, False)
    largest = euclid(state, True, False, trace)
    assert largest.all()
    # Each lane reached size zero with a nonzero constant last remainder.
    gcd_hist[0] += D.shape[1]
    normalize(state, True, False)
    return state, largest


def check_ports(D, P, tp, k):
    state = tp.copy(order="C")
    state[36:] = k
    normalize(state, False, True)
    euclid(state, False, True)
    outer(state, False, True)
    raw = pack_input(D, P)
    eq(state[:36], raw[:36])
    eq(state[36:], k)
    # This is the actual scan cut, with D restored and k untouched. The
    # gate routine checks both substitutions k <-> digits independently.
    outer(state, False, False)
    euclid(state, False, False)
    normalize(state, False, False)
    eq(state[:36], tp[:36])
    eq(state[36:], k)
    state[36:] = tp[36:]
    normalize(state, True, True)
    euclid(state, True, True)
    outer(state, True, True)
    eq(state, raw)


def polyadd(dst, src, c, shift):
    dst[shift:shift + len(src)] ^= mul(src, c)


def recover_and_expand(tape):
    """Use only the compressed port; replay the Euclidean inverse and form K.
    The recurrence computes an independent dense-polynomial specification.
    It is not the in-place Horner implementation and its temporaries are classical.
    """
    count = tape.shape[1]
    gamma, e, h, dig = tape[0], tape[1:18], tape[18:36], tape[36:]
    p0, p1 = z(36, count), z(36, count)
    p0[0], p1[0], p1[1] = 1, gamma, 1
    answer = z(35, count)
    answer[0] = dig[0]
    scale = np.ones(count, np.int32)
    alpha = scale.copy()
    raw = z(2, 17, count)
    qlead = z(17, count)
    last = z(count)
    groups = []
    # For evaluation only, derive the block intervals from h itself.
    for j in range(1, N + 1):
        ids = np.flatnonzero(h[j])
        if not len(ids):
            continue
        later = np.vstack((h[j + 1:, ids], np.ones((1, len(ids)), np.int32)))
        gap = 1 + np.argmax(later != 0, axis=0)
        for size in np.unique(gap):
            d = int(size)
            ix = ids[gap == d]
            b = h[last[ix], ix]
            alpha[ix] = inv[mul(alpha[ix], b)]
            qlead[j - 1, ix] = alpha[ix]
            # Monic polynomial P_i of degree 2j-1.
            u = p1[:2 * j, ix]
            assert np.all(u[-1] == 1)
            w = mul(p0[:2 * (j + d), ix], b)
            w[2 * d:] ^= u
            a = answer[:2 * (j + d) - 1, ix].copy()
            for l in range(d):
                polyadd(w, u, e[j - 1 + l, ix], 2 * l)
                for side in range(2):
                    t = dig[2 * (j + l) - 1 + side, ix]
                    raw[side, j - 1 + l, ix] = mul(t, inv[scale[ix]])
                    polyadd(a, u, t, 2 * l + side)
            answer[:len(a), ix] = a
            p0[:len(u), ix], p1[:len(w), ix] = u, w
            last[ix] = j
            scale[ix] = mul(scale[ix], alpha[ix])
            groups.append((j, d, ix))
    f, g = z(18, count), z(18, count)
    f[0] = h[last, np.arange(count)]
    y = z(2, N, count)
    for j, d, ix in reversed(groups):
        k = N - (j + d - 1)
        u = f[:k + 1, ix]
        w = g[:k + d + 1, ix].copy()
        a = y[:, :k + d, ix].copy()
        al = qlead[j - 1, ix]
        polyadd(w, u, al, d)
        for l in range(d):
            polyadd(w, u, mul(al, e[j - 1 + l, ix]), l)
            a[:, l:l + k + 1] ^= mul(raw[:, j - 1 + l, ix][:, None], u)
        f[:len(w), ix], g[:k + 1, ix] = w, u
        y[:, :k + d, ix] = a
    D, P = z(36, count), z(35, count)
    B = f
    A = g ^ mul(gamma, B)
    D[1::2], D[::2] = sq[B], sq[A]
    U = mul(B, dig[0])
    U[:N] ^= y[0]
    P[::2], P[1::2] = sq[U], sq[y[1]]
    eq(rt[D], mul(p1, B[N]))
    return D, P, answer


def check_relation(D, P, K):
    # Literal remainder of D' K + N modulo D, independent of the continuants.
    dr = z(35, D.shape[1])
    dr[::2] = D[1::2]
    r = product(dr, K)
    r[:35] ^= P
    for j in range(len(r) - 1, 34, -1):
        r[j - 35:j + 1] ^= mul(D, mul(r[j], inv[D[35]]))
    return nz(r)


# Bit-plane circuit for the monic digit port. 71 data words + 13 untouched
# spectator qubits. All 24 scratch wires exist only between entry and exit.
def pack(a):
    return [int.from_bytes(np.packbits((a >> k) & 1, bitorder="little"), "little")
            for k in range(12)]


def fold(w, inds):
    v = 0
    for i in inds:
        v ^= w[i]
    return v


class Planes:
    def __init__(self, tp):
        self.ones = (1 << tp.shape[1]) - 1
        self.words = [pack(w) for w in tp]
        self.X, self.Y = [0] * 12, [0] * 12
        self.ops = Counter()
        assert len(self.words) == 71

    def madd(self, a, b, c):
        # CNOT changes of basis on distinct words permit a single CCX for
        # each pair of input forms, with one nonempty output vector.
        assert a is not b and b is not c and a is not c
        for ix, out in TENSOR:
            u = fold(a, ix) & fold(b, ix)
            for k in out:
                c[k] ^= u
        self.ops["products"] += 1

    def cswap(self, d, x, y):
        assert x is not y
        for i in range(12):
            u = d & (x[i] ^ y[i])
            x[i] ^= u
            y[i] ^= u
        self.ops["swap_T"] += 12

    def marker(self, h):
        # Translate w[i] by the product of the first i+2 negative controls.
        # The conjugated first AND is a translation on all eleven dirty
        # bits, hence an involution. Only the last bit is read between
        # the two invocations. The other ten are also restored by the pair.
        w = self.words[17]  # unused e17
        assert h is not w
        negative = [q ^ self.ones for q in h]
        for i in range(10, 0, -1):
            w[i] ^= w[i - 1] & negative[i + 1]
        w[0] ^= negative[0] & negative[1]
        for i in range(1, 11):
            w[i] ^= w[i - 1] & negative[i + 1]
        w[10] ^= self.ones
        self.ops["marker_T"] += 21

    def roll(self, h, v, undo, top):
        x, y = self.X, self.Y
        if top:
            # At the top of each prefix Y is clean in both orientations.
            assert not any(y)
            neg = [a ^ self.ones for a in h]
            y[0] ^= neg[0] & neg[1]
            for i in range(1, 11):
                y[i] ^= y[i - 1] & neg[i + 1]
            self.cswap(y[10] ^ self.ones, x, v)
            for i in range(10, 0, -1):
                y[i] ^= y[i - 1] & neg[i + 1]
            y[0] ^= neg[0] & neg[1]
            self.ops["marker_T"] += 22
            return
        # d is dirty. Controlled S(d), S(d+f), T(d+f), T(d) realizes
        # two different swaps, each controlled by f, and returns d.
        w = self.words[17]
        a, b = (y, x) if undo else (x, y)
        self.cswap(w[10], a, v)
        self.marker(h)
        self.cswap(w[10], a, v)
        self.cswap(w[10], b, v)
        self.marker(h)
        self.cswap(w[10], b, v)

    def convert(self, to_scan):
        # y consists of qubit references. The linear shifts of one slot are
        # public permutations, implemented by relabeling these references.
        gamma, e, h = self.words[0], self.words[:18], self.words[18:36]
        y = self.words[36:]
        if not to_scan:
            y.reverse()
        x, w = self.X, self.Y
        for m in (range(34, 0, -1) if to_scan else range(1, 35)):
            k = (m + 1) // 2
            def walk(forward):
                for j in (range(k, 1, -1) if forward else range(2, k + 1)):
                    v = y[2 * j - 1]
                    if not forward:
                        self.roll(h[j], v, True, j == k)
                    if forward == to_scan:
                        if j < k:
                            self.madd(e[j], x, v)
                        if j + 1 < k:
                            self.madd(h[j], w, v)
                    if forward:
                        self.roll(h[j], v, False, j == k)
            def first():
                if k >= 2:
                    self.madd(e[1], x, y[1])
                if k >= 3:
                    self.madd(h[1], w, y[1])
            def edge():
                self.madd(gamma, y[1], y[0])
                if k >= 2:
                    self.madd(h[0], x, y[0])
            if not to_scan:
                y[:m + 1] = y[m:m + 1] + y[:m]
            walk(True)
            if to_scan:
                first()
                edge()
            else:
                edge()
                first()
            walk(False)
            assert not any(x) and not any(w)
            if to_scan:
                y[:m + 1] = y[1:m + 1] + y[:1]
        # Horner consumes the monomial list from high to low.
        if to_scan:
            y.reverse()
        self.words[36:] = y
        t = self.ops["marker_T"] + self.ops["swap_T"] + self.ops["products"] * len(TENSOR)
        counts = dict(self.ops, T=t)
        self.ops.clear()
        return counts


def verify_gates(tp, roots):
    tester = Planes(tp)
    forward = tester.convert(True)
    assert tester.words[36:] == [pack(w) for w in roots]
    assert tester.words[:36] == [pack(w) for w in tp[:36]]
    reverse = tester.convert(False)
    assert tester.words == [pack(w) for w in tp]
    return dict(forward=forward, reverse=reverse, T_both=forward["T"] + reverse["T"])


def public_gain():
    point = np.arange(1, FIELD, dtype=np.int32)
    U = tables()["U_eval"][point]
    # The converter places are cyclically permuted among schedules. Their
    # product is unchanged. See source76/chart63.py and R24 neon_compat.
    places = [3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502]
    assert set(places) == set(ref["R30_S3_ORDER"])
    M = np.ones_like(point)
    for d in places:
        M = mul(M, sq[sq[point] ^ point ^ d])
    unit = mul(point, U)
    new, old = inv[unit], inv[mul(unit, M)]
    assert new.all() and old.all() and M.all()
    eq(mul(old, M), new)
    for bit in range(12):
        eq(mul(old, mul(M, 1 << bit)), mul(new, 1 << bit))
    return dict(places=places, input="K=N/D' mod D", old_divisor="x*U76(x)*M(x)",
                new_divisor="x*U76(x)", M="product_i (x^2+x+delta_i)^2",
                points=len(point), basis_vectors=len(point) * 12,
                changed_points=int(np.count_nonzero(new != old)), gain_sha256=digest(new))


def cohort(lo, hi):
    gaps, failures, degree_hist, maximum, diag = (Counter() for _ in range(5))
    full = np.empty((71, hi - lo), np.uint16)
    expected = np.empty((35, hi - lo), np.uint16)
    nxt = 0
    family = sha256()
    for S in samples(lo, hi):
        family.update(S.T.astype("<u2").tobytes())
        reasons, D, P, _, events = run76(S, first_test=17)
        diag.update(events)
        failures.update(r for r in reasons if r)
        good = np.array(reasons) == ""
        D, P, S = D[:, good], P[:, good], S[:, good]
        assert ref["verify_congruence_batch"](S, D, P, tables()["U"]) == 0
        tp, mx = fraction(D, P, gaps, degree_hist)
        maximum.update(mx.tolist())
        d, p, k = recover_and_expand(tp)
        eq(D, d)
        eq(P, p)
        check_ports(D, P, tp, k)
        assert not check_relation(D, P, sq[k])
        stop = nxt + len(mx)
        full[:, nxt:stop] = tp
        expected[:, nxt:stop] = k
        nxt = stop
    assert nxt + sum(failures.values()) == hi - lo
    tp, ks = full[:, :nxt], expected[:, :nxt]
    gates = verify_gates(tp, ks)
    return dict(rows=hi - lo, start=lo, moments_le16_sha256=family.hexdigest(),
                upstream_failures=distribution(failures), accepted=nxt, replay_diagnostics=dict(diag),
                gcd_degree=distribution(degree_hist), all_gaps=distribution(gaps),
                max_gap_per_row=distribution(maximum), rows_with_gap_above_1=nxt - maximum[1],
                rows_with_gap_above_2=nxt - maximum[1] - maximum[2], compressed_le16_sha256=digest(tp.T),
                output_K_le16_sha256=digest(sq[ks].T), synthesis_identity_errors=0,
                denominator_and_numerator_restore_errors=0, derivative_remainder_errors=0,
                in_place_scan_cut_and_repacking_errors=0,
                output_and_inverse_gate_errors=0, output_gates=gates)


def patterns():
    """Every composition of 17. This fixture is algebraic, not a received word."""
    size = 1 << (N - 1)
    rng = np.random.default_rng(763517)
    tp = rng.integers(0, FIELD, (71, size), dtype=np.uint16)
    h = tp[18:36]
    h[:] = rng.integers(1, FIELD, h.shape, dtype=np.uint16)
    masks = np.arange(size, dtype=np.int32)
    for i in range(2, 18):
        h[i, (masks & (1 << (i - 2))) == 0] = 0
    # Include zero constant/lower coefficients without changing any degree.
    tp[1:18, ::4] = 0
    tp[0, ::5] = 0
    tp[17, 1::16] = FIELD - 1
    expected = np.empty((35, size), np.uint16)
    gaps, degrees, maxima = Counter(), Counter(), Counter()
    for i in range(0, size, 4096):
        sl = slice(i, i + 4096)
        D, P, k = recover_and_expand(tp[:, sl])
        tape, mx = fraction(D, P, gaps, degrees)
        eq(tape, tp[:, sl])
        check_ports(D, P, tape, k)
        maxima.update(mx.tolist())
        assert not check_relation(D, P, sq[k])
        expected[:, sl] = k
    assert set(maxima) == set(range(1, 18))
    gates = verify_gates(tp, expected)
    return dict(rows=size, kind="one algebraic tape for each composition of 17",
                max_gap_per_row=distribution(maxima), all_gaps=distribution(gaps),
                in_place_scan_cut_and_repacking_errors=0,
                gcd_degree=distribution(degrees), compressed_le16_sha256=digest(tp.T),
                output_K_le16_sha256=digest(sq[expected].T), repacking_errors=0,
                derivative_remainder_errors=0, output_and_inverse_gate_errors=0, output_gates=gates)


def floor_model():
    # For prefix m, gamma, e_1,...,e_d and b_1,...,b_d
    # are recoverable from closed walks invariant under diagonal similarity.
    rows = []
    for m in range(1, 35):
        d = (m - 1) // 2
        # The number of distinct restrictions exceeds |F|^(2d).
        assert FIELD ** (d + 1) * (FIELD - 1) ** d > FIELD ** (2 * d)
        rows.append(2 * d + 1)
    horner = sum(rows)
    low = 4 * sum(range(N))  # F descent+reconstruction and two payloads
    prep = 3 * N             # A,C both ways and U only on descent
    assert (horner, low, prep) == (578, 544, 51)
    per = horner + low + prep
    return dict(model="fixed basis, one Horner column at a time, direct low-tail updates per Euclidean pivot, 42 T scalar products",
                products_per_Horner_column=rows, horner_per_direction=horner,
                tails_per_direction=low, outer_per_direction=prep, total_products_per_direction=per,
                T_both_floor=2 * 42 * per, T_both_without_outer=2 * 42 * (per - prep),
                T_both_if_69_products_per_direction_removed=2 * 42 * (per - 69),
                omitted=["all inversions", "all head scalings", "pivot detection", "routing",
                         "tape normalization", "ancilla and sign payments"],
                excludes=["cross-pivot fusion", "changing bases between Horner columns",
                          "arbitrary bit-level circuits", "restricted physical subsets of the generic field domain"])


def main():
    stats = {}
    for label, lo, hi in (("historical", 102400, 102414), ("directed", 102414, 103078), ("weighted", 0, 102400)):
        stats[label] = cohort(lo, hi)
        print(label, stats[label]["accepted"], stats[label]["max_gap_per_row"], stats[label]["output_K_le16_sha256"], flush=True)
    syn = patterns()
    print("synthetic", syn["rows"], flush=True)
    gate = syn["output_gates"]
    assert all(v["output_gates"] == gate for v in stats.values())
    gate = dict(gate, scope="compressed tape <-> Chien monomial coefficients, including all degree patterns",
                qubits=dict(data=852, spectators=13, clean_work=24, simultaneous_peak=889),
                HMR=0, open_signs=0, primitive="CCX, X, CX, relabeling only")
    stats_ok = sum(v["accepted"] for v in stats.values())
    verified = dict(benchmark="Google VQCC DQI RS [4095,4025,71]", source="#76",
                    bridge_sha256=BRIDGE_SHA, orientation="original, first 70 columns, first_test=17",
                    cohorts=stats, accepted_real_rows=stats_ok, upstream_rejected=len(data)-stats_ok,
                    synthetic=syn, gain=public_gain(), gate_primitive=gate, total_gate_rows=stats_ok+syn["rows"],
                    in_place_word_slots=71, gate_scope_excludes="Euclidean pivots and normalization on the 71-word buffer",
                    scope="Complete S3 checked on words on the unit-gcd domain. Gates cover the compressed output port only.")
    projected = dict(build=False, net_saving=None, full_S3_T=None, full_S3_Q=None, regular_barrier=floor_model(),
                     screening_T=86900, target_T=82307.69, decision="reject fixed-basis Horner for #76",
                     open=["full Euclidean descent and restoration at gate level", "singular gcd",
                           "upstream failures", "optimizer outside the stated cost model"])
    handoff = dict(build=False, net_saving=None, method="monic continuant tape and reversible Horner",
                   accepted_real=stats_ok, upstream_rejected=len(data)-stats_ok, synthetic=syn["rows"],
                   verified_output_gate_T_both=gate["T_both"], verified_output_peak=889,
                   projected_generic_T_both_floor=projected["regular_barrier"]["T_both_floor"],
                   usable="arbitrary jumps with scalar terminal gcd; K without M, use inverse(x*U76(x))",
                   decision=projected["decision"], full_S3_T=None, full_S3_Q=None)
    def write(name, obj):
        Path(name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write("receipt.json", dict(VERIFIED=verified, PROJECTED=projected))
    write("handoff.json", handoff)
    print(json.dumps(handoff, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
