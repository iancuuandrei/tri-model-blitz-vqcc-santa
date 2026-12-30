# SPDX-License-Identifier: Apache-2.0
"""Return a quadratic prefix from the paid evaluations of its polynomial product.

For the #76 Apache-2.0 builder. The hook changes no files. The unmodified
sweep owns its full nonlinear cost, including all polarized corrections.
"""
from functools import lru_cache, wraps
from collections import Counter


def plan(f, d, m):
    """Tail nodes followed by two extra nodes. Each output column is a
    coefficient of reduction mod X^2+X+d after Vandermonde interpolation.
    The input is an m+1 word polynomial stored in the #76 chart.
    """
    from source_maps import inverse, transpose, mv
    F = f['M']
    ev = f['ev'](m+2)
    assert all(row[0] == 1 for row in ev)
    assert len(set(row[1] for row in ev)) == m+2
    assert tuple(tuple(row[:m]) for row in ev[:m]) == tuple(map(tuple, f['ev'](m)))
    inp = transpose(inverse(f['chart'](m+1, d)))
    extra = [(row[1], tuple(mv(inp, row[:-1]))) for row in ev[m:]]
    red = f['chart'](m+2, d)[:2]
    invt = transpose(inverse(ev))
    weights = tuple(zip(*(mv(invt, r) for r in red)))
    dens = tuple(F.mul(row[1], row[1]) ^ row[1] ^ d for row in ev[:m])
    assert len(weights) == m+2 and all(dens)
    return weights, dens, extra


def product_at(f, b, unit, other, point, coeff, out, weight):
    """Accumulate weight * unit(point) * other(point) into a dirty pair.

    One GF(4096) XOR product. The output shears use no work register.
    """
    M, ax, scale = f['M'], f['axpy'], f['scaleview']
    j = next(i for i, c in enumerate(coeff) if c)
    a = next(i for i, c in enumerate(weight) if c)
    o, x = out[a], other[j]
    fan = M.div(weight[1-a], weight[a])
    def form():
        for k, c in enumerate(coeff):
            if k != j and c:
                ax(b, other[k], x, M.div(c, coeff[j]))
    fac = M.mul(coeff[j], weight[a])
    form()
    scale(b, x, fac)
    ax(b, unit[1], unit[0], point)
    ax(b, o, out[1-a], fan)
    f['xor_product'](b, unit[0], x, o)
    ax(b, o, out[1-a], fan)
    ax(b, unit[1], unit[0], point)
    scale(b, x, M.inv(fac))
    form()


class Sweeps:
    def __init__(self, f):
        self.f = f
        self.plan = lru_cache(None)(lambda d, m: plan(f, d, m))
        self.pending = {}
        self.counts = Counter()

    def defer(self, b, tails, units, other, d, sweep, label):
        # The first unit is the only one whose product is released by this
        # sweep. For the polarized group this must be the Q prefix.
        f = self.f
        m = len(tails[0])
        assert all(len(t) == m for t in tails) and len(other) == m+1
        assert len(tails) == len(units) and len(tails) in (1, 3)
        key = (id(b), tuple(f['flat'](other[:2])), tuple(f['flat'](units[0])))
        assert key not in self.pending
        self.pending[key] = (tails, units, other, d, sweep, label)

    def consume(self, b, source, value, delta, *, tensor=None, guarded=False):
        f = self.f
        job = self.pending.pop((id(b), tuple(source), tuple(value)), None)
        if job is None:
            return self.original(b, source, value, delta, tensor=tensor, guarded=guarded)
        assert delta == 2048 and tensor is None and not guarded
        tails, units, other, d, sweep, label = job
        assert b.num_allocated_qubits == 865
        wires = [q for row in [other, *units, *tails] for word in row for q in word]
        assert len(wires) == len(set(wires))
        # Prefix call sites are in the common K basis. Replay the deferred
        # sweep in its original chart, with exactly the original controls.
        f['native_place'](b, [other[:2], *units], d)
        tail = tails[0]
        weights, dens, extra = self.plan(d, len(tail))
        t = b.alloc_qubits(24)
        dest = [t[:12], t[12:]]
        for x, den, w in zip(tail, dens, weights[:-2], strict=True):
            for dst, c in zip(dest, w):
                f['axpy'](b, x, dst, f['M'].mul(c, den))
        sweep()
        for x, w in zip(tail, weights[:-2], strict=True):
            for dst, c in zip(dest, w):
                f['axpy'](b, x, dst, c)
        for (pt, co), w in zip(extra, weights[-2:], strict=True):
            product_at(f, b, units[0], other, pt, co, dest, w)
        f['native_place'](b, [other[:2], *units, dest], d)
        # Match gf24_nested_norm.emit_prefix exactly from swap onwards.
        b.swap(value, t)
        mask = b.alloc_bits(24)
        b.hmr(t, mask)
        b.free(t)
        self.counts[(label, d, len(tail))] += 1
        return f['O'].A.make_record(b, mask, tensor, delta, guarded)


def install(f, wave, *, audit=None, grouped=True):
    """Call after wave.install_converter_hooks(f). Only redirect during fwalk.
    No edit of emit_source.py, converter.py, or the linked arithmetic modules.
    """
    orig_walk = f['fwalk']
    assert orig_walk.__name__ == 'fwalk_unified'
    assert orig_walk.__globals__ is vars(wave)
    xform = f['xform']
    xform3 = wave.xform3_polarized
    A = f['O'].A
    jobs = Sweeps(f)
    jobs.original = A.emit_prefix
    ready = []
    short = []
    returning = False

    def batch(b, tails, units, other, d):
        from joint76 import emit
        assert returning and not ready and not jobs.pending
        records = emit(f,wave,b,tails,units,other,d)
        for unit,record in zip(units,records,strict=True):
            ready.append((id(b),tuple(f['flat'](other[:2])),tuple(f['flat'](unit)),record))
        jobs.counts['triple',d,len(tails[0])] += 1

    def plain(b, dest, unit, other, delta, reverse):
        if not reverse:
            return xform(b, dest, unit, other, delta, reverse)
        if grouped and returning and len(dest)==7:
            # At m=7 the incumbent sends three plain sweeps in Q,H0,H1 order.
            short.append((dest,unit,other,delta))
            if len(short)==3:
                assert all(g is other and d==delta for _,_,g,d in short)
                batch(b,[x[0] for x in short],[x[1] for x in short],other,delta)
                short.clear()
            return
        label = 'R' if len(dest)%2 == 0 else 'Q_or_H'
        jobs.defer(b, [dest], [unit], other, delta,
                   lambda: xform(b, dest, unit, other, delta, True), label)

    def triple(b, dests, units, other, delta, reverse, f_scope):
        if not reverse:
            return xform3(b, dests, units, other, delta, reverse, f_scope)
        # #76 orders the three rows [H0, H1, Q] and consumes Q first.
        assert f_scope is f
        if grouped:
            batch(b,[dests[2],*dests[:2]],[units[2],*units[:2]],other,delta)
            return
        jobs.defer(b, [dests[2], *dests[:2]], [units[2], *units[:2]], other, delta,
                   lambda: xform3(b, dests, units, other, delta, True, f), 'Q_joint')

    def prefix(builder, source, value, delta=2048, *, tensor=None, guarded=False):
        if ready:
            bid,src,tgt,record = ready.pop(0)
            assert bid==id(builder) and src==tuple(source) and tgt==tuple(value)
            assert delta==2048 and tensor is None and not guarded
            return record
        return jobs.consume(builder, source, value, delta,
                            tensor=tensor, guarded=guarded)

    @wraps(orig_walk)
    def walk(b, a, beta, payload, n0, reverse, prior, frames=()):
        nonlocal returning
        returning = reverse
        assert n0 == 17 and not frames and not jobs.pending and not ready and not short
        assert f['xform'] is xform and wave.xform3_polarized is xform3
        assert A.emit_prefix == jobs.original
        jobs.counts.clear()
        f['xform'], wave.xform3_polarized, A.emit_prefix = plain, triple, prefix
        try:
            result = orig_walk(b, a, beta, payload, n0, reverse, prior)
            assert not jobs.pending and not ready and not short and b.num_allocated_qubits == 865
            for i, m in enumerate(range(15, 0, -2)):
                d = f['places'][i].d
                assert jobs.counts['R', d, m+1] == 1
                if grouped and reverse and m>=7:
                    assert jobs.counts['triple',d,m]==1
                    continue
                assert jobs.counts['Q_joint', d, m] == int(reverse and m >= 9)
                expected = (0 if m >= 9 else 2 + int(m > 1)) if reverse else int(m > 1)
                assert jobs.counts['Q_or_H', d, m] == expected
            assert sum(jobs.counts.values()) == ((21 if grouped else 23) if reverse else 15)
            if audit is not None:
                audit(reverse, dict(jobs.counts))
            return result
        finally:
            f['xform'], wave.xform3_polarized, A.emit_prefix = xform, xform3, jobs.original
    f['fwalk'] = walk
    return jobs
