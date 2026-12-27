# SPDX-License-Identifier: Apache-2.0
"""Clean-from-source confluent-factor scheduler & rank-one endpoint selector.

Algorithm credit: Astra #15 (`labels.py` / `extract_opt.py`, Apache-2.0), re-implemented
self-contained against `kickmix.GF2Field(12)` with zero external table dependencies.
Finds a permutation `ORDER` of the 17 confluent quadratic factors preserving `confluent_U()`
identically while ensuring every aligned node `a in CE.ALIGNED` admits a rank-one (84-T)
Wronskian chart endpoint (`fully_split > 0`).
"""
from functools import cache
import json
import sys
import numpy as np
import kickmix as km

F12 = km.GF2Field(12)
DELTA = 2048


@cache
def _tables():
    # Build GF(2^12) log/exp/trace tables directly from kickmix.GF2Field(12).
    g = F12.primitive_element
    exp = [0] * 8192
    log = [0] * 4096
    x = 1
    for i in range(4095):
        exp[i] = x
        exp[i + 4095] = x
        log[x] = i
        x = F12.mul(x, g)
    exp[8190] = exp[0]
    exp[8191] = exp[1]
    return np.asarray(log, dtype=np.int32), np.asarray(exp, dtype=np.int32)


def _kap(i: int) -> int:
    t = 2 * i
    return DELTA ^ F12.mul(t, t) ^ t


@cache
def _options():
    log, exp = _tables()

    def m(x, y):
        return np.where((x != 0) & (y != 0), exp[log[x] + log[y]], 0)

    def inv_arr(x):
        return np.where(x == 0, 0, exp[4095 - log[x]])

    def trace(x):
        y = x.copy()
        cur = x.copy()
        for _ in range(11):
            cur = m(cur, cur)
            y ^= cur
        return y

    u0 = np.arange(4096, dtype=np.int32)
    den = m(u0, u0) ^ u0 ^ DELTA
    u = 1 ^ m(inv_arr(den), 1 ^ u0)
    w = inv_arr(den)
    u = np.append(u, 1)
    w = np.append(w, 0)
    assert np.all((m(u, u) ^ m(u, w) ^ m(np.full_like(w, DELTA), m(w, w))) == 1)

    def valid(beta: int):
        t = u ^ 1 ^ beta
        n = m(t, t) ^ m(t, w) ^ m(np.full_like(w, DELTA), m(w, w))
        x = n ^ w
        y = m(np.full_like(n, DELTA), n) ^ t ^ m(np.full_like(w, DELTA ^ 1), w)
        return (n != 0) & (trace(m(m(x, y), m(inv_arr(n), inv_arr(n)))) == 0)

    v0 = valid(0)
    masks = {}
    for x in range(1, 32):
        # For any two distinct factor indices a, b in 0..16, kap(a)^kap(b) depends ONLY on a^b!
        kdiff = _kap(x) ^ _kap(0)
        beta = F12.invert(F12.pow(kdiff, 2048))
        masks[x] = valid(beta)
    return u, w, v0, masks


def select(a: int, old):
    u, w, v0, masks = _options()
    ok = v0.copy()
    for b in old:
        ok &= masks[a ^ b]
    idx = np.flatnonzero(ok)
    return (int(len(idx)), (int(u[idx[0]]), int(w[idx[0]])) if len(idx) else None)


@cache
def order():
    @cache
    def go(t):
        if len(t) == 4:
            return t
        for a in reversed(t):
            tail = tuple(j for j in t if j != a)
            if select(a, tail)[0]:
                seq = go(tail)
                if seq:
                    return seq + (a,)
        return ()

    for pair in [(0, 1), *((j, k) for k in range(1, 17) for j in range(k) if (j, k) != (0, 1))]:
        seq = go(tuple(i for i in range(17) if i not in pair))
        if seq:
            return pair + seq
    raise AssertionError("no admissible confluent factor ordering")


def bind(CE, out):
    import raw_query_extractor as RQ
    import aligned_native as al
    import rank_one_endpoint as end
    assert "endnode" not in sys.modules, "terminal_guard must patch endnode.py before bind()"
    seq = order()
    assert seq[:6] == tuple(range(6)) and sorted(seq) == list(range(17))
    CE.ORDER = seq
    original = tuple(CE.confluent_U())
    alpha, kap = CE._alpha, CE._kappa
    CE._alpha = lambda j: alpha(seq[j])
    CE._kappa = lambda j: kap(seq[j])
    assert tuple(CE.confluent_U()) == original, "confluent_U polynomial changed!"
    raw_view, raw_node = RQ.node_view, RQ.node
    RQ.node_view = lambda b, w, j: raw_view(b, w, seq[j])
    RQ.node = lambda j: raw_node(seq[j])
    al.kap = end.kap = CE._kappa
    info = end.data()
    for a in CE.ALIGNED:
        count, (u, w) = select(seq[a], seq[2:a])
        assert count > 0, f"no rank-one endpoint at scheduled node a={a}"
        info[a] = {"c": [u, w], "t": [u ^ 1, w], "fully_split": count}
    for a in CE.ALIGNED:
        assert al.make(a) == end.chart(a)
        for j in [0, *range(3, a + 1)]:
            al.geometry(end.chart(a)["t"][j])
    cert = {"order": list(seq), "aligned": list(CE.ALIGNED), "charts": {str(j): info[j] for j in CE.ALIGNED}, "modulus": list(original)}
    (out / "placement.json").write_text(json.dumps(cert, indent=2))
    print(f"extract_factor_order: scheduled {seq} (rank-1 endpoints on all ALIGNED={CE.ALIGNED})", flush=True)


if __name__ == "__main__":
    seq = order()
    print("ORDER:", seq)
    for j in range(6, 17):
        cnt, pt = select(seq[j], seq[2:j])
        print(f"  pos {j:2d} (orig {seq[j]:2d}): {cnt:3d} rank-1 charts, first={pt}")
