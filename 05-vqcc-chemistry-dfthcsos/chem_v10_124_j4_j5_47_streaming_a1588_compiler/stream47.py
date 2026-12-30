# SPDX-License-Identifier: Apache-2.0
"""4|7 streaming synthesis for 11-bit addresses and J=4 or J=5."""

from guard import ROOT, peak, peak_commit
import ctypes as C
import itertools, random, sys, time, json, hashlib, io
from pathlib import Path
import numpy as np
import algebra as d
from algebra import Emit, Lin, pack, dot, each, broadcast

sys.path[:0] = [
    str(ROOT.parent.parent / "data/official/verifiers"),
    str(ROOT.parents[2] / "00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/_km"),
]
import kickmix as km
from dfthcsos.scoreinfra import circuits as official
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

cut = C.CDLL(str(ROOT / "stream47.dll")).grow
cut.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_uint64, C.c_int, C.c_void_p]
cut.restype = C.c_int
MASKS = {
    15: list(range(1, 16)),
    12: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15],
    10: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12],
    8: [1, 2, 3, 4, 5, 7, 8, 12],
}
GROUPS = {
    "555": [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]],
    "78": [list(range(1, 8)), list(range(8, 16))],
    "66": [[1, 2, 3, 4, 5, 7], [6, 8, 10, 12, 14, 15]],
    "55": [[1, 2, 3, 5, 7], [4, 6, 8, 10, 12]],
    "44": [[1, 2, 3, 7], [4, 5, 8, 12]],
    "8": [MASKS[8]],
    "64": [[1, 2, 3, 5, 6, 7], [4, 8, 10, 12]],
    "cubic": [[1, 2, 4, 8, 3], [7, 9, 10, 11, 12], [5, 6, 13, 14, 15]],
}
DEFAULT = {15: "555", 12: "66", 10: "55", 8: "44"}


def sha(x):
    return hashlib.sha256(x).hexdigest()


def save(p, z):
    Path(p).write_text(json.dumps(z, indent=2, default=int) + "\n", encoding="utf8")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def safe(p):
    p = Path(p).resolve()
    if p.name.lower() == "guarded.npz":
        raise ValueError("excluded input")
    return p


def directory(p):
    p = (ROOT / p).resolve()
    if not p.is_relative_to(ROOT) or p == ROOT:
        raise ValueError("output outside run directory")
    p.mkdir(parents=True, exist_ok=True)
    return p


def signok(w):
    return not np.any((w ^ (w >> 1)) & 32)


def contract(delta):
    a, j = delta.shape
    assert a in range(1025, 2049) and j in (4, 5) and delta.dtype == np.uint8 and delta.max() < 128
    h = (a + 15) // 16
    bits = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[:, :, :7].reshape(a, 7 * j)
    high = [pack(c) for c in bits[::16].T]
    mixed = bits ^ bits[np.arange(a) % 16] ^ bits[np.arange(a) // 16 * 16] ^ bits[0]
    idx, fan = d._gf2_col_basis(mixed)
    x = np.zeros((h * 16, len(idx)), dtype="u1")
    x[:a] = mixed[:, idx]
    x = x.reshape(h, 16, len(fan))
    lo = [sum(int(b) << i for i, b in enumerate(row)) for row in bits[:16]]
    lo[0] = 0
    for i in range(1, 16):
        lo[i] ^= sum(int(b) << q for q, b in enumerate(bits[0]))
    for b in (1, 2, 4, 8):
        for i in range(16):
            if i & b:
                x[:, i] ^= x[:, i ^ b]
                lo[i] ^= lo[i ^ b]
    if a % 16:
        x[-1, a % 16 :] = 0
    active = [i for i in range(1, 16) if lo[i] or x[:, i].any()]
    L = min(k for k in MASKS if set(active) <= set(MASKS[k]))
    return x, fan, high, lo, L


def matching(indices, allowed):
    if not indices:
        return []
    i = indices[0]
    for k, j in enumerate(indices[1:], 1):
        if i | j in allowed:
            z = matching(indices[1:k] + indices[k + 1 :], allowed)
            if z is not None:
                return [(i, j)] + z
    return None


def plan(model, key, seed=124):
    x, fan, high, lo, L = model
    groups = GROUPS[key]
    assert set(sum(groups, [])) == set(MASKS[L])
    m = len(fan)
    stages = []
    for stage, g in enumerate(groups):
        block = None
        if 2 <= m <= 30 and len(g) * m >= len(x) - 3:
            proj = d.planes(x[:, g], fan, seed + stage, min(16, (m + 3) // 2 + 2), 1, 3)
            if proj is not None:
                basis = [1 << i for i in g]
                block = [(s, dot(a, basis), dot(b, basis), u, v) for s, a, b, u, v in proj]
        if block is None:
            pairs = matching(g, MASKS[L]) or list(
                itertools.zip_longest(g[::2], g[1::2], fillvalue=0)
            )
            block = [
                (o, 1 << a, (1 << b if b else 0), pack(x[:, a, i]), pack(x[:, b, i]))
                for i, o in enumerate(fan)
                for a, b in pairs
                if x[:, [a, b], i].any()
            ]
        stages.append(block)
    # Pair odd residual columns across blocks when no plane eliminated them.
    stray = []
    for i, block in enumerate(stages):
        for p in list(block):
            if not p[2]:
                stages[i].remove(p)
                stray.append((i, p))
    while stray:
        i, (o, a, b, u, v) = stray.pop(0)
        idx = next((k for k, (_, p) in enumerate(stray) if p[0] == o), None)
        if idx is not None:
            _, (_, b, _, v, _) = stray.pop(idx)
        stages[i].append((o, a, b, u, v))
    return stages


def low_dag(need):
    """Minimum-size monomial extension for this stage. Return topological order."""
    need = set(need) - {0, 1, 2, 4, 8}
    extra = set(range(1, 16)) - need - {1, 2, 4, 8}
    for size in range(len(extra) + 1):
        for more in itertools.combinations(sorted(extra), size):
            live = {1, 2, 4, 8}
            seq = []
            for j in sorted(need | set(more), key=lambda j: (j.bit_count(), j)):
                p = next(((i, j ^ i) for i in sorted(live) if i & j == i and j ^ i in live), None)
                if not p:
                    break
                seq.append((j, *p))
                live.add(j)
            else:
                return seq
    raise ValueError(need)


def organize(model, key, stages, cubic):
    hi = model[2].copy()
    lo = model[3].copy()
    for o, a, b, u, v in sum(stages, []):
        for i in each(o):
            hi[i] ^= u & v
        for i in each(a):
            for j in each(b):
                lo[i | j] ^= o
    stages = [list(b) for b in stages]
    needs = [set(g) for g in GROUPS[key]]
    for need, block in zip(needs, stages):
        for _, a, b, _, _ in block:
            need.update(each(a | b))
    for j in range(1, 16):
        if lo[j] and not any(j in need for need in needs):
            # Paired planes may add an omitted *pure* low coefficient.
            i = min(range(len(needs)), key=lambda i: len(low_dag(needs[i] | {j})))
            needs[i].add(j)
    # Retire a quadratic parent after creating its only cubic child.
    # The child may then be erased via a single conditional CCZ.
    out = []
    for idx, (need, block) in enumerate(zip(needs, stages)):
        seq = low_dag(need)
        drop = {}
        if cubic:
            for j, u, v in seq:
                for p in (u, v):
                    if p in need or p.bit_count() != 2 or j.bit_count() != 3:
                        continue
                    if sum(p in t[1:] for t in seq) == 1:
                        drop[j] = p
        out.append((seq, block, drop))
    return out, hi, lo


class Window:
    def __init__(self, e, h, borrow, seed):
        self.e = e
        self.h = h
        self.rand = random.Random(seed)
        self.live = {128: (1 << h) - 1, **{4 + i: pack((np.arange(h) >> i) & 1) for i in range(7)}}
        self.pure = Lin()
        self.birth = []
        self.events = []
        self.nrelease = 0
        self.tries = 0
        self.sign = []
        self.bridge = 0
        for t in self.live:
            self.record(t)
        for k, (a, b) in enumerate(
            itertools.islice(itertools.combinations(range(4, 11), 2), borrow)
        ):
            t = 17 + 7 * k
            self.sign.append((t, a, b))
            self.create(1 << a, 1 << b, self.live[a] & self.live[b], t)
        self.base = self.live.copy()

    def record(self, t):
        if self.pure.add(self.live[t], 1 << len(self.birth)):
            self.birth.append((len(self.e.ops), t))

    def create(self, u, v, x, t=None):
        if t is None:
            t = self.e.alloc()
        self.e.gate(u, v, 1 << t, "high")
        self.live[t] = x
        self.record(t)

    def advance(self, goals):
        n = len(self.live)
        buf = b"".join(x.to_bytes(16, "little") for x in [*self.live.values(), *goals])
        out = (C.c_uint64 * 6)()
        k = cut(buf, n, n + len(goals), self.rand.getrandbits(63) | 1, 256 if n < 40 else 128, out)
        assert k >= 0
        if k:
            self.tries += k
            a, b, x = [int(out[i]) | (int(out[i + 1]) << 64) for i in (0, 2, 4)]
            wires = [1 << t for t in self.live]
            u, v = dot(a, wires), dot(b, wires)
            assert x == dot(u, self.live) & dot(v, self.live)
            self.create(u, v, x)
            return True
        return False

    def release(self, goal_basis):
        # Extend the next cut's basis with live directions. Drop one quotient
        # pivot after eliminating it in all the surviving physical wires.
        S = goal_basis.copy()
        pivot = None
        for t, x in self.live.items():
            rep = d._add(S, x, 1 << t)
            if rep is None:
                if pivot is None:
                    pivot = t
                    assert pivot not in self.base
            elif pivot is not None and rep >> pivot & 1:
                self.live[t] ^= self.live[pivot]
                self.e.ops.append(("CX", pivot, t))
        assert pivot is not None
        ev = d._measure_single_quad(self.live, pivot, self.h)
        assert ev
        self.e.measure(pivot, [tuple(q for q in t if q != 128) for t in ev[2]])
        self.nrelease += 1

    def aim(self, wants, cap):
        S = d._span(self.base.values())
        goals = []
        for x in wants:
            if len(S) == cap:
                break
            if d._add(S, x) is None:
                goals.append(x)
        n0 = len(self.live)
        nr = self.nrelease
        while True:
            T = d._span(self.live.values())
            pending = [x for x in goals if d._add(T, x) is None]
            if not pending:
                break
            if len(self.live) >= cap:
                self.release(S)
            if not self.advance(pending):
                # If early products lack a kernel, spend one slot on a
                # quadratic starter. Recompute the maximal feasible prefix.
                if len(self.live) >= cap:
                    raise ArithmeticError("no one-product cut available")
                B = d._span(self.live.values())
                u, v = next(
                    (a, b)
                    for a, b in itertools.chain(
                        itertools.combinations(range(4, 11), 2),
                        itertools.combinations([t for t in self.live if t != 128], 2),
                    )
                    if d._solve(B, self.live[a] & self.live[b]) is None
                )
                t = self.e.alloc()
                self.create(1 << u, 1 << v, self.live[u] & self.live[v], t)
                old = self.base
                self.base = {**old, t: self.live[t]}
                self.aim(wants, cap)
                self.base = old
                return
        while len(self.live) > cap:
            self.release(S)
        self.events.append(
            dict(
                start=n0,
                end=len(self.live),
                cap=cap,
                evictions=self.nrelease - nr,
                goals=len(goals),
            )
        )

    def finish(self, hi):
        missing = [x for x in hi if self.pure.reduce(x)[0]]
        if missing:
            self.aim(missing, min(self.h, len(self.live) + len(self.e.free)))
        adds = {}
        for i, x in enumerate(hi):
            for j in each(self.pure.solve(x)):
                adds[j] = adds.get(j, 0) ^ (1 << i)
        for _ in range(22):
            end = d.combo_hmr_schedule(self.base, self.live, self.h)
            if end is not None:
                break
            B = d._span(self.live.values())
            a, b = next(
                (a, b)
                for a, b in itertools.combinations(range(4, 11), 2)
                if d._solve(B, self.live[a] & self.live[b]) is None
            )
            assert self.e.free
            self.create(1 << a, 1 << b, self.live[a] & self.live[b])
            self.bridge += 1
        assert end is not None
        for ev in end:
            if ev[0] == "C":
                self.e.ops.append(("CX", *ev[1:]))
            else:
                self.e.measure(ev[1], [tuple(q for q in t if q != 128) for t in ev[2]])
        for t, a, b in self.sign:
            q = self.e.alloc()
            self.e.ops.extend([("CX", t, q), ("CX", q, t)])
            self.e.undo(q, 1 << a, 1 << b)
        for j in sorted(adds, reverse=True):
            i, q = self.birth[j]
            self.e.ops[i:i] = broadcast(1 << q, adds[j])
        assert len(self.e.free) == 128 - self.e.public


def emit(delta, model, key, stages, borrow=False, seed=124, cubic=True, reverse=False):
    x, fan, _, _, L = model
    a, j = delta.shape
    h = len(x)
    e = Emit()
    e.public = 11 + 7 * j
    e.free = set(range(e.public, 128))
    flips = [("CX", 16 + 7 * k, 17 + 7 * k) for k in range(j)] if borrow else []
    e.ops += flips
    W = Window(e, h, j if borrow else 0, seed)
    jobs, hi, lo = organize(model, key, stages, cubic)
    if reverse:
        jobs.reverse()
    todo = sum([b for _, b, _ in jobs], [])
    starts = []
    issued = 0

    def focus(cap):
        wants = [v for p in todo for v in p[3:]] + [x for x in hi if W.pure.reduce(x)[0]]
        W.aim(wants, min(h, cap))
        return d._lookup(W.live)

    for seq, block, drop in jobs:
        cap = 8 + 128 - e.public + len(flips) - len(seq)
        if len(W.live) > cap or not starts:
            B = focus(cap)
        else:
            B = d._lookup(W.live)
        wires = {1: 1, 2: 2, 4: 4, 8: 8}
        stack = {}
        for k, u, v in seq:
            q = e.scratch(wires[u], wires[v], "low")
            stack[k] = (q, wires[u], wires[v])
            wires[k] = 1 << q
            if k in drop:
                p = drop[k]
                e.undo(*stack.pop(p))
                del wires[p]
        for k in wires:
            if lo[k]:
                e.lin(wires[k], lo[k])
                lo[k] = 0
        cap += len(drop)
        pending = block.copy()
        counts = []
        while pending:
            before = len(pending)
            for p in pending.copy():
                o, u, v, r, s = p
                a0, b0 = d._solve(B, r), d._solve(B, s)
                if a0 is None or b0 is None:
                    continue
                e.gate(a0 ^ dot(v, wires), b0 ^ dot(u, wires), o << 11, "writes")
                todo.remove(p)
                pending.remove(p)
                issued += 1
            counts.append(before - len(pending))
            if pending:
                B = focus(cap)
                assert all(d._solve(B, v) is not None for v in pending[0][3:])
        starts.append(
            dict(stage_pairs=len(block), writes_per_cut=counts, low=len(seq), early=len(drop))
        )
        for k, node in reversed(list(stack.items())):
            if k in drop and cubic == "redo":
                if not e.free:
                    W.release(d._span(W.base.values()))
                u, v = each(drop[k])
                q = e.scratch(1 << u, 1 << v, "redo")
                e.undo(node[0], 1 << q, 1 << next(each(k ^ drop[k])))
                e.undo(q, 1 << u, 1 << v)
            elif k in drop:
                e.measure(node[0], [tuple(each(k))])
            else:
                e.undo(*node)
    assert not todo and not any(lo)
    W.finish(hi)
    e.ops += flips
    ccx = sum(e.stats.values())
    ccz = sum(t[0] == "CCZ" for t in e.ops)
    return e, dict(
        plan=key,
        seed=seed,
        reverse=reverse,
        cubic=cubic,
        components=e.stats,
        expected=ccx + ccz / 2,
        rank=len(fan),
        L=L,
        bank_count=h,
        work=128 - e.public + len(flips),
        evictions=W.nrelease,
        span_high=len(W.pure) - 8,
        repairs=W.bridge,
        stages=starts,
        cuts=W.events,
        steer_attempts=W.tries,
    )


def compile_delta(delta, mode="strict", key=None, seed=124, cubic=True):
    assert mode in ("strict", "sign")
    z = delta.copy()
    if mode == "sign":
        assert signok(z)
        z ^= (z & 32) << 1
    model = contract(z)
    key = key or DEFAULT[model[-1]]
    stages = plan(model, key, seed)
    return emit(z, model, key, stages, mode == "sign", seed, cubic)


if __name__ == "__main__":
    sys.modules["stream47"] = sys.modules[__name__]
    from compile47 import main

    main()
