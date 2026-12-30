# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #131 Track 1A/3: Reusable Window131 4|7 Hybrid Compiler.

Combines:
  - #124 exact lookahead Window (optimal high-basis cut ordering across stages)
  - Track 2 tensor_rank_gf2.dll + #112 planes112.dll lifted per-stage pair solvers (e.g. 201 writes on A=1,714 555!)
  - Multi-CCZ_IF terminal cleanup (raw + conjugated cubic phase repair at 0.5 expected CCX)
  - Stage-permutation search (e.g. heavy-low stage first!) + 0-CCX GL(11,2) shears
  - 0-CCX scratch-swap HMR restoration of borrowed sign anchors
"""
from __future__ import annotations

import ctypes as ct
import itertools
import random
import time

import numpy as np

from guard131 import DIR_124, peak_rss_bytes, setup_apache_paths

setup_apache_paths()
import algebra as d
from algebra import Emit, Lin, broadcast, dot, each, pack
from gl11_shears import rotate_table, sample_bt_shear, sample_l12_bt_shear, synthesize_affine_ops
from stream38_cczif import combo_hmr_multi_cczif, emit_hmr_events
from stream47_cczif import GROUPS, MASKS, contract, low_dag
from stream47_staged_cczif import solve_stage_pairs
from verify131 import serialize_ops, signok

CUT47 = ct.CDLL(str(DIR_124 / "stream47.dll")).grow
CUT47.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_uint64, ct.c_int, ct.c_void_p]
CUT47.restype = ct.c_int


class Window131:
    """4|7 lookahead Window with 0-CCX scratch-swap HMR sign-anchor uncompute & Multi-CCZ_IF terminal cleanup."""

    def __init__(self, e: Emit, h: int, borrow: int, seed: int):
        self.e = e
        self.h = h
        self.rand = random.Random(seed)
        self.live = {128: (1 << h) - 1, **{4 + i: pack((np.arange(h) >> i) & 1) for i in range(7)}}
        self.pure = Lin()
        self.birth = []
        self.nrelease = 0
        self.sign = []
        self.bridge = 0
        for t in self.live:
            self.record(t)
        for k, (a, b) in enumerate(itertools.islice(itertools.combinations(range(4, 11), 2), borrow)):
            t = 17 + 7 * k
            self.sign.append((t, a, b))
            self.create(1 << a, 1 << b, self.live[a] & self.live[b], t)
        self.base = self.live.copy()

    def record(self, t: int):
        if self.pure.add(self.live[t], 1 << len(self.birth)):
            self.birth.append((len(self.e.ops), t))

    def create(self, u: int, v: int, x: int, t: int | None = None):
        if t is None:
            t = self.e.alloc()
        self.e.gate(u, v, 1 << t, "high")
        self.live[t] = x
        self.record(t)

    def advance(self, goals: list[int]) -> bool:
        n = len(self.live)
        buf = b"".join(x.to_bytes(16, "little") for x in [*self.live.values(), *goals])
        out = (ct.c_uint64 * 6)()
        k = CUT47(buf, n, n + len(goals), self.rand.getrandbits(63) | 1, 256 if n < 40 else 128, out)
        assert k >= 0
        if k:
            a, b, x = [int(out[i]) | (int(out[i + 1]) << 64) for i in (0, 2, 4)]
            wires = [1 << t for t in self.live]
            u, v = dot(a, wires), dot(b, wires)
            self.create(u, v, x)
            return True
        return False

    def release(self, goal_basis: dict):
        S = goal_basis.copy()
        pivot = None
        for t, x in self.live.items():
            rep = d._add(S, x, 1 << t)
            if rep is None:
                if pivot is None:
                    pivot = t
                    assert pivot not in self.base
            elif pivot is not None and (rep >> pivot) & 1:
                self.live[t] ^= self.live[pivot]
                self.e.ops.append(("CX", pivot, t))
        assert pivot is not None
        ev = d._measure_single_quad(self.live, pivot, self.h)
        assert ev
        self.e.measure(pivot, [tuple(q for q in t if q != 128) for t in ev[2]])
        self.nrelease += 1

    def aim(self, wants: list[int], cap: int):
        S = d._span(self.base.values())
        goals = []
        for x in wants:
            if len(S) == cap:
                break
            if d._add(S, x) is None:
                goals.append(x)
        while True:
            T = d._span(self.live.values())
            pending = [x for x in goals if d._add(T, x) is None]
            if not pending:
                break
            if len(self.live) >= cap:
                self.release(S)
            if not self.advance(pending):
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

    def finish(self, hi: list[int], max_ccz: int = 8):
        missing = [x for x in hi if self.pure.reduce(x)[0]]
        if missing:
            self.aim(missing, min(self.h, len(self.live) + len(self.e.free)))
        adds = {}
        for i, x in enumerate(hi):
            for j in each(self.pure.solve(x)):
                adds[j] = adds.get(j, 0) ^ (1 << i)
        best_term = None
        for br in range(16):
            end0 = combo_hmr_multi_cczif(self.base, self.live, self.h, max_ccz=0, try_conjugated=False)
            if end0 is not None:
                if best_term is None or float(br) < best_term[0]:
                    best_term = (float(br), list(self.e.ops), set(self.e.free), dict(self.e.stats), end0)
                break
            if max_ccz > 0:
                endc = combo_hmr_multi_cczif(self.base, self.live, self.h, max_ccz=max_ccz, try_conjugated=True, conj_tries=120)
                if endc is not None:
                    n_ccz = sum(
                        sum(1 for t in ev[2] if len(t) == 3)
                        if ev[0] == "M"
                        else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                        for ev in endc
                    )
                    if best_term is None or br + 0.5 * n_ccz < best_term[0]:
                        best_term = (br + 0.5 * n_ccz, list(self.e.ops), set(self.e.free), dict(self.e.stats), endc)
                    if n_ccz <= 1:
                        break
            if best_term is not None and br + 1 >= best_term[0]:
                break
            B = d._span(self.live.values())
            a, b = next(
                (a, b)
                for a, b in itertools.combinations(range(4, 11), 2)
                if d._solve(B, self.live[a] & self.live[b]) is None
            )
            self.create(1 << a, 1 << b, self.live[a] & self.live[b])
            self.bridge += 1
        assert best_term is not None
        _, self.e.ops, self.e.free, self.e.stats, end = best_term
        emit_hmr_events(self.e, end)
        for t, a, b in self.sign:
            q = self.e.alloc()
            self.e.ops.extend([("CX", t, q), ("CX", q, t)])
            self.e.undo(q, 1 << a, 1 << b)
        for j in sorted(adds, reverse=True):
            i, q = self.birth[j]
            self.e.ops[i:i] = broadcast(1 << q, adds[j])


def compile_47_hybrid_cczif(
    delta: np.ndarray,
    *,
    borrow: bool = False,
    seed: int = 124,
    n_gl11: int = 2,
    max_ccz: int = 8,
) -> tuple[bytes, dict]:
    """Compile any 4|7 delta using Window131 + lifted pair covers + stage permutations + GL(11,2) shears."""
    t0 = time.monotonic()
    a, j = delta.shape
    if borrow:
        assert signok(delta)
    base_model = contract(delta)
    L0 = base_model[4]

    group_bank = {
        15: [("555", GROUPS["555"]), ("cubic", GROUPS["cubic"])],
        12: [("66", GROUPS["66"]), ("8+4_closed", [[2, 4, 6, 8, 10, 12, 14, 15], [1, 3, 5, 7]])],
        10: [("55", GROUPS["55"]), ("64", GROUPS["64"])],
        8: [("44", GROUPS["44"]), ("8", GROUPS["8"])],
    }[L0]

    rng = np.random.default_rng(seed + 1317)
    shears: list[tuple[np.ndarray | None, int]] = [(None, 0)]
    for _ in range(n_gl11):
        if L0 == 12:
            shears.append(sample_l12_bt_shear(a, rng))
        elif L0 == 15:
            shears.append(sample_bt_shear(a, 4, rng, mix_low=True))

    best = None
    for si, (M, c) in enumerate(shears):
        cx_br = synthesize_affine_ops(M, c) if M is not None else []
        dw = rotate_table(delta, M, c)[0] if M is not None else delta.copy()
        if borrow:
            dw = dw.copy()
            dw ^= (dw & 32) << 1
        model = contract(dw)
        x, fan, hi0, lo0, L = model
        if L != L0:
            continue
        h = len(x)
        for gname, groups in (group_bank if si == 0 else group_bank[:1]):
            stages, dts = [], []
            for gi, gs in enumerate(groups):
                ps, dt = solve_stage_pairs(x, fan, gs, L, seed=seed + 37 * gi + 97 * si)
                stages.append(ps)
                dts.append(dt)
            hi = hi0.copy()
            lo = lo0.copy()
            for o, ma, mb, u, v in sum(stages, []):
                for i in each(o):
                    hi[i] ^= u & v
                for i in each(ma):
                    for jj in each(mb):
                        lo[i | jj] ^= o
            needs = [set(g) for g in groups]
            for need, block in zip(needs, stages):
                for _, ma, mb, _, _ in block:
                    need.update(each(ma | mb))
            for k_l in range(1, 16):
                if lo[k_l] and not any(k_l in need for need in needs):
                    idx_m = min(range(len(needs)), key=lambda i: len(low_dag(needs[i] | {k_l})))
                    needs[idx_m].add(k_l)
            base_jobs = []
            for need, block in zip(needs, stages):
                seq = low_dag(need)
                drop = {}
                for k_l, u, v in seq:
                    for p in (u, v):
                        if p in need or p.bit_count() != 2 or k_l.bit_count() != 3:
                            continue
                        if sum(p in t[1:] for t in seq) == 1:
                            drop[k_l] = p
                base_jobs.append((seq, list(block), drop))

            perms = list(itertools.permutations(range(len(base_jobs)))) if (si == 0 and len(base_jobs) <= 3) else [tuple(range(len(base_jobs))), tuple(reversed(range(len(base_jobs))))]
            for perm in perms:
                jobs = [base_jobs[i] for i in perm]
                lo_c = lo.copy()
                e = Emit()
                e.public = 11 + 7 * j
                e.free = set(range(e.public, 128))
                flips = [("CX", 16 + 7 * k, 17 + 7 * k) for k in range(j)] if borrow else []
                e.ops += flips
                W = Window131(e, h, j if borrow else 0, seed + 17 * si)
                todo = sum([b for _, b, _ in jobs], [])
                started = False

                def focus(cap):
                    wants = [v for p in todo for v in p[3:]] + [x_h for x_h in hi if W.pure.reduce(x_h)[0]]
                    W.aim(wants, min(h, cap))
                    return d._lookup(W.live)

                for seq, block, drop in jobs:
                    cap = 8 + 128 - e.public + len(flips) - len(seq)
                    B = focus(cap) if (len(W.live) > cap or not started) else d._lookup(W.live)
                    started = True
                    wires = {1: 1, 2: 2, 4: 4, 8: 8}
                    stack = {}
                    for k_l, u, v in seq:
                        q = e.scratch(wires[u], wires[v], "low")
                        stack[k_l] = (q, wires[u], wires[v])
                        wires[k_l] = 1 << q
                        if k_l in drop:
                            p = drop[k_l]
                            e.undo(*stack.pop(p))
                            del wires[p]
                    for k_l in wires:
                        if lo_c[k_l]:
                            e.lin(wires[k_l], lo_c[k_l])
                            lo_c[k_l] = 0
                    cap += len(drop)
                    pending = block.copy()
                    while pending:
                        for p in pending.copy():
                            o, u, v, r, s = p
                            a0, b0 = d._solve(B, r), d._solve(B, s)
                            if a0 is None or b0 is None:
                                continue
                            e.gate(a0 ^ dot(v, wires), b0 ^ dot(u, wires), o << 11, "writes")
                            todo.remove(p)
                            pending.remove(p)
                        if pending:
                            B = focus(cap)
                    for k_l, node in reversed(list(stack.items())):
                        if k_l in drop:
                            e.measure(node[0], [tuple(each(k_l))])
                        else:
                            e.undo(*node)
                assert not todo and not any(lo_c)
                W.finish(hi, max_ccz=max_ccz)
                e.ops += flips
                full_ops = cx_br + e.ops + list(reversed(cx_br))
                nx = sum(o[0] == "CCX" for o in full_ops)
                nz = sum(o[0] == "CCZ" for o in full_ops)
                exp_c = nx + 0.5 * nz
                if best is None or exp_c < best[0]:
                    raw = serialize_ops(full_ops, j=j, ns=11)
                    meta = dict(
                        engine="stream47_hybrid_cczif",
                        A=a,
                        J=j,
                        H=h,
                        rank=len(fan),
                        L=L,
                        mode="sign" if borrow else "strict",
                        plan_name=f"{gname}_p{''.join(map(str, perm))}",
                        gl11_idx=si,
                        dts=dts,
                        components=dict(e.stats),
                        ccx=nx,
                        ccz_if=nz,
                        expected_one_way=exp_c,
                        evictions=W.nrelease,
                        bracket_cx_x=len(cx_br),
                        seconds=round(time.monotonic() - t0, 2),
                        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
                    )
                    best = (exp_c, raw, meta)
    assert best is not None
    return best[1], best[2]
