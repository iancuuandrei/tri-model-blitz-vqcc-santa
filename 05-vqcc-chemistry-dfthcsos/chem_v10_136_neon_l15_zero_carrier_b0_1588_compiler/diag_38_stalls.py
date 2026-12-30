# SPDX-License-Identifier: Apache-2.0
"""Diagnose EVERY single excess high CCX above zero-recompute LB in A=1,588 3|8 (B0 & B1)!"""
from __future__ import annotations

import itertools
import time
import numpy as np

from guard136 import INP_24_DIAG, peak_rss_bytes, setup_apache_paths
setup_apache_paths()
import compile_table as d
import engines as eng112
import window as w
from native import Emit, Lin, broadcast, dot, each
from stream38_cczif import combo_hmr_multi_cczif, emit_hmr_events
from t_hyperplane import (
    pack_bits_35,
    sample_joint_gl11_bijection,
    solve_exact_terminal_lift,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from gl11_shears import rotate_table, synthesize_affine_ops
from verify136 import serialize_ops, verify_single_kmb


def run_diag_38(
    prev, nxt, *, use_t=False, iq=22, nanchor=4, locksize=12, cap=20, speed=4.0,
    seed=112, nseeds_plane=5, gl11_M=None, gl11_c=0, wide_gap=None, drop_anchors_late=False,
):
    t0 = time.monotonic()
    A = len(prev)
    delta = (prev ^ nxt).astype(np.uint8)
    zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
    word_cx_ops, borrow_wires, M_word = synthesize_word_basis_transform(zero_masks, 35, 11)
    dt_bits = (unpack_bits_35(delta) @ M_word.T) & 1
    delta_t = pack_bits_35(dt_bits, j=5)

    cx_br = []
    if gl11_M is not None:
        cx_br = synthesize_affine_ops(gl11_M, gl11_c)
        delta_w, _ = rotate_table(delta_t, gl11_M, gl11_c)
    else:
        delta_w = delta_t.copy()

    X_full, fan_full, high, low = eng112.tensor(delta_w, 8)
    H = len(X_full)
    T_mask = None
    if use_t and (A % 8):
        X_m, fan_m, _, _ = eng112.tensor(delta_w[: A - (A % 8)], 8)
        sd, plan, gm = eng112.choose_groups(X_m, fan_m, seed, nseeds_plane)
        lr = solve_exact_terminal_lift(delta_w, gm, low_bits=3)
        if lr is not None:
            T_mask, groups = lr
        else:
            sd, plan, groups = eng112.choose_groups(X_full, fan_full, seed, nseeds_plane)
    else:
        sd, plan, groups = eng112.choose_groups(X_full, fan_full, seed, nseeds_plane)

    H_eff = (H - 1) if T_mask is not None else H
    e = Emit()
    e.ops.extend(word_cx_ops)
    base = eng112.basehi(H, 3)
    live = base.copy()
    rng = np.random.default_rng(seed)
    birth = []
    pure = Lin()
    stack = []
    sign_high_nodes = []
    recomps = 0

    def record(t, phase=""):
        nonlocal recomps
        if pure.add(live[t], 1 << len(birth)):
            birth.append((len(e.ops), t))
        else:
            recomps += 1

    for t in live:
        record(t, "base")

    def in_T(z):
        return T_mask is None or ((z & T_mask).bit_count() % 2 == 0)

    used_qp = set()
    S_cur = d._span(live.values())
    cands = []
    for qa, qb in itertools.combinations(range(3, 11), 2):
        z = live[qa] & live[qb]
        if in_T(z):
            cands.append((1 << qa, 1 << qb, z, (qa, qb)))
    for _ in range(2048):
        if len(cands) >= 16:
            break
        ma = int(rng.integers(1, 256)) << 3
        mb = int(rng.integers(1, 256)) << 3
        if ma != mb:
            z = dot(ma, live) & dot(mb, live)
            if in_T(z):
                cands.append((ma, mb, z, None))
    for qt in borrow_wires:
        for um, vm, z, qp in cands:
            if d._solve(S_cur, z) is None:
                e.gate(um, vm, 1 << qt, "sign_compute")
                live[qt] = z
                base[qt] = z
                record(qt, "sign")
                d._add(S_cur, z)
                sign_high_nodes.append((qt, um, vm))
                if qp:
                    used_qp.add(qp)
                break

    protected = list(base.values())
    anchors = []
    slots = []
    ll = Lin((x, 1 << j) for j, x in enumerate([85, 102, 120]))

    def addlow(n):
        while len(stack) < n:
            am, bm, z = plan[len(stack)]
            am, bm = dot(am, [1, 2, 4] + slots), dot(bm, [1, 2, 4] + slots)
            t = e.scratch(am, bm, "low")
            stack.append((t, am, bm))
            slots.append(1 << t)
            assert ll.add(z, 1 << t)

    steps = 0
    twos = 0

    def new(goals, bud):
        nonlocal steps, twos
        steps += 1
        p = d._steer_cut_call(H, live, goals, rng, bud, 1) if bud else None
        if p is None:
            p = d._coset_2and_call(H, live, goals[:1], rng, max_tries=64)
            if p is None:
                raise ValueError("coset 2-AND failed")
            twos += 1
        t = e.alloc()
        eng112.record_product(e, live, p, t, "high")
        record(t, "stream")

    def release(keep):
        phi = d._choose_release_phi(list(live.values()), keep, protected, H)
        hit = [t for t, x in live.items() if (x & phi).bit_count() % 2]
        t = hit[0]
        assert t >= 46
        for i in hit[1:]:
            live[i] ^= live[t]
            e.ops.append(("CX", t, i))
        ev = d._measure_single_quad(live, t, H)
        assert ev
        e.measure(t, [tuple(q for q in z if q != 128) for z in ev[2]])

    def writes(pending):
        B = d._lookup(live)
        left = []
        for o, am, bm, xh, yh in pending:
            u = d._solve(B, xh)
            v = d._solve(B, yh)
            if u is None or v is None:
                left.append((o, am, bm, xh, yh))
                continue
            e.gate(u ^ ll.solve(bm), v ^ ll.solve(am), o << 11, "writes")
            w.accumulate(high, xh & yh, o)
            w.accumulate(low, (am & bm) << 1, o)
        return left

    def directions(g):
        return [z for r in g for z in r[3:]]

    def need(targets):
        S = d._span(live.values())
        return [v for v in targets if d._add(S, v) is None]

    # CRITICAL FIX: budget uses H (NOT H_eff!) so T-hyperplane doesn't starve steering!
    def budget(k):
        gap = H + 2 - 2 * len(live) - k
        if speed >= 4 and gap <= cap:
            return min(1 << 20, max(512, int(speed * (2 ** max(0, gap + 1)))))
        return 0 if gap > cap else min(1 << 18, max(128, int(speed * (2 ** max(0, gap + 1)))))

    addlow(2)
    allpairs = sum(groups, [])
    avail_qp = [qp for qp in itertools.combinations(range(3, 11), 2) if qp not in used_qp]
    lock = allpairs[: min(locksize, len(groups[0]))]

    q_idx = 0
    while e.free:
        dim = len(live)
        goals = need(directions(allpairs) + ([] if T_mask is not None else high))
        if not goals:
            break
        prefix = need(directions(lock))
        if q_idx < iq:
            S = d._span(live.values())
            pair = None
            for qa, qb in avail_qp:
                z = live[qa] & live[qb]
                if in_T(z) and d._solve(S, z) is None:
                    pair = (1 << qa, 1 << qb, z)
                    break
            if pair is None:
                for _ in range(4096):
                    um = int(rng.integers(1, 256)) << 3
                    vm = int(rng.integers(1, 256)) << 3
                    z = dot(um, live) & dot(vm, live)
                    if in_T(z) and d._solve(S, z) is None:
                        pair = (um, vm, z)
                        break
            q_idx += 1
            t = e.alloc()
            eng112.record_product(e, live, pair, t, "high")
            record(t, "iq")
            anchors.append(pair[2])
            steps += 1
            if q_idx == iq:
                if nanchor == 0:
                    anchors = []
                else:
                    tail = protected + directions(
                        allpairs[max(16, len(allpairs) - (H_eff - len(base)) // 2 + 6, len(groups[0])) :]
                    )
                    keep = d._intersect_spans(anchors, tail, H)
                    anchors = (
                        (keep + anchors)[:nanchor]
                        if len(keep) >= nanchor
                        else [v for v, _ in d._span(keep + anchors).values()][:nanchor]
                    )
        else:
            threshold = min(cap, 14) if dim >= max(40, H // 2 - 24) else 5
            if speed >= 4 and dim >= 79 and cap >= 17:
                threshold = 17
            count = min(len(goals), max(1, len(prefix), H + 2 - 2 * dim - threshold))
            p = d._steer_cut_call(H, live, goals[:count], rng, 262144 if threshold > 14 else 65536, 1)
            if p is None:
                p = d._steer_cut_call(H, live, goals, rng, 16384, 1)
            if p is None:
                p = d._coset_2and_call(H, live, goals[:1], rng, max_tries=64)
                twos += 1
            t = e.alloc()
            eng112.record_product(e, live, p, t, "high")
            record(t, "prefix")
            steps += 1

    recomps_after_prefix = recomps
    hi_after_prefix = e.stats.get("high", 0)
    pure_after_prefix = len(birth)

    for idx, group in enumerate(groups):
        remaining = sum(groups[idx + 1 :], [])

        def keep_for(g):
            return d._intersect_spans(list(live.values()), protected + directions(g), H)

        if idx:
            if not e.free:
                release(anchors + keep_for(group + remaining))
            addlow(idx + 2)
        todo = writes(group)
        while todo:
            keep = keep_for(todo + remaining)
            dead = len(live) - len(d._span(keep + anchors))
            min_need = max(2, H + 2 - 2 * len(live) - wide_gap) if wide_gap is not None else 2
            quota = (
                max(dead, min_need)
                if (idx or dead >= 2 or wide_gap is not None)
                else min(18, len(need(directions(todo))))
            )
            quota = min(quota, max(2, len(live) - len(d._span(protected + anchors)) - 4))
            commit = []
            S = d._span(live.values())
            for p in todo:
                U = S.copy()
                for z in p[3:]:
                    d._add(U, z)
                if len(U) - len(live) <= quota:
                    commit.append(p)
                    S = U
            if not commit:
                commit = [todo[0]]
            issued = commit.copy()
            while commit:
                pending = need(directions(commit))
                if not pending:
                    break
                keep = keep_for(todo + remaining)
                available = len(live) - len(d._span(keep + anchors))
                candidate = None
                if available >= 4 and not e.free and len(pending) <= 8:
                    cost = budget(len(pending))
                    if cost:
                        p = d._steer_cut_call(H, live, pending, rng, cost * 2, 1)
                        if p:
                            S = d._span(live.values())
                            for ip, xp in enumerate(pending):
                                d._add(S, xp, 1 << ip)
                            residue = p[2] ^ dot(d._solve(S, p[2]), pending)
                            u, v = dot(p[0], live), dot(p[1], live)
                            release(keep + anchors + [residue, u, v])
                            B = d._lookup(live)
                            candidate = (d._solve(B, u), d._solve(B, v), p[2])
                if candidate:
                    t = e.alloc()
                    eng112.record_product(e, live, candidate, t, "high")
                    record(t, "cand")
                    steps += 1
                else:
                    if not e.free:
                        release(keep_for(commit) + anchors + keep)
                    targets = need(directions(commit))
                    new(targets, budget(len(targets)))
                commit = writes(commit)
            todo = [p for p in todo if p not in issued]
            todo = writes(todo)

    hi_after_writes = e.stats.get("high", 0)
    recomps_after_writes = recomps
    pure_after_writes = len(birth)

    for i, x_lo in enumerate(low):
        e.lin(ll.solve((x_lo ^ (255 if x_lo & 1 else 0)) >> 1), 1 << i)
    for t, am, bm in reversed(stack):
        e.undo(t, am, bm)

    if T_mask is not None:
        assert all((xh & T_mask).bit_count() % 2 == 0 for xh in high), "Post-write high escaped T_mask!"

    post_steps = 0
    while any(pure.reduce(xh)[0] for xh in high):
        if not e.free:
            release(anchors)
        missing = [xh for xh in high if pure.reduce(xh)[0]]
        new(missing, budget(len(missing)))
        post_steps += 1

    best_term = None
    for br in range(12):
        end0 = combo_hmr_multi_cczif(base, live, H, max_ccz=0, try_conjugated=False, seed=seed + 37 * br)
        if end0 is not None:
            if best_term is None or float(br) < best_term[0]:
                best_term = (float(br), list(e.ops), set(e.free), dict(e.stats), end0)
            break
        endc = combo_hmr_multi_cczif(base, live, H, max_ccz=8, try_conjugated=True, conj_tries=120, seed=seed + 37 * br)
        if endc is not None:
            n_ccz = sum(
                sum(1 for t in ev[2] if len(t) == 3) if ev[0] == "M" else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                for ev in endc
            )
            if best_term is None or br + 0.5 * n_ccz < best_term[0]:
                best_term = (br + 0.5 * n_ccz, list(e.ops), set(e.free), dict(e.stats), endc)
            if n_ccz <= 1:
                break
        if best_term is not None and br + 1 >= best_term[0]:
            break
        if not e.free:
            release(anchors)
        known = protected[1:] + anchors
        B = d._lookup(live)
        for _ in range(512):
            u, v = [dot(int(rng.integers(1, 1 << len(known))), known) for _ in range(2)]
            z = u & v
            if d._solve(B, z) is None:
                break
        t = e.alloc()
        eng112.record_product(e, live, (d._solve(B, u), d._solve(B, v), z), t, "terminal")
        anchors.append(z)

    _, e.ops, e.free, e.stats, end = best_term
    emit_hmr_events(e, end)
    adds = {}
    for i, xh in enumerate(high):
        for jb in each(pure.solve(xh)):
            adds[jb] = adds.get(jb, 0) ^ (1 << i)
    for jb in sorted(adds, reverse=True):
        pos, qw = birth[jb]
        e.ops[pos:pos] = broadcast(1 << qw, adds[jb])
    for qt, um, vm in reversed(sign_high_nodes):
        qtmp = e.alloc()
        e.ops.extend([("CX", qt, qtmp), ("CX", qtmp, qt)])
        e.undo(qtmp, um, vm)
    e.ops.extend(reversed(word_cx_ops))
    full_ops = cx_br + e.ops + list(reversed(cx_br))
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    exp_c = nx + 0.5 * nz
    print(
        f"  T={str(T_mask is not None):5s} iq={iq:2d} nanc={nanchor} sd={seed:3d} -> exp={exp_c:5.1f} "
        f"(ccx={nx}, ccz={nz}, w={e.stats['writes']}, hi={e.stats['high']}+5, term={e.stats.get('terminal',0)}, "
        f"recomp_w={recomps_after_writes}, pure_w={pure_after_writes}/{H_eff}, post={post_steps}, "
        f"twos={twos}, grps={list(map(len, groups))}) {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return exp_c, serialize_ops(full_ops, j=5, ns=11)


def main():
    w = np.load(INP_24_DIAG)["angle_words"].astype(np.uint8)
    B0, B1 = w[:, :5], w[:, 5:10]
    z0 = np.zeros_like(B0)

    print("=== DIAG A=1,588 B1 (baseline #131 = 301.0) ===", flush=True)
    for use_t in (False, True):
        for iq in (22, 18):
            for nanc in (4, 3):
                run_diag_38(B0, B1, use_t=use_t, iq=iq, nanchor=nanc, seed=112)

    print("=== DIAG A=1,588 B0 Zero-Carrier (baseline #131 strict=341.5) ===", flush=True)
    for use_t in (False, True):
        for iq in (22, 18):
            for nanc in (4, 3):
                run_diag_38(z0, B0, use_t=use_t, iq=iq, nanchor=nanc, seed=112)


if __name__ == "__main__":
    main()
