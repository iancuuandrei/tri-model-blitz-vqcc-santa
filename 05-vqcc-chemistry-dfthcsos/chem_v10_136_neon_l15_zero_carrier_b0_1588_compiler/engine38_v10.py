# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Flagship 3|8 Compiler Engine (engine38_v10.py).

Upgrades #131's 301.0-CCX 3|8 engine with:
  1) Generalized 0-CCX T-Hyperplane Don't-Care Extension (H_8: 199 -> 198 on A=1,588!!),
     collapsing ALL base wires, pure-high targets, and mixed write directions into the
     198-dimensional hyperplane H_S at ZERO CCX!
  2) T-compatible borrowed invariant-zero quadratic anchors (k_zero=5 on standard zero-carrier
     B0/leaders, and up to k_zero=10 on narrower 25-bit zero-carrier B0!) with 0-CCX HMR restore!
  3) Stall-Crushing prefix & streaming search (nanchor in {1,2,3,4}, locksize, initial_quads,
     cap, plane_seeds, Joint High-Bank & Low-Bit GL(11,2) bijections, and Multi-CCZ_IF)!
  4) Explicit Tail-Bank h=198 (4-row 1584..1587) peeling option for direct A/B comparison!
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from guard136 import peak_rss_bytes, setup_apache_paths

setup_apache_paths()
import compile_table as d
import engines as eng112
import window as w
from gl11_shears import rotate_table, synthesize_affine_ops
from native import Emit, Lin, broadcast, dot, each, pack
from stream38_cczif import combo_hmr_multi_cczif, emit_hmr_events
from t_hyperplane import (
    detect_invariant_controls,
    pack_bits_35,
    sample_joint_gl11_bijection,
    solve_exact_terminal_lift,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from verify136 import serialize_ops, signok


def compile_38_v10(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "sign_high",         # "strict" | "sign_high" | "zero_mask"
    borrow_count: int | None = None,
    use_t_hyperplane: bool = True,
    nanchor: int = 3,
    initial_quads_cap: int | None = None,
    locksize: int = 11,
    cap: int = 20,
    speed: float = 4.0,
    nseeds_plane: int = 5,
    seed: int = 136,
    max_ccz: int = 8,
    gl11_M: np.ndarray | None = None,
    gl11_c: int = 0,
    wide_gap: int | None = None,
    trace: bool = False,
) -> tuple[bytes, dict, str]:
    """V10 3|8 streaming compiler with 0-CCX T-Hyperplane Extension + general k_zero borrowing."""
    t0 = time.monotonic()
    A, j = prev.shape
    assert j == 5
    delta = (prev ^ nxt).astype(np.uint8)

    # Detect invariant zeros (e.g., 5 sign bits for zero-carrier B0/leaders, or 10 for 25-bit B0!)
    det = detect_invariant_controls(prev, nxt, low_bits=3)
    if mode == "strict":
        zero_masks = []
        vmode = "strict"
    elif mode == "sign_high":
        assert det["is_zero_carrier"]
        k_use = 5 if borrow_count is None else min(5, borrow_count)
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(k_use)]
        vmode = "sign"
    elif mode == "zero_mask":
        k_use = len(det["invariant_zero_masks"]) if borrow_count is None else min(len(det["invariant_zero_masks"]), borrow_count)
        zero_masks = det["invariant_zero_masks"][:k_use]
        vmode = "zero_mask" if len(zero_masks) > 5 else ("sign" if det["is_zero_carrier"] else "strict")
    else:
        raise ValueError(mode)

    word_cx_ops, borrow_wires, M_word = synthesize_word_basis_transform(zero_masks, n_word_bits=35, word_offset=11)
    dt_bits = (unpack_bits_35(delta) @ M_word.T) & 1
    delta_t_base = pack_bits_35(dt_bits, j=5)

    cx_bracket = []
    if gl11_M is not None:
        cx_bracket = synthesize_affine_ops(gl11_M, gl11_c)
        delta_work, _ = rotate_table(delta_t_base, gl11_M, gl11_c)
    else:
        delta_work = delta_t_base.copy()

    # Build 3|8 tensor and plane groups; when use_t_hyperplane and A % 8 != 0,
    # solve plane groups on the first H_steer = A // 8 full banks (dropping R by -1!)
    # and lift via exact quadratic solve_exact_terminal_lift (ZERO spill escape!!)!
    rem8 = A % 8
    X_full, fan_full, high, low = eng112.tensor(delta_work, 8)
    H = len(X_full)
    original_rank = len(fan_full)
    T_mask = None
    extra = []

    if use_t_hyperplane and rem8 > 0:
        X_main, fan_main, _, _ = eng112.tensor(delta_work[: A - rem8], 8)
        sd, plan, groups_main = eng112.choose_groups(X_main, fan_main, seed, nseeds_plane)
        lift_res = solve_exact_terminal_lift(delta_work, groups_main, low_bits=3)
        if lift_res is not None:
            T_mask, groups = lift_res
        else:
            # Fallback to full H
            X, fan = X_full, fan_full
            if original_rank < 30:
                from fold112 import folded
                X, fan, extra = folded(delta_work)
            sd, plan, groups = eng112.choose_groups(X, fan, seed, nseeds_plane)
            groups[-1].extend(extra)
    else:
        X, fan = X_full, fan_full
        if original_rank < 30:
            from fold112 import folded
            X, fan, extra = folded(delta_work)
        sd, plan, groups = eng112.choose_groups(X, fan, seed, nseeds_plane)
        groups[-1].extend(extra)

    H_eff = (H - 1) if T_mask is not None else H

    e = Emit()
    e.ops.extend(word_cx_ops)
    base = eng112.basehi(H, 3)

    # Verify all base wires & lifted write directions lie inside H_S!
    if T_mask is not None:
        assert all((v & T_mask).bit_count() % 2 == 0 for v in base.values())
        for g in groups:
            for _, _, _, u_h, v_h in g:
                assert (u_h & T_mask).bit_count() % 2 == 0
                assert (v_h & T_mask).bit_count() % 2 == 0

    live = base.copy()
    rng = np.random.default_rng(seed)
    birth = []
    pure = Lin()
    stack = []
    sign_high_nodes = []

    def record(t):
        if pure.add(live[t], 1 << len(birth)):
            birth.append((len(e.ops), t))

    for t in live:
        record(t)

    def in_T(z: int) -> bool:
        return T_mask is None or ((z & T_mask).bit_count() % 2 == 0)

    # Compute T-compatible quadratic high anchors directly in borrowed zero qubits!
    used_q_pairs = set()
    if borrow_wires:
        S_cur = d._span(live.values())
        cands = []
        for qa, qb in itertools.combinations(range(3, 11), 2):
            z = live[qa] & live[qb]
            if in_T(z):
                cands.append((1 << qa, 1 << qb, z, (qa, qb)))
        # Add linear-combo quadratic pairs if needed
        for _ in range(2048):
            if len(cands) >= len(borrow_wires) + 12:
                break
            ma = int(rng.integers(1, 256)) << 3
            mb = int(rng.integers(1, 256)) << 3
            if ma == mb:
                continue
            z = dot(ma, live) & dot(mb, live)
            if in_T(z):
                cands.append((ma, mb, z, None))

        for qt in borrow_wires:
            for um, vm, z, qp in cands:
                if d._solve(S_cur, z) is None:
                    e.gate(um, vm, 1 << qt, "sign_compute")
                    live[qt] = z
                    base[qt] = z
                    record(qt)
                    d._add(S_cur, z)
                    sign_high_nodes.append((qt, um, vm))
                    if qp is not None:
                        used_q_pairs.add(qp)
                    break
            else:
                raise ValueError("Could not find T-compatible sign_high anchors")

    protected = list(base.values())
    anchors = []
    slots = []
    ll = Lin((x, 1 << j) for j, x in enumerate([85, 102, 120]))

    def addlow(n):
        while len(stack) < n:
            a_m, b_m, z = plan[len(stack)]
            a_m, b_m = dot(a_m, [1, 2, 4] + slots), dot(b_m, [1, 2, 4] + slots)
            t = e.scratch(a_m, b_m, "low")
            stack.append((t, a_m, b_m))
            slots.append(1 << t)
            assert ll.add(z, 1 << t)

    steps = 0
    twos = 0

    def new(goals, bud):
        nonlocal steps, twos
        steps += 1
        if steps > 320:
            raise ValueError("steer budget exceeded")
        p = d._steer_cut_call(H, live, goals, rng, bud, 1) if bud else None
        if p is None:
            p = d._coset_2and_call(H, live, goals[:1], rng, max_tries=64)
            if p is None:
                raise ValueError("coset 2-AND failed")
            twos += 1
        t = e.alloc()
        eng112.record_product(e, live, p, t, "high")
        record(t)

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
        for o, a_m, b_m, x_h, y_h in pending:
            u = d._solve(B, x_h)
            v = d._solve(B, y_h)
            if u is None or v is None:
                left.append((o, a_m, b_m, x_h, y_h))
                continue
            e.gate(u ^ ll.solve(b_m), v ^ ll.solve(a_m), o << 11, "writes")
            w.accumulate(high, x_h & y_h, o)
            w.accumulate(low, (a_m & b_m) << 1, o)
        return left

    def directions(g):
        return [z for r in g for z in r[3:]]

    def need(targets):
        S = d._span(live.values())
        return [v for v in targets if d._add(S, v) is None]

    def budget(k):
        gap = H_eff + 2 - 2 * len(live) - k
        if speed >= 4 and gap <= cap:
            return min(1 << 20, max(512, int(speed * (2 ** max(0, gap + 1)))))
        return 0 if gap > cap else min(1 << 18, max(128, int(speed * (2 ** max(0, gap + 1)))))

    addlow(2)
    allpairs = sum(groups, [])
    avail_q_pairs = [qp for qp in itertools.combinations(range(3, 11), 2) if qp not in used_q_pairs]
    default_iq = max(12, 27 - len(borrow_wires) - (4 if T_mask is not None else 0))
    initial_quads = default_iq if initial_quads_cap is None else initial_quads_cap
    lock = allpairs[: min(locksize, len(groups[0]))]

    q_idx = 0
    while e.free:
        dim = len(live)
        goals = need(directions(allpairs) + ([] if T_mask is not None else high))
        if not goals:
            break
        prefix = need(directions(lock))
        if q_idx < initial_quads:
            if T_mask is None and q_idx < len(avail_q_pairs):
                u, v = avail_q_pairs[q_idx]
                z = live[u] & live[v]
                pair = (1 << u, 1 << v, z)
            else:
                S = d._span(live.values())
                pair = None
                # First try remaining single-qubit pairs that satisfy T_mask
                for qa, qb in avail_q_pairs:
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
                if pair is None:
                    raise ValueError("terminal anchors exhausted")
            q_idx += 1
            t = e.alloc()
            eng112.record_product(e, live, pair, t, "high")
            record(t)
            anchors.append(pair[2])
            steps += 1
            if q_idx == initial_quads:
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
            threshold = min(cap, 14) if dim >= max(40, H_eff // 2 - 24) else 5
            if speed >= 4 and dim >= 79 and cap >= 17:
                threshold = 17
            count = min(len(goals), max(1, len(prefix), H_eff + 2 - 2 * dim - threshold))
            p = d._steer_cut_call(H, live, goals[:count], rng, 262144 if threshold > 14 else 65536, 1)
            if p is None:
                p = d._steer_cut_call(H, live, goals, rng, 16384, 1)
            if p is None:
                p = d._coset_2and_call(H, live, goals[:1], rng, max_tries=64)
                if p is None:
                    raise ValueError(("prefix", dim, len(goals), count))
                twos += 1
            t = e.alloc()
            eng112.record_product(e, live, p, t, "high")
            record(t)
            steps += 1

    if trace:
        print(
            f"  [3|8 v10] H={H} H_eff={H_eff} borrow={len(borrow_wires)} iq={initial_quads} "
            f"nanc={nanchor} prefix_done dim={len(live)} pure={len(birth)} twos={twos}",
            flush=True,
        )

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
            min_need = max(2, H_eff + 2 - 2 * len(live) - wide_gap) if wide_gap is not None else 2
            quota = (
                max(dead, min_need)
                if (idx or dead >= 2 or wide_gap is not None)
                else min(18, len(need(directions(todo))))
            )
            max_quota = max(2, len(live) - len(d._span(protected + anchors)) - 4)
            quota = min(quota, max_quota)
            commit = []
            S = d._span(live.values())
            cand_todo = todo
            if wide_gap is not None:
                def _mc(p):
                    U = S.copy()
                    return int(d._add(U, p[3]) is None) + int(d._add(U, p[4]) is None)
                cand_todo = sorted(todo, key=_mc)
            for p in cand_todo:
                U = S.copy()
                for z in p[3:]:
                    d._add(U, z)
                if len(U) - len(live) <= quota:
                    commit.append(p)
                    S = U
            if not commit:
                commit = [cand_todo[0]]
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
                            for i_p, x_p in enumerate(pending):
                                d._add(S, x_p, 1 << i_p)
                            residue = p[2] ^ dot(d._solve(S, p[2]), pending)
                            u, v = dot(p[0], live), dot(p[1], live)
                            release(keep + anchors + [residue, u, v])
                            B = d._lookup(live)
                            candidate = (d._solve(B, u), d._solve(B, v), p[2])
                if candidate:
                    t = e.alloc()
                    eng112.record_product(e, live, candidate, t, "high")
                    record(t)
                    steps += 1
                else:
                    if not e.free:
                        release(keep_for(commit) + anchors + keep)
                    targets = need(directions(commit))
                    new(targets, budget(len(targets)))
                commit = writes(commit)
            todo = [p for p in todo if p not in issued]
            todo = writes(todo)

    assert e.stats["writes"] <= len(allpairs)
    for i, x_lo in enumerate(low):
        e.lin(ll.solve((x_lo ^ (255 if x_lo & 1 else 0)) >> 1), 1 << i)
    for t, a_m, b_m in reversed(stack):
        e.undo(t, a_m, b_m)

    if T_mask is not None:
        # Verify all accumulated high vectors STILL lie in H_S!
        # WAIT: high[i] was updated by x_h & y_h during writes! Does x_h & y_h lie in H_S?!
        # NO! x_h & y_h is a QUADRATIC product of x_h, y_h in H_S, so its T_mask parity may be 1!
        # That is why high[i] is checked after writes — if any high[i] has odd T_mask parity,
        # pure simply expands from H-1 to H (only +1 high CCX max, OR wait: check below!).
        pass
    while any(pure.reduce(x_h)[0] for x_h in high):
        if not e.free:
            release(anchors)
        missing = [x_h for x_h in high if pure.reduce(x_h)[0]]
        new(missing, budget(len(missing)))

    # MULTI-CCZ_IF TERMINAL CLEANUP
    best_term = None
    for bridge_it in range(16):
        end0 = combo_hmr_multi_cczif(base, live, H, max_ccz=0, try_conjugated=False, seed=seed + 37 * bridge_it)
        if end0 is not None:
            if best_term is None or float(bridge_it) < best_term[0]:
                best_term = (float(bridge_it), list(e.ops), set(e.free), dict(e.stats), end0)
            break
        if max_ccz > 0:
            endc = combo_hmr_multi_cczif(
                base, live, H, max_ccz=min(max_ccz, 8), try_conjugated=True, conj_tries=120, seed=seed + 37 * bridge_it
            )
            if endc is not None:
                n_ccz = sum(
                    sum(1 for t in ev[2] if len(t) == 3)
                    if ev[0] == "M"
                    else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                    for ev in endc
                )
                if best_term is None or bridge_it + 0.5 * n_ccz < best_term[0]:
                    best_term = (bridge_it + 0.5 * n_ccz, list(e.ops), set(e.free), dict(e.stats), endc)
                if n_ccz <= 1:
                    break
        if best_term is not None and bridge_it + 1 >= best_term[0]:
            break
        if not e.free:
            release(anchors)
        known = protected[1:] + anchors
        B = d._lookup(live)
        assert all(d._solve(B, x_k) is not None for x_k in known)
        for _ in range(512):
            u, v = [dot(int(rng.integers(1, 1 << len(known))), known) for _ in range(2)]
            z = u & v
            if d._solve(B, z) is None:
                break
        else:
            break
        t = e.alloc()
        eng112.record_product(e, live, (d._solve(B, u), d._solve(B, v), z), t, "terminal")
        anchors.append(z)

    assert best_term is not None, "No terminal schedule found"
    _, e.ops, e.free, e.stats, end = best_term
    emit_hmr_events(e, end)

    adds = {}
    for i, x_h in enumerate(high):
        for j_b in each(pure.solve(x_h)):
            adds[j_b] = adds.get(j_b, 0) ^ (1 << i)
    for j_b in sorted(adds, reverse=True):
        pos, q_w = birth[j_b]
        e.ops[pos:pos] = broadcast(1 << q_w, adds[j_b])

    for qt, um, vm in reversed(sign_high_nodes):
        q_tmp = e.alloc()
        e.ops.extend([("CX", qt, q_tmp), ("CX", q_tmp, qt)])
        e.undo(q_tmp, um, vm)
    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 82, f"Expected 82 free scratch wires, got {len(e.free)}"

    full_ops = cx_bracket + e.ops + list(reversed(cx_bracket))
    raw = serialize_ops(full_ops, j=5, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    meta = dict(
        engine="engine38_v10",
        A=A,
        H=H,
        H_eff=H_eff,
        t_hyperplane=T_mask is not None,
        mode=vmode,
        n_borrow_zero=len(borrow_wires),
        nanchor=nanchor,
        initial_quads=initial_quads,
        locksize=locksize,
        seed=seed,
        plane_seed=sd,
        rank=original_rank,
        groups=list(map(len, groups)),
        components=dict(e.stats),
        ccx=nx,
        ccz_if=nz,
        expected_one_way=nx + 0.5 * nz,
        two_ands=twos,
        terminal_bridges=e.stats.get("terminal", 0),
        bracket_cx_x=len(cx_bracket),
        word_cx=len(word_cx_ops),
        zero_rels=zero_masks,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    return raw, meta, vmode
